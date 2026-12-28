//! Explicit co-rotational truss finite elements in SI units.
//!
//! Each two-node bar follows its current axis, with constant engineering
//! strain and a lumped mass matrix. Pin joints transfer axial force only.
//! The material law includes optional isotropic plastic hardening, ductile
//! softening, and half-cycle stress fatigue. See `docs/truss.md` for the
//! assumptions and the `truss_bridge` example for a load history.

type V = [f64; 3];

/// The initial geometry is the stress-free configuration.
#[derive(Clone, Copy, Debug)]
pub struct Node {
    pub position: V,
    pub velocity: V,
    /// Fixed directions have zero velocity unless moved by prescribed positions.
    pub fixed: [bool; 3],
    /// Attached mass (kg), in addition to the shares of all incident bars.
    pub payload: f64,
}

/// Uniaxial associative plasticity with linear isotropic hardening.
#[derive(Clone, Copy, Debug)]
pub struct Plasticity {
    /// Initial yield stress (Pa), positive in magnitude.
    pub yield_stress: f64,
    /// Increase in yield stress per unit of accumulated plastic strain (Pa).
    pub hardening: f64,
    pub fracture: Option<Softening>,
}

/// Ductile damage starts at an accumulated plastic strain. The remaining
/// stiffness falls linearly to zero over an additional plastic extension.
#[derive(Clone, Copy, Debug)]
pub struct Softening {
    pub onset_strain: f64,
    /// Additional accumulated absolute plastic displacement to failure (m).
    pub opening: f64,
}

/// Basquin S–N curve with linear accumulation of half-cycle damage.
#[derive(Clone, Copy, Debug)]
pub struct Fatigue {
    /// Alternating effective stress amplitude (Pa), half the stress range.
    pub reference_amplitude: f64,
    /// Full cycles to fracture at the reference amplitude.
    pub reference_cycles: f64,
    /// Damage per cycle scales as (amplitude / reference_amplitude)^exponent.
    pub exponent: f64,
}

#[derive(Clone, Copy, Debug)]
pub struct Bar {
    pub ends: [usize; 2],
    /// Cross section in m².
    pub area: f64,
    /// Young's modulus in Pa.
    pub young: f64,
    /// Mass per reference volume in kg/m³.
    pub density: f64,
    pub plasticity: Option<Plasticity>,
    pub fatigue: Option<Fatigue>,
}

fn positive(x: f64) -> bool {
    x.is_normal() && x > 0.
}

fn nonnegative(x: f64) -> bool {
    x.is_finite() && x >= 0.
}

impl Bar {
    fn validate(&self) -> Result<(), String> {
        if ![self.area, self.young, self.density]
            .into_iter()
            .all(positive)
        {
            return Err("bar area, Young's modulus and density must be positive and finite".into());
        }
        if let Some(p) = self.plasticity
            && (!positive(p.yield_stress)
                || !nonnegative(p.hardening)
                || !(self.young + p.hardening).is_finite()
                || p.fracture
                    .is_some_and(|f| !nonnegative(f.onset_strain) || !positive(f.opening)))
        {
            return Err("invalid plasticity or ductile softening parameters".into());
        }
        if let Some(f) = self.fatigue
            && (!positive(f.reference_amplitude)
                || !positive(f.reference_cycles)
                || !positive(f.exponent))
        {
            return Err("fatigue amplitude, life and exponent must be positive and finite".into());
        }
        Ok(())
    }
}

/// Histories are frozen once a bar breaks. Stresses are signed, positive
/// in tension. A failed bar retains its mass but carries no force.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct BarState {
    pub strain: f64,
    /// Nominal axial force divided by reference area, in Pa.
    pub stress: f64,
    pub plastic_strain: f64,
    pub accumulated_plastic_strain: f64,
    pub fatigue_damage: f64,
    /// Combined loss of stiffness in [0, 1].
    pub damage: f64,
    effective: f64,
    reversal: f64,
}

impl BarState {
    pub fn broken(&self) -> bool {
        self.damage == 1.
    }

    fn update(&mut self, bar: &Bar, length: f64, strain: f64) -> Result<(), String> {
        self.strain = strain;
        let trial = bar.young * (strain - self.plastic_strain);
        if !trial.is_finite() {
            return Err("bar stress outside numerical range".into());
        }
        let mut effective = trial;
        let mut ductile = 0.;
        if let Some(p) = bar.plasticity {
            let limit = p.yield_stress + p.hardening * self.accumulated_plastic_strain;
            if trial.abs() > limit {
                let increment = (trial.abs() - limit) / (bar.young + p.hardening);
                self.plastic_strain += increment.copysign(trial);
                self.accumulated_plastic_strain += increment;
                effective = (limit + p.hardening * increment).copysign(trial);
            }
            if let Some(s) = p.fracture {
                ductile = ((self.accumulated_plastic_strain - s.onset_strain).max(0.) * length
                    / s.opening)
                    .min(1.);
            }
        }
        if let Some(f) = bar.fatigue
            && effective != self.effective
        {
            // Charge the increase in damage of the current half-cycle only.
            // Splitting a ramp into smaller steps must not count extra cycles.
            if (effective < self.effective && self.effective > self.reversal)
                || (effective > self.effective && self.effective < self.reversal)
            {
                self.reversal = self.effective;
            }
            let cost = |s: f64| {
                (0.5 * (s - self.reversal).abs() / f.reference_amplitude).powf(f.exponent) * 0.5
                    / f.reference_cycles
            };
            let increment = cost(effective) - cost(self.effective);
            if !nonnegative(increment) {
                return Err("fatigue range outside numerical limits".into());
            }
            self.fatigue_damage = (self.fatigue_damage + increment).min(1.);
        }
        self.effective = effective;
        self.damage = ductile + (1. - ductile) * self.fatigue_damage;
        self.stress = (1. - self.damage) * effective;
        if !self.stress.is_finite() || !self.accumulated_plastic_strain.is_finite() {
            return Err("bar history outside numerical range".into());
        }
        Ok(())
    }
}

#[derive(Clone, Debug)]
struct Frame {
    nodes: Vec<Node>,
    states: Vec<BarState>,
    internal: Vec<V>,
}

#[derive(Clone, Debug)]
struct Element {
    bar: Bar,
    length: f64,
}

/// Sparse element assembly and velocity Verlet integration. Both state
/// buffers are preallocated, so successful steps allocate no memory.
#[derive(Clone, Debug)]
pub struct Truss {
    elements: Vec<Element>,
    masses: Vec<f64>,
    current: Frame,
    trial: Frame,
    dt_limit: f64,
}

fn axis(a: V, b: V) -> Result<(V, f64), String> {
    let delta: V = std::array::from_fn(|i| b[i] - a[i]);
    let length = delta.iter().map(|x| x * x).sum::<f64>().sqrt();
    if !positive(length) {
        return Err("bar endpoints must remain distinct and finite".into());
    }
    Ok((delta.map(|x| x / length), length))
}

impl Truss {
    pub fn new(nodes: Vec<Node>, bars: Vec<Bar>) -> Result<Self, String> {
        if bars.is_empty() {
            return Err("truss needs at least one bar".into());
        }
        let mut masses = Vec::with_capacity(nodes.len());
        for node in &nodes {
            if !nonnegative(node.payload)
                || node
                    .position
                    .iter()
                    .chain(&node.velocity)
                    .any(|x| !x.is_finite())
                || (0..3).any(|k| node.fixed[k] && node.velocity[k] != 0.)
            {
                return Err("invalid truss node or nonzero velocity in a fixed direction".into());
            }
            masses.push(node.payload);
        }
        let mut stiffness = vec![0.; nodes.len()];
        let mut elements = Vec::with_capacity(bars.len());
        for bar in bars {
            bar.validate()?;
            let [a, b] = bar.ends;
            if a >= nodes.len() || b >= nodes.len() || a == b {
                return Err("bar needs two different valid nodes".into());
            }
            let (_, length) = axis(nodes[a].position, nodes[b].position)?;
            let mass = 0.5 * length * bar.area * bar.density;
            let k = bar.young * bar.area / length;
            if !positive(mass) || !positive(k) {
                return Err("bar mass or stiffness outside numerical range".into());
            }
            for i in [a, b] {
                masses[i] += mass;
                stiffness[i] += k;
            }
            elements.push(Element { bar, length });
        }
        // The largest eigenvalue of the elastic mass-normalised stiffness
        // is at most 2 max_i(sum_j k_ij / m_i), by the Rayleigh quotient.
        let mut dt_limit = f64::INFINITY;
        for i in 0..nodes.len() {
            if !positive(masses[i]) || !positive(stiffness[i]) {
                return Err("each node needs finite mass and incident bars".into());
            }
            if nodes[i].fixed != [true; 3] {
                let dt = 0.9 * (2. * (masses[i] / stiffness[i])).sqrt();
                if !positive(dt) {
                    return Err("elastic time step outside numerical range".into());
                }
                dt_limit = dt_limit.min(dt);
            }
        }
        let current = Frame {
            states: vec![BarState::default(); elements.len()],
            internal: vec![[0.; 3]; nodes.len()],
            nodes,
        };
        Ok(Self {
            elements,
            masses,
            dt_limit,
            trial: current.clone(),
            current,
        })
    }

    /// Conservative elastic step bound in seconds. Infinite when every
    /// coordinate is prescribed. Resolve load histories and failure with
    /// smaller steps and verify convergence for large deformations.
    pub fn dt_limit(&self) -> f64 {
        self.dt_limit
    }
    pub fn nodes(&self) -> &[Node] {
        &self.current.nodes
    }
    /// Includes half the mass of each incident bar, even after failure.
    pub fn masses(&self) -> &[f64] {
        &self.masses
    }
    /// In input bar order.
    pub fn states(&self) -> &[BarState] {
        &self.current.states
    }
    /// Net force exerted by the bars on each node, in N.
    pub fn internal_forces(&self) -> &[V] {
        &self.current.internal
    }

    /// Advance one step with constant point forces (N) and stationary supports.
    /// Returns the number of bars that failed during this step.
    pub fn step(&mut self, dt: f64, forces: &[V]) -> Result<usize, String> {
        self.advance(dt, forces, None)
    }

    /// As [Self::step], with end-of-step positions (m) for fixed directions.
    /// Free entries of `targets` are ignored. Prescribed degrees of freedom
    /// carry no velocity state. Errors leave the observable state unchanged.
    pub fn step_prescribed(
        &mut self,
        dt: f64,
        forces: &[V],
        targets: &[V],
    ) -> Result<usize, String> {
        self.advance(dt, forces, Some(targets))
    }

    fn advance(&mut self, dt: f64, forces: &[V], targets: Option<&[V]>) -> Result<usize, String> {
        if !positive(dt) || dt > self.dt_limit {
            return Err("truss step must be positive, finite and within dt_limit".into());
        }
        let n = self.masses.len();
        if forces.len() != n || targets.is_some_and(|xs| xs.len() != n) {
            return Err("truss needs one force and, if prescribed, one target per node".into());
        }
        let old = &self.current;
        let new = &mut self.trial;
        for (i, force) in forces.iter().enumerate() {
            let mut node = old.nodes[i];
            for (k, &load) in force.iter().enumerate() {
                if !load.is_finite() {
                    return Err("truss load must be finite".into());
                }
                if node.fixed[k] {
                    if let Some(xs) = targets {
                        node.position[k] = xs[i][k];
                    }
                } else {
                    node.velocity[k] += 0.5 * dt * ((load + old.internal[i][k]) / self.masses[i]);
                    node.position[k] += dt * node.velocity[k];
                }
                if !node.position[k].is_finite() {
                    return Err("invalid truss position or load".into());
                }
            }
            new.nodes[i] = node;
        }
        new.internal.fill([0.; 3]);
        let mut broken = 0;
        for (index, el) in self.elements.iter().enumerate() {
            let state = &mut new.states[index];
            *state = old.states[index];
            if state.broken() {
                continue;
            }
            let [a, b] = el.bar.ends;
            let (dir, length) = axis(new.nodes[a].position, new.nodes[b].position)?;
            state.update(&el.bar, el.length, (length - el.length) / el.length)?;
            broken += usize::from(state.broken());
            let axial = state.stress * el.bar.area;
            for (k, x) in dir.into_iter().enumerate() {
                new.internal[a][k] += axial * x;
                new.internal[b][k] -= axial * x;
            }
        }
        for (i, force) in forces.iter().enumerate() {
            let node = &mut new.nodes[i];
            for (k, &load) in force.iter().enumerate() {
                let internal = new.internal[i][k];
                if !node.fixed[k] {
                    node.velocity[k] += 0.5 * dt * ((load + internal) / self.masses[i]);
                }
                if !internal.is_finite() || !node.velocity[k].is_finite() {
                    return Err("truss load or velocity outside numerical range".into());
                }
            }
        }
        std::mem::swap(&mut self.current, &mut self.trial);
        Ok(broken)
    }
}
