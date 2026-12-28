//! Static 3D Euler–Bernoulli frames and linearized elastic buckling.
//!
//! Each joint carries three translations and three right-handed rotations.
//! All connected members share those six unknowns. The first-order axial
//! forces generate an initial-stress stiffness for a proportional load
//! pattern. The critical factor describes ideal elastic bifurcation only.
//! See `docs/truss.md` for use, convergence and modelling limitations.

mod band;
mod element;

use band::Band;
use element::Element;

/// Stress-free node, with zero prescribed displacements in fixed directions.
#[derive(Clone, Copy, Debug)]
pub struct Node {
    pub position: [f64; 3],
    /// Translation X, Y, Z followed by rotation about X, Y, Z.
    pub fixed: [bool; 6],
}

/// Straight beam with a constant section. Both ends are rigidly attached.
#[derive(Clone, Copy, Debug)]
pub struct Beam {
    pub ends: [usize; 2],
    pub area: f64,
    /// Second moments of area about the local y and z axes (m⁴).
    pub iy: f64,
    pub iz: f64,
    /// Saint-Venant torsion constant J (m⁴).
    pub torsion: f64,
    /// Elastic and shear modulus (Pa).
    pub young: f64,
    pub shear: f64,
    /// Local x follows the beam. Project this vector normal to x to
    /// define the local y axis. Set z = x × y.
    pub local_y: [f64; 3],
}

/// First positive loss of elastic stability for proportional loading.
#[derive(Debug)]
pub struct Buckling {
    /// Multiply the reference loads by this factor to reach the bifurcation.
    pub factor: f64,
    /// One corresponding mode, scaled to unit largest absolute component
    /// in SI coordinates. Its overall sign and amplitude are arbitrary.
    pub mode: Vec<[f64; 6]>,
}

/// Translations and forces precede rotations and moments, in x,y,z order.
#[derive(Debug)]
pub struct Response {
    /// First-order world displacements (m and rad).
    pub displacement: Vec<[f64; 6]>,
    /// Displacements with initial axial forces held constant, including
    /// their contribution to bending stiffness. None at or beyond loss
    /// of positive definiteness under the reference load.
    pub tangent_displacement: Option<Vec<[f64; 6]>>,
    /// First-order world support forces and moments (N and N m), zero on free DOFs.
    pub reactions: Vec<[f64; 6]>,
    /// First-order joint actions on each beam in local coordinates, in input order.
    /// The second end's x force is the axial load, positive in tension.
    pub end_forces: Vec<[[f64; 6]; 2]>,
    /// None if no critical load lies in the requested factor range.
    pub buckling: Option<Buckling>,
}

/// Reusable, banded elastic stiffness and its Cholesky factorization.
/// Number adjacent joints consecutively to reduce storage and solve cost.
#[derive(Debug)]
pub struct Frame {
    map: Vec<[usize; 6]>,
    elements: Vec<Element>,
    k: Band,
    factor: Band,
    n: usize,
}

impl Frame {
    /// Assemble a restrained structure. Reject mechanisms, invalid
    /// sections, near-parallel local axes and oversized matrix bands.
    pub fn new(nodes: &[Node], beams: &[Beam]) -> Result<Self, String> {
        if nodes.len() < 2
            || beams.is_empty()
            || nodes
                .iter()
                .flat_map(|p| p.position)
                .any(|v| !v.is_finite())
        {
            return Err("frame needs finite nodes and at least one beam".into());
        }
        let mut n = 0;
        let map: Vec<_> = nodes
            .iter()
            .map(|node| {
                node.fixed.map(|fixed| {
                    if fixed {
                        usize::MAX
                    } else {
                        n += 1;
                        n - 1
                    }
                })
            })
            .collect();
        let elements = beams
            .iter()
            .enumerate()
            .map(|(i, &beam)| Element::new(nodes, beam, &map).map_err(|e| format!("beam {i}: {e}")))
            .collect::<Result<Vec<_>, _>>()?;
        let width = elements.iter().map(Element::width).max().unwrap_or(1);
        let mut k = Band::new(n, width)?;
        for element in &elements {
            element.assemble(&mut k, None);
        }
        let mut factor = k.clone();
        if factor.factor(&k, &k, 0.)?.is_some() {
            return Err("frame is under-restrained or ill-conditioned".into());
        }
        Ok(Self {
            map,
            elements,
            k,
            factor,
            n,
        })
    }

    fn expand(&self, u: &[f64]) -> Vec<[f64; 6]> {
        self.map
            .iter()
            .map(|ids| ids.map(|i| if i == usize::MAX { 0. } else { u[i] }))
            .collect()
    }

    /// Apply world nodal forces (N) and moments (N m). The first-order
    /// displacement ignores amplification by axial stress, even when the
    /// reported critical factor is at or below 1. A positive finite
    /// `max_factor` bounds the search for instability.
    pub fn analyze(&self, loads: &[[f64; 6]], max_factor: f64) -> Result<Response, String> {
        if loads.len() != self.map.len() || loads.iter().flatten().any(|x| !x.is_finite()) {
            return Err("supply one finite six-component load per node".into());
        }
        if !max_factor.is_normal() || max_factor <= 0. {
            return Err("buckling search limit must be positive and finite".into());
        }
        let mut rhs = vec![0.; self.n];
        for (ids, load) in self.map.iter().zip(loads) {
            for (&i, &value) in ids.iter().zip(load) {
                if i != usize::MAX {
                    rhs[i] = value;
                }
            }
        }
        let mut solution = rhs.clone();
        self.factor.solve(&mut solution)?;
        let displacement = self.expand(&solution);
        let mut reactions: Vec<_> = loads.iter().map(|load| load.map(|f| -f)).collect();
        let end_forces: Vec<_> = self
            .elements
            .iter()
            .map(|beam| beam.recover(&displacement, &mut reactions))
            .collect();
        if end_forces
            .iter()
            .flatten()
            .flatten()
            .chain(reactions.iter().flatten())
            .any(|x| !x.is_finite())
        {
            return Err("frame force recovery outside numerical range".into());
        }
        let tolerance = 1e-5 * max_abs(&rhs);
        for (reaction, ids) in reactions.iter_mut().zip(&self.map) {
            for (v, &id) in reaction.iter_mut().zip(ids) {
                if id != usize::MAX {
                    if v.abs() > tolerance {
                        return Err(
                            "frame solution failed the static equilibrium residual check".into(),
                        );
                    }
                    *v = 0.;
                }
            }
        }
        let (tangent_displacement, buckling) = if end_forces.iter().any(|ends| ends[1][0] != 0.) {
            let mut g = self.k.clone();
            g.clear();
            for (beam, ends) in self.elements.iter().zip(&end_forces) {
                beam.assemble(&mut g, Some(ends[1][0]));
            }
            let mut work = self.k.clone();
            let tangent = if work.factor(&self.k, &g, 1.)?.is_none() {
                work.solve(&mut rhs)?;
                Some(self.expand(&rhs))
            } else {
                None
            };
            let critical = if end_forces.iter().any(|ends| ends[1][0] < 0.) {
                self.critical(&g, max_factor, &mut work)?
            } else {
                None
            };
            (tangent, critical)
        } else {
            (Some(displacement.clone()), None)
        };
        Ok(Response {
            displacement,
            tangent_displacement,
            reactions,
            end_forces,
            buckling,
        })
    }

    // The set of positive-definite K + lambda G is an interval containing
    // zero, even for mixed tensile and compressive members. Bisection on
    // definiteness finds the first crossing regardless of mode symmetry.
    fn critical(&self, g: &Band, limit: f64, work: &mut Band) -> Result<Option<Buckling>, String> {
        let mut lo = 0.;
        let mut hi = limit.min(1.);
        let mut pivot = loop {
            if let Some(i) = work.factor(&self.k, g, hi)? {
                break i;
            }
            if hi >= limit {
                return Ok(None);
            }
            lo = hi;
            hi = (2. * hi).min(limit);
        };
        while hi - lo > 1e-9 * hi {
            let mid = lo + 0.5 * (hi - lo);
            if mid <= lo || mid >= hi {
                return Err("buckling factor outside numerical resolution".into());
            }
            if let Some(i) = work.factor(&self.k, g, mid)? {
                hi = mid;
                pivot = i;
            } else {
                lo = mid;
            }
        }
        let factor = lo + (hi - lo) * 0.5;
        // A failed pivot identifies a component coupled to the critical
        // mode. Shift slightly below the root, then iterate on (K+sG)⁻¹ K.
        if work.factor(&self.k, g, lo * (1. - 1e-6))?.is_some() {
            return Err("ill-conditioned buckling problem".into());
        }
        let mut x = vec![0.; self.n];
        x[pivot] = 1.;
        for _ in 0..8 {
            work.solve(&mut x)?;
            let norm = max_abs(&x);
            if !norm.is_normal() {
                return Err("buckling mode outside numerical range".into());
            }
            for v in &mut x {
                *v /= norm;
            }
            let ku = self.k.product(&x);
            let gu = g.product(&x);
            let scale = max_abs(&ku);
            if scale.is_normal()
                && ku
                    .iter()
                    .zip(gu)
                    .all(|(a, b)| (a + factor * b).abs() <= scale * 1e-5)
            {
                return Ok(Some(Buckling {
                    factor,
                    mode: self.expand(&x),
                }));
            }
            x = ku;
        }
        Err("buckling mode failed the equilibrium residual check".into())
    }
}

fn max_abs(x: &[f64]) -> f64 {
    x.iter().map(|v| v.abs()).fold(0., f64::max)
}
