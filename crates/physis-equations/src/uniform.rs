//! Backend-independent plans for explicit, spatially uniform reaction–diffusion.
use crate::{DiffusionScheme, Integrator, Program, Scalar, Term};

/// A uniform self-diffusion equation with an optional constant source.
/// Values are in SI. Shorten the last step to reach the horizon.
#[derive(Clone, Copy, Debug)]
pub struct UniformDiffusion {
    /// Index of the only evolving field.
    pub field: usize,
    /// D / dx² per active axis in inverse seconds.
    pub rates: [f64; 3],
    /// Additive change per second.
    pub source: f64,
    /// Maximum row outflow rate used in the CFL estimate.
    pub outflow: f64,
    /// Stable nominal timestep in seconds.
    pub step: f64,
}

/// A component of an explicit reaction–diffusion system.
#[derive(Clone, Debug)]
pub struct UniformComponent {
    /// Field index in the original program.
    pub field: usize,
    /// Per-axis diffusion rates D / dx².
    pub rates: [f64; 3],
    /// Constant forcing, in SI per second.
    pub source: f64,
    /// Sparse linear forcing. Each pair multiplies the state at the given
    /// component index in [UniformSystem::components], in SI units.
    pub reactions: Vec<(usize, f64)>,
}

/// Components share a timestep and every stage snapshot.
#[derive(Clone, Debug)]
pub struct UniformSystem {
    /// Optional x-fastest cell mask shared by all components.
    pub mask: Option<std::sync::Arc<[bool]>>,
    /// One row per evolving field, including vector components.
    pub components: Vec<UniformComponent>,
    /// Bound from the same comparison matrix as CPU execution.
    pub outflow: f64,
    /// Stable nominal timestep in seconds.
    pub step: f64,
    /// Stages per step, as in [`Program::explicit_stages`].
    pub stages: usize,
}

// Only permit operations that preserve an affine source. Prescribed spatial
// fields, even when uniform at initialization, are outside this subset.
fn affine(
    s: &Scalar,
    factor: f64,
    row: &mut UniformComponent,
    slots: &[Option<usize>],
) -> Option<()> {
    use Scalar::*;
    if !factor.is_finite() {
        return None;
    }
    match s {
        Const(x) => row.source += factor * x,
        Field(id) => {
            let slot = slots[*id]?;
            if let Some((_, c)) = row.reactions.iter_mut().find(|(j, _)| *j == slot) {
                *c += factor;
            } else {
                row.reactions.push((slot, factor));
            }
        }
        Neg(a) => affine(a, -factor, row, slots)?,
        Add(a, b) | Sub(a, b) => {
            affine(a, factor, row, slots)?;
            affine(
                b,
                if matches!(s, Add(..)) {
                    factor
                } else {
                    -factor
                },
                row,
                slots,
            )?;
        }
        Mul(a, b) => match (&**a, &**b) {
            (Const(c), x) | (x, Const(c)) => affine(x, factor * c, row, slots)?,
            _ => return None,
        },
        Div(a, b) => {
            let Const(c) = **b else { return None };
            affine(a, factor / c, row, slots)?;
        }
        _ => return None,
    }
    Some(())
}

impl Program {
    /// Preserve the single-field contract for existing scalar-only callers.
    pub fn uniform_diffusion(&self) -> Result<UniformDiffusion, String> {
        if self.mask.is_some() {
            return Err("use uniform_system to retain the active region".into());
        }
        let plan = self.uniform_system()?;
        let [row] = plan.components.as_slice() else {
            return Err("expected a single uniform diffusion equation".into());
        };
        if !row.reactions.is_empty() {
            return Err("expected constant forcing".into());
        }
        Ok(UniformDiffusion {
            field: row.field,
            rates: row.rates,
            source: row.source,
            outflow: plan.outflow,
            step: plan.step,
        })
    }

    /// Extract explicit constant-coefficient self-diffusion with linear
    /// coupling and constant forcing. At least one field must diffuse.
    pub fn uniform_system(&self) -> Result<UniformSystem, String> {
        let unsupported = || {
            "GPU equations require explicit second-order self-diffusion with constant coefficients, optional linear reactions and constant forcing".to_owned()
        };
        if self.integrator != Integrator::Explicit
            || self.diffusion_scheme != DiffusionScheme::SecondOrder
            || self.equations.iter().all(|e| e.terms.is_empty())
        {
            return Err(unsupported());
        }
        let mut slots = vec![None; self.fields.len()];
        for (j, i) in self.evolved().enumerate() {
            slots[i] = Some(j)
        }
        let mut components = Vec::with_capacity(self.equations.len());
        let mut flux_rates = Vec::with_capacity(self.equations.len());
        for eq in &self.equations {
            let mut row = UniformComponent {
                field: eq.field,
                rates: [0.; 3],
                source: 0.,
                reactions: vec![],
            };
            affine(&eq.source, 1., &mut row, &slots).ok_or_else(unsupported)?;
            for term in &eq.terms {
                let Term::Diffusion {
                    field,
                    scale: Scalar::Const(a),
                    coefficient: Scalar::Const(k),
                } = term
                else {
                    return Err(unsupported());
                };
                if *field != eq.field || *a < 0. || *k < 0. {
                    return Err(unsupported());
                }
                for (i, rate) in row.rates.iter_mut().enumerate() {
                    if self.grid.shape[i] > 1 {
                        let h = self.grid.spacing[i];
                        *rate += a * (k / h / h);
                    }
                }
            }
            // Count the complete box even when a region masks some faces.
            // This safe upper bound matches the device's CFL check and
            // avoids a full mask traversal per component at compile time.
            let outflow = row
                .rates
                .iter()
                .zip(self.grid.shape)
                .map(|(&rate, n)| {
                    rate * if n == 2 && !self.grid.periodic {
                        1.
                    } else {
                        2.
                    }
                })
                .sum::<f64>();
            if !outflow.is_finite()
                || !row.source.is_finite()
                || !row.reactions.iter().all(|(_, a)| a.is_finite())
            {
                return Err("non-finite uniform diffusion parameters".into());
            }
            flux_rates.push(outflow);
            components.push(row);
        }
        let outflow = crate::runtime::uniform_bound(&components, &flux_rates)?;
        let ceiling = self.max_dt.unwrap_or_else(|| {
            if components.iter().any(|c| !c.reactions.is_empty()) {
                (self.duration / 100.).max(f64::from_bits(1))
            } else {
                self.duration
            }
        });
        let step = crate::runtime::checked_step(
            ceiling.min(self.duration),
            outflow,
            self.courant,
            self.fixed_dt,
        )?;
        if step <= 0. {
            return Err("uniform diffusion timestep underflow".into());
        }
        Ok(UniformSystem {
            mask: self.mask.clone(),
            components,
            outflow,
            step,
            stages: self.explicit_stages(self.integrator),
        })
    }
}
