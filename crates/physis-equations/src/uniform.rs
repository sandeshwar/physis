//! A restricted, backend-independent plan for batched explicit diffusion.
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

impl Program {
    /// Validate eligibility for the batched uniform-diffusion backend. Other
    /// fields can be prescribed but cannot affect the source or diffusivity.
    pub fn uniform_diffusion(&self) -> Result<UniformDiffusion, String> {
        let unsupported = || {
            "GPU equations require a single explicit second-order self-diffusion equation with constant coefficients and optional constant source".to_owned()
        };
        let [eq] = self.equations.as_slice() else {
            return Err(unsupported());
        };
        let Scalar::Const(source) = eq.source else {
            return Err(unsupported());
        };
        if self.integrator != Integrator::Explicit
            || self.diffusion_scheme != DiffusionScheme::SecondOrder
            || eq.terms.is_empty()
        {
            return Err(unsupported());
        }
        let mut rates = [0.; 3];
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
            for (i, rate) in rates.iter_mut().enumerate() {
                if self.grid.shape[i] > 1 {
                    let h = self.grid.spacing[i];
                    *rate += a * (k / h / h);
                }
            }
        }
        let outflow = rates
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
        if !outflow.is_finite() || !source.is_finite() {
            return Err("non-finite uniform diffusion parameters".into());
        }
        let step = crate::runtime::checked_step(
            self.max_dt.unwrap_or(self.duration).min(self.duration),
            outflow,
            self.courant,
            self.fixed_dt,
        )?;
        if step <= 0. {
            return Err("uniform diffusion timestep underflow".into());
        }
        Ok(UniformDiffusion {
            field: eq.field,
            rates,
            source,
            outflow,
            step,
        })
    }
}
