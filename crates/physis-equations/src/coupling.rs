//! Advance independent equation programs on an absolute clock and exchange
//! heat across coincident cells or overlapping grids via [HeatExchange::overlap].
//! Each program retains its own solver and
//! stable internal step. The caller chooses exchange times and must refine
//! the exchange interval to assess splitting error.
//!
//! ```
//! use physis_equations::{compile,coupling::{Evolution,HeatExchange}};
//! let items = physis_syntax::parse(r#"
//!     domain D : Volume2D<m> [box: (0..1, 0..1)]
//!     field temp : Scalar<K> @Cell over D = 300<K>
//!     law Heat() over D { d/dt(temp) == 0<K/s> }
//!     solve Test for 2<s> { max_dt: 1<s> }
//! "#).unwrap();
//! let program = compile(&items, Some(4)).unwrap();
//! let mut left = Evolution::from_values(&program,0.,vec![vec![400.;16]]).unwrap();
//! let mut right = Evolution::new(&program).unwrap();
//! let link = HeatExchange { left_capacity:1e6, right_capacity:2e6, conductance:1e6 };
//! let sent = link.advance_to(&mut left,"temp",&mut right,"temp",1.).unwrap();
//! assert!(sent > 0. && left.solution().values[0][0] < 400.);
//! ```

use crate::{
    Program, Solution,
    runtime::{self, Workspace},
};
use physis_core::parse_unit;

mod overlap;
pub use overlap::OverlapExchange;

/// An independent execution with reusable spatial and integrator buffers.
pub struct Evolution<'a> {
    program: &'a Program,
    solution: Solution,
    work: Workspace,
}

impl<'a> Evolution<'a> {
    /// Initialize at t = 0 with the program's own expressions.
    pub fn new(program: &'a Program) -> Result<Self, String> {
        let initial = runtime::initialize(program, 0., None)?;
        Ok(Self::start(program, initial))
    }

    /// Start at absolute time in seconds from one x-fastest SI array per
    /// field in program order, including any prescribed fields. The caller
    /// supplies values on the program's grid, without interpolation. Initial
    /// integrals, solver selection and step counts restart at import time.
    pub fn from_values(
        program: &'a Program,
        time: f64,
        values: Vec<Vec<f64>>,
    ) -> Result<Self, String> {
        let initial = runtime::initialize(program, time, Some(values))?;
        Ok(Self::start(program, initial))
    }

    fn start(program: &'a Program, solution: Solution) -> Self {
        Self {
            program,
            work: Workspace::new(program, &solution),
            solution,
        }
    }
    pub fn program(&self) -> &'a Program {
        self.program
    }
    pub fn solution(&self) -> &Solution {
        &self.solution
    }
    pub fn into_solution(self) -> Solution {
        self.solution
    }

    fn check_end(&self, end: f64) -> Result<(), String> {
        if !end.is_finite() || end <= self.solution.time || end > self.program.duration() {
            return Err("exchange time must advance the clock within the solve duration".into());
        }
        Ok(())
    }

    fn evolve(&mut self, state: &mut Solution, end: f64) -> Result<(), String> {
        runtime::advance(
            self.program,
            state,
            end,
            None,
            |_, _, _| Ok(()),
            &mut self.work,
        )
    }

    /// Advance to absolute time in seconds, truncating the final internal
    /// step if necessary. On error the public state stays unchanged.
    pub fn advance_to(&mut self, end: f64) -> Result<(), String> {
        self.check_end(end)?;
        let mut trial = self.solution.clone();
        self.evolve(&mut trial, end)?;
        self.solution = trial;
        Ok(())
    }

    fn temperature(&self, name: &str) -> Result<usize, String> {
        let fields = self.program.fields();
        let id = self
            .program
            .evolved()
            .find(|&i| fields[i].name == name)
            .ok_or_else(|| format!("expected evolving field '{name}'"))?;
        let unit = parse_unit(&fields[id].unit).map_err(|e| e.to_string())?;
        if !unit.compatible(&parse_unit("K").expect("SI temperature")) {
            return Err(format!("'{name}' must have temperature units"));
        }
        Ok(id)
    }
}

/// Local two-temperature transfer law between overlapping continua.
/// The caller specifies *constant* capacities matching the two models.
/// [Self::advance_to] requires matching cells. Use [Self::overlap] to
/// couple grids with different origins or resolutions.
#[derive(Clone, Copy, Debug)]
pub struct HeatExchange {
    /// Left heat capacity per volume in J/(m³ K).
    pub left_capacity: f64,
    /// Right heat capacity per volume in J/(m³ K).
    pub right_capacity: f64,
    /// Power transferred per unit temperature difference in W/(m³ K).
    pub conductance: f64,
}

impl HeatExchange {
    fn parameters(&self) -> Result<(f64, f64), String> {
        let (cl, cr, g) = (self.left_capacity, self.right_capacity, self.conductance);
        if ![cl, cr].iter().all(|c| c.is_normal() && *c > 0.) || !g.is_finite() || g < 0. {
            return Err(
                "expected positive finite heat capacities and nonnegative finite conductance"
                    .into(),
            );
        }
        // The temperature gap decays at rate G (1/Cl + 1/Cr). Avoid
        // forming Cl*Cr directly and retain small transfers with exp_m1.
        let capacity = cl.min(cr) / (1. + cl.min(cr) / cl.max(cr));
        let rate = g / capacity;
        if !capacity.is_normal() || !rate.is_finite() || (g > 0. && rate == 0.) {
            return Err("exchange rate outside numerical range".into());
        }
        Ok((capacity, rate))
    }

    /// Advance two programs from the same time to one later absolute time.
    /// Apply half an exact exchange, both independent evolutions and another
    /// half exchange. The exchange alone conserves thermal energy, even
    /// with very stiff coupling. Splitting is approximate when other laws
    /// act, and each program can add or remove energy independently.
    ///
    /// Returns the integrated transfer from left to right in J for 3D or
    /// J/m of depth for 2D. Either both states advance or neither does.
    pub fn advance_to(
        &self,
        left: &mut Evolution<'_>,
        left_field: &str,
        right: &mut Evolution<'_>,
        right_field: &str,
        end: f64,
    ) -> Result<f64, String> {
        left.check_end(end)?;
        right.check_end(end)?;
        let a = left.program.grid();
        let b = right.program.grid();
        if left.solution.time != right.solution.time
            || a.dim != b.dim
            || a.shape != b.shape
            || a.origin != b.origin
            || a.spacing != b.spacing
        {
            return Err(
                "thermal exchange requires synchronized clocks and coincident cells".into(),
            );
        }
        let i = left.temperature(left_field)?;
        let j = right.temperature(right_field)?;
        let (cl, cr) = (self.left_capacity, self.right_capacity);
        let (capacity, rate) = self.parameters()?;
        let factor = capacity * -(-0.5 * rate * (end - left.solution.time)).exp_m1();
        if self.conductance > 0. && !factor.is_normal() {
            return Err("exchange rate outside numerical range".into());
        }
        let volume = a.spacing.iter().product::<f64>();
        let mut total = 0.;
        let mut error = 0.;
        let mut exchange = |x: &mut Solution, y: &mut Solution| -> Result<(), String> {
            for (cell, (l, r)) in x.values[i].iter_mut().zip(&mut y.values[j]).enumerate() {
                if left.program.active_mask().is_some_and(|m| !m[cell])
                    || right.program.active_mask().is_some_and(|m| !m[cell])
                {
                    continue;
                }
                let q = factor * (*l - *r);
                *l -= q / cl;
                *r += q / cr;
                let delta = q * volume - error;
                let sum = total + delta;
                error = (sum - total) - delta;
                total = sum;
                if !l.is_finite() || !r.is_finite() || !total.is_finite() {
                    return Err("thermal exchange exceeds numerical range".into());
                }
            }
            Ok(())
        };
        let mut x = left.solution.clone();
        let mut y = right.solution.clone();
        exchange(&mut x, &mut y)?;
        left.evolve(&mut x, end)?;
        right.evolve(&mut y, end)?;
        exchange(&mut x, &mut y)?;
        left.solution = x;
        right.solution = y;
        Ok(total)
    }
}
