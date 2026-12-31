//! A readable, deterministic listing of the numerical program, in SI.
use crate::{Integrator, Program, Scalar, Term};
use std::fmt::{self, Display, Formatter};

struct Expression<'a>(&'a Program, &'a Scalar);

impl Display for Expression<'_> {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        use Scalar::*;
        let show = |s| Expression(self.0, s);
        match self.1 {
            Const(x) => write!(f, "{x}"),
            Field(i) => f.write_str(&self.0.fields[*i].name),
            Coord(i) => write!(f, "x[{i}]"),
            Time => f.write_str("t"),
            Neg(a) => write!(f, "-({})", show(a)),
            Abs(a) => write!(f, "abs({})", show(a)),
            Sin(a) => write!(f, "sin({})", show(a)),
            Cos(a) => write!(f, "cos({})", show(a)),
            Ln(a) => write!(f, "ln({})", show(a)),
            Exp(a) => write!(f, "exp({})", show(a)),
            Sqrt(a) => write!(f, "sqrt({})", show(a)),
            Min(a, b) => write!(f, "min({}, {})", show(a), show(b)),
            Max(a, b) => write!(f, "max({}, {})", show(a), show(b)),
            Pow(a, b) => write!(f, "({} ^ {b})", show(a)),
            Add(a, b) => write!(f, "({} + {})", show(a), show(b)),
            Sub(a, b) => write!(f, "({} - {})", show(a), show(b)),
            Mul(a, b) => write!(f, "({} * {})", show(a), show(b)),
            Div(a, b) => write!(f, "({} / {})", show(a), show(b)),
        }
    }
}

impl Display for Integrator {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Explicit => "SSP-RK2",
            Self::Imex => "IMEX (SSP-RK2 + line-implicit diffusion)",
            Self::Newton => "Newton (line-implicit diffusion + implicit local sources)",
            Self::GlobalNewton => "Global Newton (coupled implicit reactions and diffusion)",
            Self::Auto => "automatic SSP-RK2 or IMEX",
        })
    }
}

impl Display for Program {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        let show = |s| Expression(self, s);
        let g = &self.grid;
        let (solver, method) = self.solver(self.integrator);
        writeln!(f, "solver: {solver} (CPU, {method})")?;
        if self.active_mask().is_some() {
            writeln!(
                f,
                "region: {} active cells, insulated internal walls",
                self.active_cells()
            )?;
        }
        if self.uniform_system().is_ok() {
            writeln!(f, "optional backend: GPU (uniform diffusion)")?;
        }
        if self.diffusion_scheme == crate::DiffusionScheme::LimitedFourthOrder {
            writeln!(f, "constant self-diffusion: limited fourth order")?;
        }
        writeln!(
            f,
            "grid: {:?}, spacing {:?} m, boundary {}",
            &g.shape[..g.dim],
            &g.spacing[..g.dim],
            if g.periodic { "periodic" } else { "no_flux" }
        )?;
        writeln!(
            f,
            "duration: {} s, max Courant: {}",
            self.duration, self.courant
        )?;
        if let Some(dt) = self.max_dt {
            writeln!(
                f,
                "{} dt: {dt} s",
                if self.fixed_dt { "fixed" } else { "max" }
            )?;
        }
        for field in &self.fields {
            writeln!(
                f,
                "field {} (declared <{}>), initial SI value: {}",
                field.name,
                field.unit,
                show(&field.initial)
            )?;
        }
        for field in &self.derived {
            writeln!(
                f,
                "field {} (declared <{}>), defined as: {}",
                field.name,
                field.unit,
                show(&field.value)
            )?;
        }
        for eq in &self.equations {
            writeln!(f, "d/dt({}):", self.fields[eq.field].name)?;
            for term in &eq.terms {
                match term {
                    Term::Diffusion {
                        scale,
                        coefficient,
                        field,
                    } => writeln!(
                        f,
                        "  diffusion: {} * div({} * grad({}))",
                        show(scale),
                        show(coefficient),
                        self.fields[*field].name
                    )?,
                    Term::Advection {
                        scale,
                        velocity,
                        field,
                        conservative,
                    } => {
                        let v = velocity[..g.dim]
                            .iter()
                            .map(|x| show(x).to_string())
                            .collect::<Vec<_>>()
                            .join(", ");
                        let name = &self.fields[*field].name;
                        if *conservative {
                            writeln!(
                                f,
                                "  conservative advection: -({}) * div(({v}) * {name})",
                                show(scale)
                            )?;
                        } else {
                            writeln!(
                                f,
                                "  advection: -({}) * (({v}) · grad({name}))",
                                show(scale)
                            )?;
                        }
                    }
                }
            }
            if eq.source != Scalar::Const(0.) || eq.terms.is_empty() {
                writeln!(f, "  source: {}", show(&eq.source))?;
            }
        }
        Ok(())
    }
}
