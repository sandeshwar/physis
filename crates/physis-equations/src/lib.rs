//! Compilation of scalar and vector evolution laws into a coupled method of lines.
//!
//! The compiler isolates time derivatives, resolves symbolic dependencies and
//! retains the distinction between cell factors and face fluxes. The same
//! program can be run repeatedly with independent state and observation sinks.
//! All numerical values (including coordinates, time and output) are in SI.
//!
//! ```
//! let items = physis_syntax::parse(r#"
//!     domain Plate : Volume2D<m> [box: (0..1, 0..1)]
//!     field temp : Scalar<K> @Cell over Plate = 290<K>
//!     law Heating() over Plate { d/dt(temp) == 2<K/s> }
//!     solve Warm for 3<s> { timestep: fixed(dt: 0.5<s>) }
//! "#).unwrap();
//! let program = physis_equations::compile(&items, Some(4)).unwrap();
//! let result = physis_equations::run(&program, None, |_, _, _| Ok(())).unwrap();
//! assert_eq!(result.values[0], vec![296.0; 16]);
//! ```

mod algebra;
mod compile;
pub mod coupling;
pub mod dae;
mod display;
pub mod eigen;
mod expr;
pub mod fem;
pub mod fem_elastic;
pub mod fem_elastic_p2;
pub mod fem_p2;
mod normalize;
pub mod optimize;
mod runtime;
pub mod stochastic;
pub mod tensor;
mod uniform;
pub use uniform::{UniformComponent, UniformDiffusion, UniformSystem};

pub use compile::compile;
pub use fem_elastic::{
    ElasticityParams, FemElasticError, l2_error, solve_elasticity, strain_energy,
};
pub use fem_p2::{FemP2Error, P2Mesh, l2_error_p2, lift_to_p2, solve_poisson_p2};
use physis_syntax::Span;
pub use runtime::{
    ElasticityDispatch, TetSolution, elasticity_dispatch, run, run_tetrahedral, run_with_initial,
    run_with_initial_at, run_with_initial_at_seeded, total_steps,
};

/// A compilation failure anchored to an expression or declaration.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Error {
    pub span: Span,
    pub message: String,
}

impl Error {
    fn new(span: Span, message: impl Into<String>) -> Self {
        Self {
            span,
            message: message.into(),
        }
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for Error {}

/// Uniform Cartesian cells. The third extent of a plane is one.
#[derive(Debug, Clone)]
pub struct Grid {
    pub dim: usize,
    pub shape: [usize; 3],
    pub origin: [f64; 3],
    pub spacing: [f64; 3],
    pub periodic: bool,
}

/// A scalar field in source declaration order. Unit names refer to the
/// original declarations. Raw solution values use the corresponding SI units.
#[derive(Debug, Clone)]
pub struct Field {
    pub name: String,
    pub unit: String,
    pub initial: Scalar,
}

/// A field eliminated by its own algebraic law. It has no state of its own;
/// its definition is evaluated on the solution.
#[derive(Debug, Clone)]
pub struct DerivedField {
    pub name: String,
    pub unit: String,
    pub value: Scalar,
}

/// Spatial discretization for constant-coefficient self-diffusion.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum DiffusionScheme {
    /// Two-point face differences, with second-order spatial accuracy.
    #[default]
    SecondOrder,
    /// Correct the face differences to give a fourth-order Laplacian where
    /// smooth. Limit the correction near sharp fronts to keep flux downhill.
    /// The time integrator remains second order.
    LimitedFourthOrder,
}

/// Time stepping for the compiled equations.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum Integrator {
    /// Apply SSP-RK2 to all terms, or SSP-RK3 when fields feed back on
    /// each other (see [`Program::method`]).
    #[default]
    Explicit,
    /// Follow the same explicit stages on sources, transport and cross-diffusion with
    /// backward Euler line solves for self-diffusion. This splitting is
    /// first order in time and requires the second-order spatial stencil.
    Imex,
    /// As IMEX, with a coupled backward Euler solve for local sources
    /// after transport and diffusion. Uses a damped Newton iteration.
    Newton,
    /// Solve sources, self-diffusion and cross-diffusion together at the
    /// new time with a sparse Newton method. Advection remains explicit.
    GlobalNewton,
    /// Choose IMEX when self-diffusion limits the initial target step.
    /// Keep the explicit method for the limited fourth-order stencil.
    Auto,
}

/// A validated execution plan. Field references have been replaced by indices.
#[derive(Debug, Clone)]
pub struct Program {
    grid: Grid,
    mask: Option<std::sync::Arc<[bool]>>,
    fields: Vec<Field>,
    equations: Vec<Equation>,
    /// Algebraic fields eliminated at compile time by explicit substitution
    /// (see `compile` DAE classification), in elimination order. Empty for
    /// ordinary ODE programs. Eliminated fields are absent from `fields`.
    algebraic_eliminated: Vec<String>,
    /// Definitions of the eliminated fields, for reporting them.
    derived: Vec<DerivedField>,
    /// Algebraic fields kept in the state and solved pointwise in-loop at
    /// every RK stage (see `compile` DAE classification), in declaration
    /// order. Unlike eliminated fields they appear in `fields()` and in
    /// `Solution::values`. Empty when there are no pointwise laws.
    dae_pointwise: Vec<String>,
    /// Pointwise algebraic residuals `lhs - rhs` lowered to `Scalar`
    /// expressions, one per pointwise algebraic law statement, in law
    /// order. Aligned with `dae_pointwise_indices` for the coupled
    /// per-cell Newton solve in the runtime.
    dae_residuals: Vec<Scalar>,
    /// Field indices of `dae_pointwise` names in `fields` order.
    dae_pointwise_indices: Vec<usize>,
    /// Spatially-coupled (Helmholtz) algebraic field solved in-loop per
    /// RK stage, if any. Kept in `fields`/`Solution::values` like the
    /// pointwise fields; see [`SpatialAlgebraic`] for the accepted forms.
    dae_spatial: Option<SpatialAlgebraic>,
    /// Runtime lowering of the spatial law: field index plus the
    /// remainder expression `expr` in `(I - a*L_h) z = expr`.
    dae_spatial_spec: Option<SpatialSpec>,
    tensor_classification: TensorClassification,
    elasticity: Option<ElasticitySpec>,
    advection_classification: AdvectionClassification,
    duration: f64,
    courant: f64,
    max_dt: Option<f64>,
    fixed_dt: bool,
    diffusion_scheme: DiffusionScheme,
    integrator: Integrator,
}

/// A spatially-coupled algebraic law of Helmholtz type detected at
/// compile time: a single algebraic field `z` whose law, after expansion
/// of `let` bindings, function calls and material parameters, is linear
/// in `z` with one constant-coefficient Laplacian term. Writing `L` for
/// `div(grad(z))` (also accepted spelled `laplacian(z)`), the accepted
/// canonical forms are exactly the additive rearrangements whose
/// `lhs - rhs` decomposition is, up to a nonzero constant factor and an
/// overall sign, `z - a*L(z) - expr == 0` with `a != 0` a numeric literal
/// (SI-converted, e.g. `0.01<m^2>`) or a constant material parameter,
/// `expr` mentioning only differential or prescribed fields, `t`,
/// coordinates and constants -- no other algebraic field, no
/// `grad`/`div` of any field, and no product involving `z`. Examples:
/// `z == expr + a*div(grad(z))`, `a*div(grad(z)) + expr == z`,
/// `z - a*div(grad(z)) == expr`, `0 == expr + a*div(grad(z)) - z`.
/// The runtime solves `(I - a*L_h) z = expr` per RK stage (conjugate
/// gradients on the program grid), where `L_h` is the same cell-centred
/// stencil the diffusion terms use (periodic wrap, or mirrored
/// no-flux/inactive faces). Nonlinear-in-`z`, gradient-coupled or
/// multiply-coupled spatial laws keep the compile error directing the
/// caller to the library DAE solver.
#[derive(Debug, Clone, PartialEq)]
pub struct SpatialAlgebraic {
    /// The algebraic field name.
    pub field: String,
    /// Coefficient `a` in `(I - a*L) z = expr` (SI, m^2 for a
    /// dimensionless `z`); nonzero by construction.
    pub lap_coeff: f64,
    /// Grid dimension of the program this was detected on.
    pub dim: usize,
    /// Cells per axis (x-fastest; extent 1 beyond `dim`).
    pub shape: [usize; 3],
    /// Cell spacing per axis in metres.
    pub spacing: [f64; 3],
    /// Whether the program grid wraps periodically; otherwise the
    /// Laplacian uses mirrored (no-flux) boundary cells.
    pub periodic: bool,
}

/// Runtime lowering of a [`SpatialAlgebraic`] law.
#[derive(Debug, Clone)]
pub(crate) struct SpatialSpec {
    pub(crate) index: usize,
    pub(crate) lap_coeff: f64,
    pub(crate) expr: Scalar,
}

/// Classification of tensor-valued laws detected during compilation.
///
/// `TensorLaw` programs are classified but not executed by the
/// finite-volume runtime; `run` returns an error directing the caller to
/// the tensor library API. `IsotropicElasticity2d` programs are dispatched
/// to [`tensor::Elasticity2d`] by `run`, as are `ThermoElastic2d` and
/// `AnisotropicElasticity2d` programs.
///
/// Isotropic classification requires, in a flat material binding, numeric
/// `lambda` and `mu` parameters (in Pa). Because `mu` is reserved by the
/// checker for viscosity (Pa·s), the accepted shear-modulus names are
/// `lame_mu` and `shear_modulus` (a Pa-valued `mu` is also accepted but is
/// rejected earlier by the checker); `lambda` is accepted as spelled.
///
/// Thermoelastic classification additionally requires, in that same flat
/// material binding, a numeric linear thermal expansion coefficient
/// `alpha` or `thermal_expansion` (1/K; an optional `t_ref` /
/// `reference_temperature` binding in K gives the stress-free reference
/// temperature, defaulting to 0 K), and a temperature scalar field
/// mentioned in a stress statement. The accepted detection pattern is
/// precise: a single law statement (expanded through `let` bindings) that
/// mentions both the declared `SymTensor` stress field (or defines a
/// `SymTensor`-typed `let`) and a scalar field recognised as temperature
/// (declared in kelvin, or named `temperature` / `temp` / `T`). Programs
/// missing either half classify as plain `IsotropicElasticity2d`. The
/// dispatch freezes that temperature field at its declared initial values
/// for the whole mechanical run; coupled thermal evolution is left to
/// composing the [`tensor::Elasticity2d`] library API.
///
/// Anisotropic classification instead requires, in a flat material
/// binding, numeric Voigt stiffness coefficients `c11`, `c22`, `c12`,
/// and `c66` (Pa; `c16` and `c26` are optional and default to 0),
/// packed in [`TensorClassification::AnisotropicElasticity2d`] as
/// `[C11, C22, C12, C66, C16, C26]`, together with the isotropic
/// structural pattern and no `lambda`/`lame_mu` binding. Supplying both
/// stiffness specifications, an indefinite stiffness matrix, or an
/// `alpha` thermal-expansion binding alongside `c11`..`c66` is a
/// compile error (anisotropic thermoelasticity is not dispatched).
#[derive(Debug, Clone, PartialEq)]
pub enum TensorClassification {
    /// No tensor field, tensor-valued `let`, or symmetric-gradient pattern.
    None,
    /// Tensor law(s) present. `fields` lists declared `SymTensor` field
    /// names, or tensor-valued `let` names when no field is declared.
    TensorLaw { fields: Vec<String> },
    /// Two-dimensional isotropic elasticity with Lame parameters from a
    /// flat material binding, a vector displacement field, a symmetric
    /// tensor stress field, and a momentum law with a time derivative of
    /// a vector field.
    IsotropicElasticity2d { lambda: f64, mu: f64 },
    /// Two-dimensional thermoelasticity: the isotropic criteria above,
    /// plus a temperature scalar field mentioned in a stress statement
    /// and a numeric `alpha` / `thermal_expansion` binding (1/K) in the
    /// same flat material binding as `lambda` / `mu`. Stress uses the
    /// elastic strain `eps - e * (T - T_ref) * I`, where the expansion `e`
    /// within the plane follows from the thermal stress the law states (see
    /// [`tensor::Elasticity2d::set_thermal_expansion`]), with `T` frozen at
    /// the temperature field's declared initial values during dispatch.
    ThermoElastic2d { lambda: f64, mu: f64, alpha: f64 },
    /// Two-dimensional anisotropic elasticity: the isotropic structural
    /// pattern (2D, vector displacement, `SymTensor` stress in a law,
    /// momentum law), but with a general Voigt stiffness matrix from
    /// flat material bindings `c11`, `c22`, `c12`, `c66` (all Pa) and
    /// optional `c16`, `c26` (Pa, default 0), and no Lame parameters.
    /// `c` is the packed order `[C11, C22, C12, C66, C16, C26]` for the
    /// strain vector `[eps_xx, eps_yy, gamma_xy]`;
    /// `sigma = C * [eps_xx, eps_yy, gamma_xy]` must be positive
    /// definite. Dispatched to [`tensor::Elasticity2d`] with the
    /// stiffness matrix set, stress output `[sxx, syy, sxy]` as usual.
    AnisotropicElasticity2d { c: [f64; 6] },
}

/// Classification of constant-coefficient linear advection laws
/// detected during compilation on normalized `Term`s (see below).
///
/// Detection layer: the compiler's normalized [`Term::Advection`]s,
/// not the raw AST. Normalization has already expanded `let`
/// bindings, function calls and material parameters, isolated the
/// time derivative and folded SI units, so a law spelled
/// `d/dt(u) + div(a*u) == 0` and the same law spelled
/// `d/dt(u) == -div(a*u)` reach the identical term list. Both the
/// conservative `div(a*u)` form and the non-conservative `a . grad(u)`
/// form are accepted: with a constant velocity vector they are the
/// same PDE (`div(a) = 0`), and normalization records the signed
/// effective velocity `scale * velocity` either way.
///
/// All of the following must hold, otherwise the classification is
/// `None` and the program keeps the finite-volume path unchanged:
///
/// - the grid is periodic (`boundary: periodic`, no active mask);
/// - exactly one evolved scalar field remains after DAE
///   elimination, with no pointwise/spatial algebraic law;
/// - exactly one equation, for that field, with zero source and
///   at least one term, every term an `Advection` of that field
///   (any `Diffusion` term, e.g. a `div(k grad u)` contribution,
///   disqualifies the program);
/// - every advection scale and velocity component folds to a
///   finite constant (a coordinate-, time- or field-dependent
///   velocity such as `v = sin(x)` or an evolved field disqualifies
///   the program); the summed effective velocity is nonzero.
///
/// Dispatch (by `run`, degree `p = 2` fixed): each grid cell is one
/// DG element. Declared initial cell values seed the DG nodal
/// values as a constant per element (the documented projection,
/// applied to the per-cell base state the finite-volume path would
/// also start from); after stepping, each cell value is the
/// LGL-weighted nodal average over its element. The nominal step
/// is the solve block's fixed/maximum `dt` when set, else the DG
/// stable step; each nominal step is subdivided internally into
/// DG stable substeps. `Solution::steps` counts nominal steps
/// (equal to [`Program::total_steps`] for fixed-step programs).
/// Initial-state overrides are rejected for DG-classified
/// programs (as for elasticity dispatch), so chunked session
/// drivers keep the direct `run` path authoritative; use the
/// `physis-discir` DG library APIs directly for custom states.
///
/// `DgAdvection1d`: the effective velocity is parallel to a single
/// coordinate axis (`axis`, signed `velocity` along it). Fibers
/// along that axis decouple exactly for constant-coefficient
/// periodic pure advection, and each fiber is advanced with a
/// one-dimensional `Dg1d` solver (a true 1D grid has one fiber;
/// higher-dimensional grids with single-axis velocity have one
/// fiber per transverse cell line). `Dg1d` requires a nonnegative
/// wave speed, so a negative velocity is integrated on the
/// reflected fiber (element order reversed, results reversed back).
/// Note the language currently has no 1D domain type (Volume2D /
/// Volume3D only, enforced by the checker), so in practice
/// `DgAdvection1d` arises from single-axis velocity on 2D/3D grids.
///
/// `DgAdvection2d`: a 2D grid whose effective velocity has both
/// components nonzero, advanced with one `Dg2d` solver. A 3D grid
/// with two or three nonzero velocity components is not
/// classified (`None`).
#[derive(Debug, Clone, PartialEq)]
pub enum AdvectionClassification {
    /// Not a single-field constant-coefficient periodic linear
    /// advection law; the finite-volume path executes the program.
    None,
    /// Constant velocity parallel to coordinate `axis` (signed
    /// component `velocity` along that axis); dispatched to
    /// per-fiber `physis_discir::dg::Dg1d` at degree 2.
    DgAdvection1d { velocity: f64, axis: usize },
    /// Two-dimensional constant velocity with both components
    /// nonzero (`velocity = [a, b]` in
    /// `u_t + a*u_x + b*u_y = 0`); dispatched to
    /// `physis_discir::dg2d::Dg2d` at degree 2.
    DgAdvection2d { velocity: [f64; 2] },
}
/// Execution plan for isotropic elasticity dispatch. Field indices refer
/// to `Program::fields` in declaration order: the displacement entry is
/// flattened `[ux, uy]` per node and the stress entry flattened
/// `[sxx, syy, sxy]` per node, both x-fastest like `tensor::Elasticity2d`.
/// For thermoelastic dispatch `temperature` indexes the scalar temperature
/// field whose declared initial values seed `Elasticity2d`; they are held
/// fixed for the run. Plain isotropic dispatch sets `alpha = 0` and no
/// temperature field, preserving the original arithmetic exactly.
/// Anisotropic dispatch sets `stiffness` to the Voigt matrix (with
/// `lambda`/`mu` holding its `C12`/`C66` isotropic part) and
/// `alpha = 0` with no temperature field.
#[derive(Debug, Clone)]
pub(crate) struct ElasticitySpec {
    pub(crate) lambda: f64,
    pub(crate) mu: f64,
    pub(crate) rho: f64,
    pub(crate) displacement: usize,
    pub(crate) stress: usize,
    pub(crate) velocity: Option<usize>,
    pub(crate) init: [f64; 2],
    /// Free expansion within the plane.
    pub(crate) alpha: f64,
    pub(crate) t_ref: f64,
    pub(crate) temperature: Option<usize>,
    pub(crate) stiffness: Option<[[f64; 3]; 3]>,
}

impl Program {
    /// Choose the time integration method. Explicit SSP-RK2 is the default.
    #[must_use]
    pub fn with_integrator(mut self, integrator: Integrator) -> Self {
        self.integrator = integrator;
        self
    }

    /// The requested integration method, before automatic selection.
    pub fn integrator(&self) -> Integrator {
        self.integrator
    }

    /// Set the scheme for diffusion of a field into itself with constant
    /// scale and diffusivity. Other diffusion terms retain harmonic two-point
    /// fluxes. The limited scheme can require smaller fixed timesteps.
    #[must_use]
    pub fn with_diffusion_scheme(mut self, scheme: DiffusionScheme) -> Self {
        self.diffusion_scheme = scheme;
        self
    }

    pub fn grid(&self) -> &Grid {
        &self.grid
    }
    /// Restrict this program to an arbitrary set of whole cells. Supply
    /// one flag per cell in x-fastest order. Faces between active and
    /// inactive cells are insulated, including across periodic seams.
    /// A mask replaces the previous restriction, if any.
    ///
    /// # Errors
    ///
    /// Returns an error for a mismatched length or an empty active region.
    pub fn with_active_mask(mut self, mask: Vec<bool>) -> Result<Self, String> {
        if mask.len() != self.grid.shape.iter().product::<usize>() {
            return Err("region mask must have one entry per grid cell".into());
        }
        if !mask.contains(&true) {
            return Err("region contains no active cells at this resolution".into());
        }
        self.mask = mask.contains(&false).then(|| mask.into());
        Ok(self)
    }
    /// Active cells in x-fastest order. A full box has no stored mask.
    pub fn active_mask(&self) -> Option<&[bool]> {
        self.mask.as_deref()
    }
    /// Cell count for spatial means and total physical volume.
    pub fn active_cells(&self) -> usize {
        self.active_mask().map_or_else(
            || self.grid.shape.iter().product(),
            |m| m.iter().filter(|&&on| on).count(),
        )
    }
    pub fn fields(&self) -> &[Field] {
        &self.fields
    }
    /// Declared field names in declaration order.
    pub fn field_names(&self) -> impl Iterator<Item = &str> + '_ {
        self.fields.iter().map(|f| f.name.as_str())
    }
    pub fn duration(&self) -> f64 {
        self.duration
    }
    /// Steps in a run at the program's nominal timestep; exact for
    /// fixed-timestep programs. See [`total_steps`].
    pub fn total_steps(&self) -> usize {
        total_steps(self)
    }
    /// Source equations in normalized form with field indices resolved.
    pub fn equations(&self) -> &[Equation] {
        &self.equations
    }

    /// Algebraic fields eliminated by explicit substitution at compile
    /// time, in elimination order. Empty when the program has no explicit
    /// algebraic laws. Eliminated fields do not appear in `fields()` or in
    /// `Solution::values`; their expressions were substituted into every
    /// remaining law before normalization. [`Program::derived`] gives them
    /// back as outputs.
    pub fn algebraic_eliminated(&self) -> &[String] {
        &self.algebraic_eliminated
    }

    /// The eliminated fields as outputs. A field whose definition holds a
    /// spatial derivative is left out: it exists only inside the laws that
    /// read it.
    pub fn derived(&self) -> &[DerivedField] {
        &self.derived
    }

    /// Evaluates a derived field on `values`, indexed as in [`Solution::values`].
    ///
    /// # Errors
    ///
    /// Reports an unknown index or a non-finite value.
    pub fn derived_values(
        &self,
        index: usize,
        values: &[Vec<f64>],
        time: f64,
    ) -> Result<Vec<f64>, String> {
        let field = self.derived.get(index).ok_or("unknown derived field")?;
        runtime::sample(self, &field.value, values, time)
            .map_err(|e| format!("field {}: {e}", field.name))
    }

    /// Algebraic fields with pointwise nonlinear laws solved in-loop at
    /// every RK stage (coupled per-cell Newton), in declaration order.
    /// Empty when the program has no pointwise algebraic laws. Unlike
    /// [`Program::algebraic_eliminated`] fields, these keep state slots
    /// in `fields()` and `Solution::values`.
    pub fn dae_pointwise(&self) -> &[String] {
        &self.dae_pointwise
    }

    /// Spatially-coupled (Helmholtz) algebraic law detected at compile
    /// time, if any: a single algebraic field solved per RK stage by
    /// conjugate gradients on `(I - a*L_h) z = expr`. See
    /// [`SpatialAlgebraic`] for the accepted forms. The field keeps its
    /// state slot in `fields()` and `Solution::values`.
    pub fn dae_spatial(&self) -> Option<&SpatialAlgebraic> {
        self.dae_spatial.as_ref()
    }

    /// Tensor classification detected at compile time. Execution is
    /// dispatched only for `IsotropicElasticity2d`, `ThermoElastic2d`,
    /// and `AnisotropicElasticity2d`; see [`TensorClassification`].
    pub fn tensor_classification(&self) -> &TensorClassification {
        &self.tensor_classification
    }

    /// Constant-coefficient linear-advection classification detected
    /// at compile time. Classified programs are dispatched to the
    /// discontinuous Galerkin solvers in `physis-discir` by `run`;
    /// see [`AdvectionClassification`].
    pub fn advection_classification(&self) -> &AdvectionClassification {
        &self.advection_classification
    }

    /// The number of explicit stages per step: two, or three when evolving
    /// fields feed back on each other. Such a system can oscillate without
    /// damping, and two stages would amplify that at any step size.
    pub fn explicit_stages(&self, integrator: Integrator) -> usize {
        if runtime::has_feedback(self, integrator) {
            3
        } else {
            2
        }
    }

    /// The solver this program is dispatched to and its time integrator, as
    /// reported by a run.
    pub fn solver(&self, integrator: Integrator) -> (&'static str, String) {
        if self.elasticity.is_some() {
            ("finite difference elasticity", "velocity Verlet".into())
        } else if self.advection_classification != AdvectionClassification::None {
            ("discontinuous Galerkin, degree 2", "RK4".into())
        } else {
            ("compiled finite volume", self.method(integrator))
        }
    }

    /// The name of the finite-volume method that `integrator` runs this
    /// program with.
    pub fn method(&self, integrator: Integrator) -> String {
        let name = integrator.to_string();
        if self.explicit_stages(integrator) == 3 {
            name.replace("SSP-RK2", "SSP-RK3")
        } else {
            name
        }
    }

    /// Indices of the evolving fields in equation order.
    pub fn evolved(&self) -> impl Iterator<Item = usize> + '_ {
        self.equations.iter().map(|eq| eq.field)
    }
    /// Iterator over the discrete operators for each equation.
    pub fn operators(&self, field: usize) -> impl Iterator<Item = &'static str> + '_ {
        self.equations
            .iter()
            .filter(move |eq| eq.field == field)
            .flat_map(|eq| {
                eq.terms
                    .iter()
                    .map(|term| match term {
                        Term::Diffusion { .. } => "diffusion",
                        Term::Advection {
                            conservative: true, ..
                        } => "conservative advection",
                        Term::Advection {
                            conservative: false,
                            ..
                        } => "advection",
                    })
                    .chain((eq.source != Scalar::Const(0.)).then_some("source"))
            })
    }
}

/// Values are indexed by field and then by cell with x varying fastest.
/// Inactive cells retain a zero placeholder in the full rectangular array.
#[derive(Debug, Clone)]
pub struct Solution {
    /// The method actually selected for execution.
    pub integrator: Integrator,
    pub values: Vec<Vec<f64>>,
    pub initial_integrals: Vec<f64>,
    pub steps: usize,
    pub time: f64,
    /// Maximum Courant estimate of the explicit terms only.
    pub max_courant: f64,
}

/// Pointwise scalar expression over SI values and resolved field indices.
#[derive(Debug, Clone, PartialEq)]
pub enum Scalar {
    Const(f64),
    Field(usize),
    Coord(usize),
    Time,
    Neg(Box<Scalar>),
    Abs(Box<Scalar>),
    Sin(Box<Scalar>),
    Cos(Box<Scalar>),
    Exp(Box<Scalar>),
    Ln(Box<Scalar>),
    Sqrt(Box<Scalar>),
    Add(Box<Scalar>, Box<Scalar>),
    Sub(Box<Scalar>, Box<Scalar>),
    Mul(Box<Scalar>, Box<Scalar>),
    Div(Box<Scalar>, Box<Scalar>),
    Min(Box<Scalar>, Box<Scalar>),
    Max(Box<Scalar>, Box<Scalar>),
    Pow(Box<Scalar>, i32),
}

/// The time derivative of one field equals its source plus all spatial terms.
#[derive(Debug, Clone)]
pub struct Equation {
    pub field: usize,
    pub source: Scalar,
    pub terms: Vec<Term>,
}

/// Discrete spatial operators. The scale multiplies the cell update.
#[derive(Debug, Clone)]
pub enum Term {
    /// Positive divergence of a coefficient times the field gradient.
    Diffusion {
        scale: Scalar,
        coefficient: Scalar,
        field: usize,
    },
    /// Negative divergence of the advective flux, or negative velocity dot gradient.
    Advection {
        scale: Scalar,
        velocity: [Scalar; 3],
        field: usize,
        conservative: bool,
    },
}
