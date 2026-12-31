//! Flagship materials-design loop, step 2 for Physis.
//!
//! Pipeline: (1) estimate elastic moduli of an argon-like
//! Lennard-Jones FCC solid from the static virial stress response,
//! (2) record the result as a versioned material record,
//! (3) write a material registry and validate a full-coverage
//! material assignment on a beam mesh, (4) verify the moduli with
//! a P2 FEM uniaxial-extension solve, (5) write the displacement
//! field as a .npy array, (6) optimise the beam aspect ratio with
//! BFGS against a stiffness requirement, and (7) emit a JSON
//! summary. Self-checks (FEM modulus recovery within 5 percent,
//! optimum aspect in [1.3, 1.7]) exit nonzero on failure.
//!
//! Usage: cargo run -p physis-sim --example materials_design -- <output_dir>

use std::fs::File;
use std::io::Write as _;
use std::path::Path;

use physis_equations::fem::{TetMesh, unit_cube_tet_mesh};
use physis_equations::fem_elastic::ElasticityParams;
use physis_equations::fem_elastic_p2::{FemElasticP2Error, solve_elasticity_p2, strain_energy_p2};
use physis_equations::fem_p2::P2Mesh;
use physis_equations::optimize::bfgs;
use physis_io::formats::write_npy_value;
use physis_materials::assignment::{MaterialAssignment, assignments_cover, validate_assignment};
use physis_materials::registry::MaterialLibrary;
use physis_materials::{MaterialClass, MaterialRecord, Property, builtin_library};
use physis_sim::md::{BOLTZMANN, LjParams, MdSystem, estimate_uniaxial_moduli, fcc_lattice};

const MATERIAL_ID: &str = "lj_fcc_argon_model";
const EPSILON_OVER_KB_K: f64 = 120.0;
const SIGMA_M: f64 = 3.4e-10;
const ATOM_MASS_KG: f64 = 6.634e-26;
const CUTOFF_OVER_SIGMA: f64 = 2.5;
const REDUCED_DENSITY: f64 = 1.09;
/// Four cells: with three, half the box (2.31 sigma) is below the cutoff.
const N_CELLS: usize = 4;
const BEAM_LENGTH_M: f64 = 10.0;
const BEAM_WIDTH_M: f64 = 1.0;
const BEAM_HEIGHT_M: f64 = 1.0;
const END_TOL_M: f64 = 1e-9;
/// Verification mesh divisions per unit-cube edge. Finer meshes
/// resolve the clamped-end boundary layer better: the recovered
/// modulus excess over the input modulus falls from about 8
/// percent at n = 2 to about 2.7 percent at n = 6 for this
/// Poisson ratio, inside the 5 percent self-check gate.
const VERIFY_MESH_N: usize = 6;
const PROBE_MESH_N: usize = 2;
const PROBE_DELTA_M: f64 = 0.01;

fn lame_params(youngs_pa: f64, poisson: f64) -> ElasticityParams {
    ElasticityParams {
        lambda: youngs_pa * poisson / ((1.0 + poisson) * (1.0 - 2.0 * poisson)),
        mu: youngs_pa / (2.0 * (1.0 + poisson)),
    }
}

fn beam_mesh(n: usize, length: f64, width: f64, height: f64) -> TetMesh {
    let mut mesh = unit_cube_tet_mesh(n);
    for node in &mut mesh.nodes {
        node[0] *= length;
        node[1] *= width;
        node[2] *= height;
    }
    mesh
}

fn axial_extension_solve(
    mesh: &TetMesh,
    params: &ElasticityParams,
    length: f64,
    delta: f64,
) -> Result<(Vec<[f64; 3]>, P2Mesh), FemElasticP2Error> {
    solve_elasticity_p2(
        mesh,
        params,
        |_| [0.0; 3],
        |p| {
            if p[0] <= END_TOL_M {
                Some([0.0; 3])
            } else if p[0] >= length - END_TOL_M {
                Some([delta, 0.0, 0.0])
            } else {
                None
            }
        },
    )
}

/// Axial stiffness 2U/delta^2 of the coarse probe beam at the
/// given height. Non-positive or non-finite heights and failed
/// solves return zero stiffness so the optimiser objective stays
/// finite at trial points outside the feasible region.
fn probe_stiffness(height: f64, params: &ElasticityParams) -> f64 {
    if !height.is_finite() || height <= 0.05 {
        return 0.0;
    }
    let mesh = beam_mesh(PROBE_MESH_N, BEAM_LENGTH_M, BEAM_WIDTH_M, height);
    match axial_extension_solve(&mesh, params, BEAM_LENGTH_M, PROBE_DELTA_M) {
        Ok((u, p2_mesh)) => {
            2.0 * strain_energy_p2(&p2_mesh, params, &u) / (PROBE_DELTA_M * PROBE_DELTA_M)
        }
        Err(_) => 0.0,
    }
}

fn property(name: &str, value: f64, unit: &str, uncertainty: f64) -> Property {
    Property {
        name: name.to_string(),
        value,
        unit: unit.to_string(),
        uncertainty,
        temp_coeff_per_k: 0.0,
        temp_coeff2_per_k2: 0.0,
        source: String::new(),
        temp_range_k: None,
    }
}

fn run(output_dir: &Path) -> Result<(), String> {
    // ---- Step 1: MD virial estimate on an LJ FCC solid ----
    // FCC has 4 atoms per conventional cell, so the reduced
    // density 1.09 sigma^-3 fixes a = (4/1.09)^(1/3) sigma.
    let lattice_constant = (4.0 / REDUCED_DENSITY).cbrt() * SIGMA_M;
    let (positions, box_length) =
        fcc_lattice(N_CELLS, lattice_constant).map_err(|e| format!("fcc_lattice: {e}"))?;
    let n_atoms = positions.len();
    let params = LjParams {
        epsilon: EPSILON_OVER_KB_K * BOLTZMANN,
        sigma: SIGMA_M,
        cutoff: CUTOFF_OVER_SIGMA * SIGMA_M,
    };
    let mut system = MdSystem::new(
        positions,
        vec![[0.0; 3]; n_atoms],
        vec![ATOM_MASS_KG; n_atoms],
        [box_length; 3],
        params,
    )
    .map_err(|e| format!("MdSystem::new: {e}"))?;
    system.compute_forces();
    let pressure = system.pressure_tensor();
    let estimate = estimate_uniaxial_moduli(&system, &[-0.004, -0.002, 0.002, 0.004])
        .map_err(|e| format!("estimate_uniaxial_moduli: {e}"))?;
    let (c11, c12) = (estimate.c11, estimate.c12);
    let youngs = estimate.youngs;
    let poisson = estimate.poisson;
    let bulk = estimate.bulk_modulus;
    let volume = box_length * box_length * box_length;
    let density = n_atoms as f64 * ATOM_MASS_KG / volume;
    println!("MD: atoms={n_atoms} box={box_length:.6e} m density={density:.6} kg/m^3");
    println!(
        "MD: pressure diag = [{:.4e}, {:.4e}, {:.4e}] Pa",
        pressure[0][0], pressure[1][1], pressure[2][2]
    );
    println!(
        "MD: C11={c11:.6e} Pa C12={c12:.6e} Pa E={youngs:.6e} Pa nu={poisson:.6} K={bulk:.6e} Pa slope_std_err_c11={:.6e} Pa",
        estimate.slope_std_err_c11
    );
    if !youngs.is_finite() || youngs <= 0.0 || !bulk.is_finite() || bulk <= 0.0 {
        return Err(format!(
            "self-check failed: non-positive MD moduli E={youngs} K={bulk}"
        ));
    }
    if !poisson.is_finite() || poisson <= -1.0 || poisson >= 0.5 {
        return Err(format!(
            "self-check failed: Poisson ratio {poisson} outside (-1, 0.5)"
        ));
    }
    // Approximate propagation of the C11 slope standard error:
    // hold C12 fixed, so sigma_E = |dE/dC11| * slope_std_err_c11
    // with dE/dC11 from E=(C11-C12)(C11+2C12)/(C11+C12), and
    // sigma_K = slope_std_err_c11/3 from K=(C11+2C12)/3.
    let numerator = (c11 - c12) * (c11 + 2.0 * c12);
    let d_e_dc11 = ((2.0 * c11 + c12) * (c11 + c12) - numerator) / ((c11 + c12) * (c11 + c12));
    let youngs_uncertainty = d_e_dc11.abs() * estimate.slope_std_err_c11;
    let bulk_uncertainty = estimate.slope_std_err_c11 / 3.0;

    // ---- Step 2: material record ----
    let record = MaterialRecord {
        id: MATERIAL_ID.to_string(),
        name: "LJ FCC argon-like model solid".to_string(),
        class: MaterialClass::Metal,
        revision: 1,
        source: "Static (T=0) Lennard-Jones MD virial estimate (physis-sim estimate_uniaxial_moduli): clamped uniaxial strains -0.004, -0.002, 0.002, 0.004 on a 4x4x4 FCC lattice at reduced density 1.09 sigma^-3, epsilon/kB = 120 K, sigma = 3.4e-10 m, cutoff 2.5 sigma, zero velocities; C11, C12 from virial stress slopes, E, nu, K from the cubic-crystal relations.".to_string(),
        properties: vec![
            property("density", density, "kg/m^3", 0.0),
            property("youngs_modulus", youngs, "Pa", youngs_uncertainty),
            property("poisson_ratio", poisson, "-", 0.02),
            property("bulk_modulus", bulk, "Pa", bulk_uncertainty),
        ],
        min_temp_k: 10.0,
        max_temp_k: 80.0,
        min_pressure_pa: 0.0,
        max_pressure_pa: 1.0e8,
        constitutive: "isotropic linear elasticity from MD moduli".to_string(),
        notes: "Model potential solid: a Lennard-Jones FCC solid with argon-like parameters, used as a generic model solid for the materials-design loop. It is not a specific alloy and none of the values are measurements of a real material; the estimate is a static-lattice (zero-temperature, zero velocity) tangent-modulus estimate, so all temperature coefficients are zero.".to_string(),
    };
    record
        .validate()
        .map_err(|e| format!("material record invalid: {e}"))?;

    // ---- Step 3: registry JSON + beam mesh + assignment ----
    let mut materials = builtin_library();
    materials.push(record.clone());
    let library =
        MaterialLibrary::new(materials).map_err(|e| format!("MaterialLibrary::new: {e}"))?;
    std::fs::create_dir_all(output_dir).map_err(|e| format!("create output dir: {e}"))?;
    let registry_path = output_dir.join("materials_registry.json");
    let registry_json = library.to_json();
    std::fs::write(&registry_path, format!("{registry_json}\n"))
        .map_err(|e| format!("write registry: {e}"))?;
    let reparsed = MaterialLibrary::from_json(&registry_json)
        .map_err(|e| format!("registry round-trip parse: {e}"))?;
    reparsed
        .get(MATERIAL_ID)
        .map_err(|e| format!("registry round-trip lookup: {e}"))?;
    println!(
        "registry: {} materials written to {}",
        reparsed.len(),
        registry_path.display()
    );

    let mesh = beam_mesh(VERIFY_MESH_N, BEAM_LENGTH_M, BEAM_WIDTH_M, BEAM_HEIGHT_M);
    let assignment = MaterialAssignment {
        material_id: MATERIAL_ID.to_string(),
        revision: 1,
        element_ids: (0..mesh.elems.len()).collect(),
    };
    validate_assignment(&library, &assignment, mesh.elems.len())
        .map_err(|e| format!("assignment validation: {e}"))?;
    assignments_cover(
        &library,
        std::slice::from_ref(&assignment),
        mesh.elems.len(),
    )
    .map_err(|e| format!("assignment coverage: {e}"))?;
    println!(
        "beam mesh: {} nodes, {} elements, all assigned to {MATERIAL_ID} rev 1",
        mesh.nodes.len(),
        mesh.elems.len()
    );

    // ---- Step 4: FEM verification ----
    let lame = lame_params(youngs, poisson);
    let delta = 1.0e-3 * BEAM_LENGTH_M;
    let (u, p2_mesh) = axial_extension_solve(&mesh, &lame, BEAM_LENGTH_M, delta)
        .map_err(|e| format!("FEM verification solve: {e}"))?;
    let strain_energy = strain_energy_p2(&p2_mesh, &lame, &u);
    let beam_volume = BEAM_LENGTH_M * BEAM_WIDTH_M * BEAM_HEIGHT_M;
    let axial_strain = delta / BEAM_LENGTH_M;
    let fem_youngs = 2.0 * strain_energy / (beam_volume * axial_strain * axial_strain);
    let fem_rel_diff = (fem_youngs - youngs).abs() / youngs;
    println!(
        "FEM check: U={strain_energy:.6e} J E_check={fem_youngs:.6e} Pa E_MD={youngs:.6e} Pa rel_diff={:.4}%",
        100.0 * fem_rel_diff
    );
    if fem_rel_diff > 0.05 {
        return Err(format!(
            "self-check failed: FEM relative difference {fem_rel_diff:.4} exceeds 5 percent (E_check={fem_youngs} Pa, E_MD={youngs} Pa)"
        ));
    }

    // ---- Step 5: displacement .npy ----
    let node_count = u.len();
    let mut flat: Vec<f64> = Vec::with_capacity(node_count * 3);
    for displacement in &u {
        flat.extend_from_slice(displacement);
    }
    let npy_path = output_dir.join("displacement.npy");
    let mut npy_file =
        File::create(&npy_path).map_err(|e| format!("create displacement.npy: {e}"))?;
    write_npy_value(&mut npy_file, &[node_count, 3, 1], &flat)
        .map_err(|e| format!("write displacement.npy: {e}"))?;
    npy_file
        .flush()
        .map_err(|e| format!("flush displacement.npy: {e}"))?;
    println!(
        "displacement: {} nodes written to {}",
        node_count,
        npy_path.display()
    );

    // ---- Step 6: aspect-ratio optimisation ----
    let required_stiffness = youngs * 1.5 / BEAM_LENGTH_M;
    // Unscaled objective: mass + 1e6 * deficit^2 + bound penalty.
    // BFGS starts from an identity inverse Hessian, so the raw
    // objective (gradient ~1e22) cannot take a usable first step.
    // Dividing by the positive constant 1e7 * k_req^2 leaves the
    // minimiser unchanged and makes the gradient O(1); the same
    // constant scales the quadratic bound penalty outside [0.5, 3].
    // The 1e6 stiffness-penalty coefficient is kept as specified.
    let penalty_scale = 1.0e6 * required_stiffness * required_stiffness;
    let objective = |x: &[f64]| -> f64 {
        let a = x[0];
        let mass = density * BEAM_LENGTH_M * BEAM_WIDTH_M * a;
        let stiffness = probe_stiffness(a, &lame);
        let deficit = (required_stiffness - stiffness).max(0.0);
        let bound_violation = if a < 0.5 {
            0.5 - a
        } else if a > 3.0 {
            a - 3.0
        } else {
            0.0
        };
        (mass + 1.0e6 * deficit * deficit + penalty_scale * bound_violation * bound_violation)
            / (10.0 * penalty_scale)
    };
    let optimum = bfgs(&objective, &[1.0], 1.0e-10, 100);
    let optimum_aspect = optimum.x[0];
    let optimum_mass = density * BEAM_LENGTH_M * BEAM_WIDTH_M * optimum_aspect;
    let optimum_stiffness = probe_stiffness(optimum_aspect, &lame);
    println!(
        "optimum: aspect={optimum_aspect:.6} mass={optimum_mass:.6} kg stiffness={optimum_stiffness:.6e} N/m required={required_stiffness:.6e} N/m iterations={} converged={}",
        optimum.iterations, optimum.converged
    );
    if !(1.3..=1.7).contains(&optimum_aspect) {
        return Err(format!(
            "self-check failed: optimum aspect {optimum_aspect} outside [1.3, 1.7]"
        ));
    }

    // ---- Step 7: JSON summary (hand-rolled, no serde) ----
    let summary = format!(
        r#"{{
  "material_id": "{}",
  "density_kg_m3": {},
  "youngs_pa": {},
  "poisson": {},
  "bulk_pa": {},
  "c11_pa": {},
  "c12_pa": {},
  "fem_youngs_check_pa": {},
  "fem_rel_diff": {},
  "optimum_aspect": {},
  "optimum_mass_kg": {},
  "optimum_stiffness_n_m": {},
  "required_stiffness_n_m": {}
}}"#,
        MATERIAL_ID,
        density,
        youngs,
        poisson,
        bulk,
        c11,
        c12,
        fem_youngs,
        fem_rel_diff,
        optimum_aspect,
        optimum_mass,
        optimum_stiffness,
        required_stiffness,
    );
    println!("{summary}");
    let summary_path = output_dir.join("loop_summary.json");
    std::fs::write(&summary_path, format!("{summary}\n"))
        .map_err(|e| format!("write loop summary: {e}"))?;
    Ok(())
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() != 1 {
        eprintln!("usage: materials_design <output_dir>");
        std::process::exit(2);
    }
    if let Err(message) = run(Path::new(&args[0])) {
        eprintln!("materials_design: {message}");
        std::process::exit(1);
    }
}
