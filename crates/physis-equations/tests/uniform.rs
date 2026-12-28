use physis_equations::{Program, compile, run};
use physis_syntax::parse;
const EXAMPLE: &str = include_str!("../../../examples/equations/gpu_mixture.phys");
fn plan(s: &str) -> Program {
    compile(&parse(s).unwrap(), Some(13)).unwrap()
}
#[test]
fn explicit_mixture_matches_cpu_stability_and_uses_component_indices() {
    let src = EXAMPLE.replace(
        "field cold",
        "field fixed : Scalar<K> @Cell over Sheet = 350<K>\nfield cold",
    );
    let p = plan(&src);
    let system = p.uniform_system().unwrap();
    assert!(p.uniform_diffusion().is_err());
    assert_eq!(system.components.len(), 4);
    assert_eq!(system.components[1].field, 2);
    assert_eq!(system.components[0].reactions, vec![(0, -1.), (1, 1.)]);
    assert_eq!(system.components[1].reactions, vec![(0, 1.), (1, -1.)]);
    let cpu = run(&p, Some(1), |_, _, _| Ok(())).unwrap();
    assert!((cpu.time - system.step).abs() < 1e-13);
    assert!((cpu.max_courant - system.outflow * system.step).abs() < 1e-12);
}

#[test]
fn source_time_resolution_and_rejections_apply_to_entire_bank() {
    let p = plan(&EXAMPLE.replace("max_dt : 10<ms>", ""));
    assert!((p.uniform_system().unwrap().step - 0.0025).abs() < 1e-15);
    for s in [
        EXAMPLE.replace("max_dt : 10<ms>", "integrator: imex"),
        EXAMPLE.replace("(hot - cold) /", "(hot - cold) * (cold / 1<K>) /"),
        EXAMPLE
            .replace("grad(hot)", "grad(cold)")
            .replace("∇hot", "∇cold"),
        EXAMPLE.replace("0.02<m²/s>", "(0.02<m²/s> * (hot / 1<K>))"),
    ] {
        assert!(plan(&s).uniform_system().is_err(), "{s}");
    }
}
