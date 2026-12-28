//! Mode bookkeeping and construction edges of the 2D/3D Fourier bases.
//!
//! The transforms themselves are exercised by the advection acceptance tests;
//! these pin the index algebra (mode <-> signed wavenumber <-> conjugate pair
//! <-> DFT slot), the rejection of malformed lattices, and the `tail_fraction`
//! denominator at zero energy.

use physis_surrogate::fft::Complex;
use physis_surrogate::fourier::FourierBasis;
use physis_surrogate::fourier3d::FourierBasis3D;
use physis_surrogate::spectral::{BasisError, SpectralBasis};
use physis_surrogate::{Field, Field3D, Truncation, Truncation3D};

#[test]
fn fourier_bases_reject_empty_non_power_of_two_and_wide_bands() {
    assert_eq!(FourierBasis::new(0, 8, 1).err(), Some(BasisError::Empty));
    assert_eq!(FourierBasis::new(8, 0, 1).err(), Some(BasisError::Empty));
    assert_eq!(
        FourierBasis::new(8, 12, 1).err(),
        Some(BasisError::NotPowerOfTwo)
    );
    assert_eq!(
        FourierBasis::new(8, 8, 4).err(),
        Some(BasisError::BandTooWide),
        "k_band must stay below half the smallest axis"
    );
    let widest = FourierBasis::new(8, 8, 3).expect("k_band = n/2 - 1 is admissible");
    assert_eq!(widest.mode_count(), 49);

    assert_eq!(
        FourierBasis3D::new(0, 8, 8, 1).err(),
        Some(BasisError::Empty)
    );
    assert_eq!(
        FourierBasis3D::new(8, 6, 8, 1).err(),
        Some(BasisError::NotPowerOfTwo)
    );
    assert_eq!(
        FourierBasis3D::new(8, 8, 8, 4).err(),
        Some(BasisError::BandTooWide)
    );
    let widest3 = FourierBasis3D::new(8, 8, 8, 3).expect("k_band = n/2 - 1 is admissible");
    assert_eq!(widest3.mode_count(), 7 * 7 * 7);

    // The cosine basis shares the error type but also rejects odd lattices.
    assert_eq!(SpectralBasis::new(0, 8, 1).err(), Some(BasisError::Empty));
    assert_eq!(
        SpectralBasis::new(7, 8, 1).err(),
        Some(BasisError::OddLength)
    );
    assert_eq!(
        SpectralBasis::new(6, 8, 1).err(),
        Some(BasisError::NotPowerOfTwo)
    );
    assert_eq!(
        SpectralBasis::new(16, 16, 8).err(),
        Some(BasisError::BandTooWide)
    );
    assert!(SpectralBasis::new(16, 16, 7).is_ok());
}

#[test]
fn non_finite_multipliers_are_zeroed() {
    use physis_surrogate::advection::AdvectionOperator;
    use physis_surrogate::advection3d::AdvectionOperator3D;
    use physis_surrogate::regime::Regime;
    use physis_surrogate::regime3d::Regime3D;
    use physis_surrogate::spectral::SpectralOperator;

    let sb = SpectralBasis::new(8, 8, 1).unwrap();
    let sr = Regime::standard(8, 8, 1);
    let op = SpectralOperator::from_multipliers(sb, sr, &[f64::NAN, f64::INFINITY, -f64::INFINITY]);
    assert_eq!(op.multiplier(0, 0), Some(0.0));
    assert_eq!(op.multiplier(0, 1), Some(0.0));
    assert_eq!(op.multiplier(1, 0), Some(0.0));

    let fb = FourierBasis::new(8, 8, 1).unwrap();
    let fr = Regime::advection(8, 8, 1, 1.0);
    let aop = AdvectionOperator::from_multipliers(
        fb,
        fr,
        [0.0, 0.0],
        &[Complex::new(f64::NAN, 0.5), Complex::new(1.0e200, 1.0e200)],
    )
    .unwrap();
    assert_eq!(aop.params()[0], Complex::ZERO);
    assert!(aop.params()[1].re.is_finite() && aop.params()[1].im.is_finite());

    let fb3 = FourierBasis3D::new(8, 8, 8, 1).unwrap();
    let fr3 = Regime3D::periodic(8, 8, 8, 1, 1.0);
    let aop3 = AdvectionOperator3D::from_multipliers(
        fb3,
        fr3,
        [0.0, 0.0, 0.0],
        &[
            Complex::new(f64::INFINITY, 0.0),
            Complex::new(1.0e200, 1.0e200),
        ],
    )
    .unwrap();
    assert_eq!(aop3.params()[0], Complex::ZERO);
    assert!(aop3.params()[1].re.is_finite() && aop3.params()[1].im.is_finite());
}

#[test]
fn fourier_mode_tables_cover_every_retained_mode_once() {
    let basis = FourierBasis::new(16, 16, 4).unwrap();
    assert_eq!(basis.mode_count(), 81);
    assert_eq!(basis.independent_count(), 41);
    for index in 0..basis.mode_count() {
        let (p, q) = basis.mode_of(index);
        assert_eq!(basis.mode_index(p, q), Some(index));
    }
    assert_eq!(basis.mode_index(5, 0), None);
    assert_eq!(basis.mode_index(0, -5), None);
    assert!(basis.mode_index(4, -4).is_some());

    // Every retained mode maps to a canonical representative of its conjugate
    // pair, and the 81 modes collapse onto exactly the 41 independent slots.
    let mut seen = std::collections::BTreeSet::new();
    for index in 0..basis.mode_count() {
        let (p, q) = basis.mode_of(index);
        let independent = basis.independent_index(p, q).expect("retained mode");
        assert!(independent < basis.independent_count());
        seen.insert(independent);
        let (cp, cq) = basis.independent_mode(independent);
        assert!(FourierBasis::is_canonical(cp, cq));
        assert!(
            (cp, cq) == (p, q) || (cp, cq) == (-p, -q),
            "mode ({p},{q}) mapped to ({cp},{cq})"
        );
    }
    assert_eq!(seen.len(), basis.independent_count());
    // A mode outside the band has no independent index at all.
    assert_eq!(basis.independent_index(5, 0), None);
    for ((p, q), canonical) in [
        ((0, 0), true),
        ((0, 1), true),
        ((1, -3), true),
        ((0, -1), false),
        ((-1, 0), false),
    ] {
        assert_eq!(FourierBasis::is_canonical(p, q), canonical, "({p},{q})");
    }

    let basis3 = FourierBasis3D::new(8, 8, 8, 2).unwrap();
    assert_eq!(basis3.mode_count(), 125);
    assert_eq!(basis3.independent_count(), 63);
    for index in 0..basis3.mode_count() {
        let (p, q, r) = basis3.mode_of(index);
        assert_eq!(basis3.mode_index(p, q, r), Some(index));
    }
    assert_eq!(basis3.mode_index(3, 0, 0), None);
    assert_eq!(basis3.independent_index(3, 0, 0), None);
    let mut seen3 = std::collections::BTreeSet::new();
    for index in 0..basis3.mode_count() {
        let (p, q, r) = basis3.mode_of(index);
        let independent = basis3.independent_index(p, q, r).expect("retained mode");
        assert!(independent < basis3.independent_count());
        seen3.insert(independent);
        let (cp, cq, cr) = basis3.independent_mode(independent);
        assert!(FourierBasis3D::is_canonical(cp, cq, cr));
        assert!(
            (cp, cq, cr) == (p, q, r) || (cp, cq, cr) == (-p, -q, -r),
            "mode ({p},{q},{r}) mapped to ({cp},{cq},{cr})"
        );
    }
    assert_eq!(seen3.len(), basis3.independent_count());
    for ((p, q, r), canonical) in [
        ((0, 0, 0), true),
        ((0, 0, 1), true),
        ((1, -1, -1), true),
        ((0, 0, -1), false),
        ((0, -1, 0), false),
        ((-1, 0, 0), false),
    ] {
        assert_eq!(
            FourierBasis3D::is_canonical(p, q, r),
            canonical,
            "({p},{q},{r})"
        );
    }
}

#[test]
fn fourier_signed_wavenumbers_and_slots_fold_negative_modes() {
    assert_eq!(FourierBasis::signed(0, 16), 0);
    assert_eq!(FourierBasis::signed(8, 16), 8, "Nyquist stays positive");
    assert_eq!(FourierBasis::signed(9, 16), -7);
    assert_eq!(FourierBasis::signed(15, 16), -1);

    let basis = FourierBasis::new(16, 16, 4).unwrap();
    assert_eq!(basis.slot(0, 0), 0);
    assert_eq!(basis.slot(-1, 0), 15, "signed -1 folds to the last x cell");
    assert_eq!(basis.slot(0, -1), 15 * 16);
    assert_eq!(basis.slot(-4, -4), 12 + 16 * 12);
    for p in -4..=4 {
        for q in -4..=4 {
            assert!(basis.slot(p, q) < 16 * 16);
        }
    }

    assert_eq!(FourierBasis3D::signed(4, 8), 4, "Nyquist stays positive");
    assert_eq!(FourierBasis3D::signed(5, 8), -3);
    let basis3 = FourierBasis3D::new(8, 8, 8, 2).unwrap();
    assert_eq!(basis3.slot(-1, 0, 0), 7);
    assert_eq!(basis3.slot(0, -1, 0), 8 * 7);
    assert_eq!(basis3.slot(0, 0, -1), 64 * 7);
    assert_eq!(basis3.slot(2, -2, 2), 2 + 8 * (6 + 8 * 2));
}

#[test]
fn tail_fraction_handles_zero_energy_and_fully_out_of_band_fields() {
    let basis = FourierBasis::new(16, 16, 2).unwrap();
    let zero = Field::zeros(16, 16);
    assert_eq!(
        basis.tail_fraction(&basis.analysis(&zero)),
        0.0,
        "a zero field has no tail energy instead of 0/0"
    );

    // Pure mode (1, 0) sits inside the band.
    let mut in_band = Field::zeros(16, 16);
    for j in 0..16 {
        for i in 0..16 {
            let angle = 2.0 * std::f64::consts::PI * i as f64 / 16.0;
            in_band.set(i, j, 1.0 + 0.2 * angle.cos());
        }
    }
    assert!(basis.tail_fraction_of(&in_band) < 1e-20);

    // A zero-mean checkerboard is the Nyquist corner, entirely above
    // k_band = 2, so all of its energy is in the tail.
    let mut checker = Field::zeros(16, 16);
    for j in 0..16 {
        for i in 0..16 {
            let sign = if (i + j) % 2 == 0 { 1.0 } else { -1.0 };
            checker.set(i, j, 0.4 * sign);
        }
    }
    assert!((basis.tail_fraction_of(&checker) - 1.0).abs() < 1e-12);

    let basis3 = FourierBasis3D::new(8, 8, 8, 2).unwrap();
    let zero3 = Field3D::zeros(8, 8, 8);
    assert_eq!(
        basis3.tail_fraction(&basis3.analysis(&zero3)),
        0.0,
        "a zero 3D field has no tail energy"
    );
    let mut checker3 = Field3D::zeros(8, 8, 8);
    for k in 0..8 {
        for j in 0..8 {
            for i in 0..8 {
                let sign = if (i + j + k) % 2 == 0 { 1.0 } else { -1.0 };
                checker3.set(i, j, k, 0.4 * sign);
            }
        }
    }
    assert!((basis3.tail_fraction_of(&checker3) - 1.0).abs() < 1e-12);
    let coefs = vec![Complex::ZERO; 8 * 8 * 8];
    assert_eq!(basis3.tail_fraction(&coefs), 0.0);
}
