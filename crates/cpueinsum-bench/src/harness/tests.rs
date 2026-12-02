use super::*;

/// A corrupted result must not pass the cross-row comparison.
#[test]
fn rel_error_detects_a_flipped_element() {
    let want = [1.0f64, 2.0, 3.0];
    let clean = [1.0f64, 2.0, 3.0];
    let corrupted = [1.0f64, 2.0, 4.0];
    assert!(rel_error(&clean, &want) <= f64::TOLERANCE);
    assert!(rel_error(&corrupted, &want) > f64::TOLERANCE);
}

/// The two rows of `str_mps_varying_inner_product_200` (#30) agree to about
/// 1.6e-15, but each output is ~4.4e246, so squaring it exceeds `f64::MAX`:
/// the relative error must stay a finite ratio and not become `inf / inf`.
#[test]
fn rel_error_survives_values_whose_squares_overflow() {
    let want = [4.366_875_038_704_963e246f64];
    let got = [4.366_875_038_704_956e246f64];
    let error = rel_error(&got, &want);
    assert!(error.is_finite(), "rel_err = {error}");
    assert!(error <= f64::TOLERANCE, "rel_err = {error}");
    // The ratio itself, computed without squaring: the scaled norm must
    // reproduce it rather than reporting 0 or NaN.
    let direct = (got[0] - want[0]).abs() / want[0].abs();
    assert!((error / direct - 1.0).abs() < 1e-15, "{error} vs {direct}");
}

/// An overflowing magnitude must not make a real disagreement pass either.
#[test]
fn rel_error_rejects_a_large_output_that_differs() {
    let want = [4.366_875_038_704_963e246f64];
    let got = [want[0] * (1.0 + 1e-6)];
    let error = rel_error(&got, &want);
    assert!(error.is_finite(), "rel_err = {error}");
    assert!(error > f64::TOLERANCE, "rel_err = {error}");
}

/// An all-zero reference has no relative scale, so the comparison falls back to
/// the absolute error; that branch must survive the scaled accumulation too.
#[test]
fn rel_error_against_a_zero_reference_is_the_absolute_error() {
    assert_eq!(rel_error(&[3.0f64], &[0.0f64]), 3.0);
    assert_eq!(rel_error(&[0.0f64], &[0.0f64]), 0.0);
}

/// A non-finite element must never be reported as agreement.
#[test]
fn rel_error_never_passes_a_non_finite_element() {
    let nan = rel_error(&[f64::NAN], &[1.0f64]);
    assert!(nan.is_nan(), "rel_err = {nan}");
    let inf = rel_error(&[f64::INFINITY], &[1.0f64]);
    assert!(!inf.is_finite(), "rel_err = {inf}");
}

/// The readback accepts only the request the runtime actually granted.
#[test]
fn thread_readback_accepts_a_granted_request_and_refuses_a_clamp() {
    assert!(thread_readback(2, 2, 2).is_ok());
    let err = thread_readback(4, 2, 2).unwrap_err();
    assert!(err.contains("requested 4"), "{err}");
    assert!(err.contains("2 rayon worker"), "{err}");
    assert!(thread_readback(4, 4, 2).is_err());
}
