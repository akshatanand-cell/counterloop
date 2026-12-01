"""Unit tests for Platt density ratio diagnostics, ESS, Clopper-Pearson, and gate decisions."""

import numpy as np
from counterloop.diagnostics import estimate_density_ratio_platt, compute_support_and_ess
from counterloop.gate import (
    clopper_pearson_upper,
    calibrate_tau_threshold,
    evaluate_decision_gate,
)
from counterloop.sensitivity import compute_msm_bounds


def test_platt_density_ratio_tracks_shift_direction():
    rng = np.random.default_rng(42)
    X0 = rng.standard_normal((1500, 3))
    X1 = rng.standard_normal((1000, 3)) + np.array([1.0, 0.0, 0.0])

    wd = estimate_density_ratio_platt(X0, X1, random_state=42)
    assert np.isclose(np.mean(wd), 1.0, atol=1e-6)
    # Positive X0[:, 0] points are closer to target X1 and must get larger weights
    assert np.mean(wd[X0[:, 0] > 1.0]) > np.mean(wd[X0[:, 0] < -1.0])


def test_support_and_ess_clipping_bounds():
    w_drift = np.ones(100)
    pi_e = np.ones(100) * 0.9
    pi_0 = np.concatenate([np.array([0.005]), np.full(99, 0.5)])

    diag = compute_support_and_ess(w_drift, pi_e, pi_0, clip_quantile=0.95)
    assert diag.min_propensity == 0.005
    assert 1.0 <= diag.effective_sample_size <= 100.0
    assert np.max(diag.w_combined_clipped) <= diag.clip_threshold_m + 1e-12


def test_clopper_pearson_monotonicity():
    u0 = clopper_pearson_upper(0, 387)
    u1 = clopper_pearson_upper(1, 387)
    assert 0.0 < u0 < 0.01
    assert u1 > u0


def test_gate_abstains_on_low_support_or_low_ess():
    abstain_support = evaluate_decision_gate(0.08, 0.01, min_propensity=0.005, effective_sample_size=2000, n_source=10000)
    assert abstain_support.action == "ABSTAIN"
    assert not abstain_support.audit_passed

    abstain_ess = evaluate_decision_gate(0.08, 0.01, min_propensity=0.05, effective_sample_size=200, n_source=10000, tau_star=0.033)
    assert abstain_ess.action == "ABSTAIN"

    deploy = evaluate_decision_gate(0.08, 0.01, min_propensity=0.05, effective_sample_size=1000, n_source=10000, tau_star=0.033)
    assert deploy.action == "DEPLOY" and deploy.verdict == "BETTER (+)"

    reject = evaluate_decision_gate(-0.08, 0.01, min_propensity=0.05, effective_sample_size=1000, n_source=10000, tau_star=0.033)
    assert reject.action == "REJECT" and reject.verdict == "WORSE (-)"


def test_msm_bounds_widen_with_gamma():
    rng = np.random.default_rng(9)
    n = 400
    r0 = rng.standard_normal(n)
    q0 = rng.standard_normal(n) * 0.2
    wd = np.ones(n)
    wa = np.full(n, 1.5)
    dq = np.full(n, -0.08)

    b1 = compute_msm_bounds(r0, q0, wd, wa, dq, gamma=1.0, standard_error=0.005)
    b2 = compute_msm_bounds(r0, q0, wd, wa, dq, gamma=1.5, standard_error=0.005)
    assert b2.lower_bound <= b1.lower_bound
    assert b2.upper_bound >= b1.upper_bound


def test_calibrate_tau_threshold_finds_valid_cutoff():
    rng = np.random.default_rng(31)
    m = 500
    trues = rng.choice([-0.08, 0.08], size=m)
    ses = np.full(m, 0.01)
    fracs = rng.uniform(0.01, 0.20, size=m)
    ests = trues + rng.standard_normal(m) * ses
    # Poison very low ESS
    ests[fracs < 0.03] = -trues[fracs < 0.03]

    cal = calibrate_tau_threshold(ests, ses, fracs, trues, alpha_wsr=0.01, min_decided=300)
    assert cal is not None
    assert cal.calibration_cp_upper <= 0.01
    assert cal.tau_star >= 0.025
