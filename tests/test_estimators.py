"""Unit tests for Two-Sample T-DR, T-SNIPS, T-DM, T-IPS, and stationary one-sample reduction."""

import numpy as np
from counterloop.estimators import (
    estimate_t_dm,
    estimate_t_ips,
    estimate_t_snips,
    estimate_t_dr,
    estimate_dr_unweighted,
    estimate_dros,
)


def test_t_dr_double_robustness_exact_oracle_nuisance():
    """With oracle nuisances and uniform weights, T-DR recovers true lift within 3 SE."""
    rng = np.random.default_rng(7)
    n0, n1 = 3000, 1500
    x0 = rng.standard_normal(n0)
    x1 = rng.standard_normal(n1) + 0.4

    q_obs = 0.2 + 0.3 * x0
    r0 = q_obs + rng.standard_normal(n0) * 0.2
    delta_q_1 = -0.15 + 0.05 * x1
    true_mean_1 = float(np.mean(delta_q_1))

    w_drift = np.ones(n0)
    w_action = rng.uniform(0.5, 2.0, size=n0)

    out = estimate_t_dr(r0, q_obs, w_drift, w_action, delta_q_1, stationary=False)
    assert abs(out.estimated_lift - true_mean_1) < 3.0 * out.standard_error
    assert out.ci_low < true_mean_1 < out.ci_high


def test_t_dr_stationary_one_sample_equivalence():
    """Stationary flag computes one-sample EIF point estimate identically to sum of components."""
    rng = np.random.default_rng(11)
    n = 1000
    r0 = rng.standard_normal(n)
    q_obs = np.zeros(n)
    w_drift = np.ones(n)
    w_action = np.full(n, 1.5)
    dq = np.full(n, 0.1)

    out_stat = estimate_t_dr(r0, q_obs, w_drift, w_action, dq, stationary=True)
    out_two = estimate_t_dr(r0, q_obs, w_drift, w_action, dq, stationary=False)

    assert np.isclose(out_stat.estimated_lift, out_two.estimated_lift)
    assert out_stat.standard_error > 0.0


def test_t_snips_uses_drift_weighted_baseline():
    """T-SNIPS subtracts sum(w_drift * r)/sum(w_drift), avoiding naive mean bias."""
    r0 = np.array([1.0, 1.0, 0.0, 0.0])
    w_drift = np.array([3.0, 3.0, 1.0, 1.0])  # drift upweights high rewards
    w_action = np.array([1.0, 1.0, 1.0, 1.0])  # identical candidate and logging policy -> zero lift!

    snips = estimate_t_snips(r0, w_drift, w_action)
    assert np.isclose(snips.estimated_lift, 0.0, atol=1e-12)


def test_t_dm_and_t_ips_outputs():
    dq = np.array([0.1, 0.2, 0.3, 0.4])
    dm = estimate_t_dm(dq)
    assert np.isclose(dm.estimated_lift, 0.25)

    r0 = np.array([1.0, 0.5, 0.2, 0.3])
    ips = estimate_t_ips(r0, np.ones(4), np.full(4, 2.0))
    assert np.isclose(ips.estimated_lift, float(np.mean(r0)))


def test_unweighted_dr_and_dros_finite_outputs():
    rng = np.random.default_rng(19)
    n0, n1 = 500, 300
    r0 = rng.standard_normal(n0)
    q0 = rng.standard_normal(n0) * 0.1
    wd = np.ones(n0)
    wa = rng.uniform(0.5, 2.0, size=n0)
    q_all = np.zeros((n0, 3))
    pi0 = np.full((n0, 3), 1.0 / 3.0)
    pie = np.tile([0.7, 0.2, 0.1], (n0, 1))
    dq1 = np.full(n1, -0.05)

    unw = estimate_dr_unweighted(r0, q0, wa, q_all, pi0, pie)
    dros = estimate_dros(r0, q0, wd, wa, dq1, shrinkage_lambda=10.0)
    assert np.isfinite(unw.estimated_lift) and unw.standard_error > 0
    assert np.isfinite(dros.estimated_lift) and dros.standard_error > 0


def test_zozo_adapter_loads_bundled_sample():
    from counterloop.zozo_adapter import load_zozo_campaign

    logs = load_zozo_campaign("random", "all")
    assert len(logs.X) == 10000
    assert logs.n_actions == 80
    assert 0.0 < logs.empirical_ctr < 0.05
