"""End-to-end CounterLoop pipeline runner, synthetic drift generator, and benchmark utilities."""

from dataclasses import dataclass
from typing import Any, Dict, Optional
import time
import numpy as np

from counterloop.diagnostics import estimate_density_ratio_platt, compute_support_and_ess
from counterloop.crossfit import cross_fit_nuisances, ModelBackend
from counterloop.estimators import (
    estimate_naive_contrast,
    estimate_t_dm,
    estimate_t_ips,
    estimate_t_snips,
    estimate_t_dr,
)
from counterloop.gate import evaluate_decision_gate
from counterloop.sensitivity import find_breakdown_gamma
from counterloop.certificate import build_diagnostic_certificate


@dataclass
class BanditDataset:
    """Two-sample logged source D0 and unlabeled deployment contexts D1."""

    X0: np.ndarray
    A0: np.ndarray
    R0: np.ndarray
    pi_0_source: np.ndarray
    pi_e_source: np.ndarray
    X1: np.ndarray
    pi_0_target: np.ndarray
    pi_e_target: np.ndarray
    true_deployment_lift: Optional[float] = None
    delta_mu_drift: float = 0.0


def generate_sign_flip_dataset(
    seed: int = 42,
    n_source: int = 10000,
    n_target: int = 5000,
    delta_mu: float = 0.8,
    min_propensity_floor: float = 0.05,
    noise_std: float = 0.35,
) -> BanditDataset:
    """Generate a reproducible contextual bandit shift scenario inducing a naive sign-flip.

    On source contexts X0 ~ N(0, I), policy pi_e looks positive (+6.6%).
    Under target shift X1 ~ N(delta_mu/sqrt(d), I), pi_e causes negative deployment lift (~ -7%).
    """
    rng = np.random.default_rng(seed)
    d = 5
    n_actions = 3

    X0 = rng.standard_normal((n_source, d))
    X1 = rng.standard_normal((n_target, d)) + delta_mu / np.sqrt(d)

    def _q_true(X: np.ndarray) -> np.ndarray:
        r0 = 0.46 - 0.72 * X[:, 0] - 0.50 * X[:, 1]
        r1 = 0.28 + 0.05 * X[:, 2]
        r2 = 0.22 + 0.05 * X[:, 3]
        return np.column_stack([r0, r1, r2])

    def _pi0_probs(X: np.ndarray) -> np.ndarray:
        logits = np.column_stack([
            0.5 + 0.2 * X[:, 0],
            -0.2 - 0.1 * X[:, 1],
            -1.5 + 0.1 * X[:, 2],
        ])
        logits -= np.max(logits, axis=1, keepdims=True)
        probs = np.exp(logits)
        probs /= np.sum(probs, axis=1, keepdims=True)
        # Ensure clean positivity support floor
        probs = (1.0 - min_propensity_floor * n_actions) * probs + min_propensity_floor
        probs /= np.sum(probs, axis=1, keepdims=True)
        return probs

    Q0 = _q_true(X0)
    Q1 = _q_true(X1)

    pi0_0 = _pi0_probs(X0)
    pi0_1 = _pi0_probs(X1)

    pie_0 = np.tile([0.85, 0.10, 0.05], (n_source, 1))
    pie_1 = np.tile([0.85, 0.10, 0.05], (n_target, 1))

    cum = np.cumsum(pi0_0, axis=1)
    u = rng.random((n_source, 1))
    A0 = (u > cum).sum(axis=1)
    R0 = Q0[np.arange(n_source), A0] + rng.standard_normal(n_source) * noise_std

    true_lift = float(np.mean(np.sum((pie_1 - pi0_1) * Q1, axis=1)))

    return BanditDataset(
        X0=X0,
        A0=A0,
        R0=R0,
        pi_0_source=pi0_0,
        pi_e_source=pie_0,
        X1=X1,
        pi_0_target=pi0_1,
        pi_e_target=pie_1,
        true_deployment_lift=true_lift,
        delta_mu_drift=delta_mu,
    )


def run_auditor_pipeline(
    dataset: BanditDataset,
    backend: ModelBackend = "ridge",
    tau_star: float = 0.033,
    kappa: float = 1.0,
    clip_quantile: float = 0.99,
    seed: int = 42,
    compute_sensitivity: bool = True,
) -> Dict[str, Any]:
    """Execute the full 4-stage CounterLoop pipeline on two-sample bandit logs."""
    t_start = time.perf_counter()
    n_source, n_actions = dataset.pi_0_source.shape
    n_target = len(dataset.X1)
    row_idx = np.arange(n_source)

    pi0_act = dataset.pi_0_source[row_idx, dataset.A0]
    pie_act = dataset.pi_e_source[row_idx, dataset.A0]

    # Stage 1 & 2: Cross-fitted Platt logistic density ratio + ESS & positivity audit
    w_drift = estimate_density_ratio_platt(dataset.X0, dataset.X1, random_state=seed)
    diag = compute_support_and_ess(w_drift, pie_act, pi0_act, clip_quantile=clip_quantile)

    # Stage 3: 5-Fold Cross-Fitting + All Baseline & Core Estimators
    cf = cross_fit_nuisances(
        dataset.X0,
        dataset.A0,
        dataset.R0,
        dataset.X1,
        dataset.pi_0_target,
        dataset.pi_e_target,
        n_actions=n_actions,
        backend=backend,
        random_state=seed,
    )

    naive_out = estimate_naive_contrast(
        dataset.R0,
        diag.w_action_clipped,
        q_hat_all_source=cf.q_hat_all_source,
        pi_0_source=dataset.pi_0_source,
        pi_e_source=dataset.pi_e_source,
    )
    tdm_out = estimate_t_dm(cf.delta_q_hat_target, kappa=kappa)
    tips_out = estimate_t_ips(dataset.R0, diag.w_drift, diag.w_action_clipped, kappa=kappa)
    tsnips_out = estimate_t_snips(dataset.R0, diag.w_drift, diag.w_action_clipped, kappa=kappa)
    tdr_out = estimate_t_dr(
        dataset.R0,
        cf.q_hat_obs,
        diag.w_drift,
        diag.w_action_clipped,
        cf.delta_q_hat_target,
        stationary=False,
        kappa=kappa,
    )

    # Stage 4: Risk-Controlled Decision Gate + Sensitivity Breakdown
    decision = evaluate_decision_gate(
        tdr_out.estimated_lift,
        tdr_out.standard_error,
        diag.min_propensity,
        diag.effective_sample_size,
        n_source=n_source,
        tau_star=tau_star,
        kappa=kappa,
    )

    gamma_star = None
    if compute_sensitivity and decision.audit_passed and decision.action in ("DEPLOY", "REJECT"):
        gamma_star = find_breakdown_gamma(
            dataset.R0,
            cf.q_hat_obs,
            diag.w_drift,
            diag.w_action_clipped,
            cf.delta_q_hat_target,
            standard_error=tdr_out.standard_error,
        )

    elapsed_ms = (time.perf_counter() - t_start) * 1000.0

    cert = build_diagnostic_certificate(
        run_id=f"COUNTERLOOP-SEED{seed}",
        seed=seed,
        n_source=n_source,
        n_target=n_target,
        diagnostics=diag,
        naive_lift=naive_out.estimated_lift,
        delta_mu_drift=dataset.delta_mu_drift,
        tdr_out=tdr_out,
        gate_decision=decision,
        true_deployment_lift=dataset.true_deployment_lift,
        breakdown_gamma=gamma_star,
        query_latency_ms=elapsed_ms,
    )

    return {
        "certificate": cert,
        "estimators": {
            "Naive": naive_out,
            "T-DM": tdm_out,
            "T-IPS": tips_out,
            "T-SNIPS": tsnips_out,
            "TwoSample-T-DR": tdr_out,
        },
        "diagnostics": diag,
        "crossfit": cf,
        "decision": decision,
        "elapsed_ms": elapsed_ms,
    }
