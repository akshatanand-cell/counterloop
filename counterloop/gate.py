"""Risk-controlled abstention gate and Clopper-Pearson calibration."""

from dataclasses import dataclass
from typing import Iterable, Optional, Tuple
import numpy as np
from scipy.stats import beta


@dataclass
class GateDecision:
    """Final CounterLoop auditor decision and interval bounds."""

    verdict: str
    action: str
    audit_passed: bool
    ci_low: float
    ci_high: float
    tau_threshold: float
    kappa: float
    reason: str


@dataclass
class CalibrationResult:
    """Threshold calibration outcome on calibration split."""

    tau_star: float
    kappa_star: float
    calibration_coverage: float
    calibration_errors: int
    calibration_decided: int
    calibration_cp_upper: float


def clopper_pearson_upper(k_errors: int, n_decided: int, alpha_ci: float = 0.05) -> float:
    """Exact Clopper-Pearson (1 - alpha_ci) upper confidence bound on binomial error rate."""
    if n_decided <= 0 or k_errors >= n_decided:
        return 1.0
    return float(beta.ppf(1.0 - alpha_ci, k_errors + 1, n_decided - k_errors))


def calibrate_tau_threshold(
    ests: np.ndarray,
    ses: np.ndarray,
    ess_fractions: np.ndarray,
    trues: np.ndarray,
    tau_grid: Optional[Iterable[float]] = None,
    kappa_grid: Iterable[float] = (1.0, 1.25, 1.5),
    alpha_wsr: float = 0.01,
    min_effect: float = 0.02,
    min_decided: int = 300,
) -> Optional[CalibrationResult]:
    """Fixed-sequence scan from conservative to liberal tau* = n_eff*/N_0.

    Filters eligible scenarios with |Delta V*| > min_effect and returns the most
    permissive threshold passing Clopper-Pearson 95% upper bound <= alpha_wsr.
    """
    eligible = np.abs(trues) > min_effect
    ests_e = ests[eligible]
    ses_e = ses[eligible]
    fracs_e = ess_fractions[eligible]
    trues_e = trues[eligible]

    if len(ests_e) == 0:
        return None

    if tau_grid is None:
        tau_grid = np.linspace(0.015, 0.15, 60)

    best: Optional[CalibrationResult] = None
    for kappa in sorted(kappa_grid):
        chosen_for_kappa: Optional[CalibrationResult] = None
        for tau in sorted(tau_grid, reverse=True):
            lo = ests_e - 1.96 * kappa * ses_e
            hi = ests_e + 1.96 * kappa * ses_e
            decided = (fracs_e >= tau) & ((lo > 0) | (hi < 0))
            n_dec = int(np.sum(decided))
            if n_dec < min_decided:
                continue
            k_err = int(np.sum(decided & (np.sign(ests_e) != np.sign(trues_e))))
            cp_hi = clopper_pearson_upper(k_err, n_dec, alpha_ci=0.05)
            if cp_hi > alpha_wsr:
                break
            chosen_for_kappa = CalibrationResult(
                tau_star=float(tau),
                kappa_star=float(kappa),
                calibration_coverage=float(n_dec / len(ests_e)),
                calibration_errors=k_err,
                calibration_decided=n_dec,
                calibration_cp_upper=cp_hi,
            )
        if chosen_for_kappa is not None:
            if best is None or chosen_for_kappa.calibration_coverage > best.calibration_coverage:
                best = chosen_for_kappa
    return best


def evaluate_decision_gate(
    estimated_lift: float,
    standard_error: float,
    min_propensity: float,
    effective_sample_size: float,
    n_source: int,
    tau_star: float = 0.033,
    kappa: float = 1.0,
    min_support: float = 0.01,
) -> GateDecision:
    """Apply support audit, ESS abstention gate, and Wald CI decision rules."""
    half_width = 1.96 * kappa * standard_error
    ci_low = estimated_lift - half_width
    ci_high = estimated_lift + half_width
    required_ess = tau_star * float(n_source)

    if min_propensity <= min_support:
        return GateDecision(
            verdict="INCONCLUSIVE",
            action="ABSTAIN",
            audit_passed=False,
            ci_low=float(ci_low),
            ci_high=float(ci_high),
            tau_threshold=float(tau_star),
            kappa=float(kappa),
            reason=f"Positivity violation: min(pi_0)={min_propensity:.4f} <= {min_support}",
        )

    if effective_sample_size < required_ess:
        return GateDecision(
            verdict="INCONCLUSIVE",
            action="ABSTAIN",
            audit_passed=False,
            ci_low=float(ci_low),
            ci_high=float(ci_high),
            tau_threshold=float(tau_star),
            kappa=float(kappa),
            reason=f"Support collapse: n_eff={effective_sample_size:.1f} < {required_ess:.1f}",
        )

    if ci_low > 0.0:
        return GateDecision(
            verdict="BETTER (+)",
            action="DEPLOY",
            audit_passed=True,
            ci_low=float(ci_low),
            ci_high=float(ci_high),
            tau_threshold=float(tau_star),
            kappa=float(kappa),
            reason="Positive EIF confidence interval clears zero under valid support.",
        )

    if ci_high < 0.0:
        return GateDecision(
            verdict="WORSE (-)",
            action="REJECT",
            audit_passed=True,
            ci_low=float(ci_low),
            ci_high=float(ci_high),
            tau_threshold=float(tau_star),
            kappa=float(kappa),
            reason="Negative EIF confidence interval below zero; regression certified.",
        )

    return GateDecision(
        verdict="INCONCLUSIVE",
        action="HOLD",
        audit_passed=True,
        ci_low=float(ci_low),
        ci_high=float(ci_high),
        tau_threshold=float(tau_star),
        kappa=float(kappa),
        reason="Confidence interval spans zero; insufficient evidence to act.",
    )
