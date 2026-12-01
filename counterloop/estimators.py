"""Off-Policy Evaluation lift estimators (Naive, T-DM, T-IPS, T-SNIPS, Two-Sample T-DR)."""

from dataclasses import dataclass
import numpy as np


@dataclass
class EstimatorOutput:
    """Point lift estimate, standard error, and 95% Wald confidence interval."""

    name: str
    estimated_lift: float
    standard_error: float
    ci_low: float
    ci_high: float

    @classmethod
    def from_point_and_se(cls, name: str, est: float, se: float, kappa: float = 1.0):
        half_width = 1.96 * kappa * se
        return cls(
            name=name,
            estimated_lift=float(est),
            standard_error=float(se),
            ci_low=float(est - half_width),
            ci_high=float(est + half_width),
        )


def estimate_naive_contrast(
    R0: np.ndarray,
    w_action: np.ndarray,
    q_hat_all_source: np.ndarray = None,
    pi_0_source: np.ndarray = None,
    pi_e_source: np.ndarray = None,
) -> EstimatorOutput:
    """Naive historical source lift ignoring covariate drift P_1 != P_0."""
    if q_hat_all_source is not None and pi_0_source is not None and pi_e_source is not None:
        source_contrast = np.sum((pi_e_source - pi_0_source) * q_hat_all_source, axis=1)
        est = float(np.mean(source_contrast))
        se = float(np.std(source_contrast, ddof=1) / np.sqrt(len(source_contrast)))
    else:
        psi = (w_action - 1.0) * R0
        est = float(np.mean(psi))
        se = float(np.std(psi, ddof=1) / np.sqrt(len(psi)))
    return EstimatorOutput.from_point_and_se("Naive_Source", est, se)


def estimate_t_dm(delta_q_hat_target: np.ndarray, kappa: float = 1.0) -> EstimatorOutput:
    """Transportable Direct Method: (1/N1) sum_{j in D1} Delta q_hat(x_j)."""
    est = float(np.mean(delta_q_hat_target))
    se = float(np.std(delta_q_hat_target, ddof=1) / np.sqrt(len(delta_q_hat_target)))
    return EstimatorOutput.from_point_and_se("T-DM", est, se, kappa=kappa)


def estimate_t_ips(
    R0: np.ndarray,
    w_drift: np.ndarray,
    w_action: np.ndarray,
    kappa: float = 1.0,
) -> EstimatorOutput:
    """Transportable IPS lift estimator: (1/N0) sum_{i in D0} w_drift * (w_i - 1) * r_i."""
    psi = w_drift * (w_action - 1.0) * R0
    est = float(np.mean(psi))
    se = float(np.std(psi, ddof=1) / np.sqrt(len(psi)))
    return EstimatorOutput.from_point_and_se("T-IPS", est, se, kappa=kappa)


def estimate_t_snips(
    R0: np.ndarray,
    w_drift: np.ndarray,
    w_action: np.ndarray,
    kappa: float = 1.0,
) -> EstimatorOutput:
    """Transportable Self-Normalized IPS subtracting drift-weighted source baseline:

    Delta V_hat_T-SNIPS = (sum w_tilde * r / sum w_tilde) - (sum w_drift * r / sum w_drift)
    """
    w_tilde = w_drift * w_action
    sum_w_tilde = float(np.sum(w_tilde))
    sum_w_drift = float(np.sum(w_drift))

    v_e = float(np.sum(w_tilde * R0) / sum_w_tilde)
    v_0 = float(np.sum(w_drift * R0) / sum_w_drift)
    est = v_e - v_0

    # Linearized influence approximation for SE
    n0 = len(R0)
    if_e = (w_tilde / (sum_w_tilde / n0)) * (R0 - v_e)
    if_0 = (w_drift / (sum_w_drift / n0)) * (R0 - v_0)
    psi = if_e - if_0
    se = float(np.std(psi, ddof=1) / np.sqrt(n0))
    return EstimatorOutput.from_point_and_se("T-SNIPS", est, se, kappa=kappa)


def estimate_t_dr(
    R0: np.ndarray,
    q_hat_obs: np.ndarray,
    w_drift: np.ndarray,
    w_action: np.ndarray,
    delta_q_hat_target: np.ndarray,
    stationary: bool = False,
    kappa: float = 1.0,
) -> EstimatorOutput:
    """Two-Sample Transportable Doubly Robust (T-DR) lift estimator and SE^2.

    For covariate shift (D1 target, D0 source):
      Delta V_hat = mean_{D1}(Delta q_hat) + mean_{D0}(w_drift * (w_i - 1) * (r_i - q_hat_obs))
      SE^2 = Var_{D1}(Delta q_hat)/N1 + Var_{D0}(w_drift * (w_i - 1) * (r_i - q_hat_obs))/N0

    When stationary=True (P1 = P0 on same sample), SE reduces to one-sample EIF variance.
    """
    corr = w_drift * (w_action - 1.0) * (R0 - q_hat_obs)

    if stationary:
        if len(delta_q_hat_target) != len(R0):
            raise ValueError("Stationary one-sample EIF requires len(delta_q_hat_target) == len(R0).")
        psi = delta_q_hat_target + corr
        est = float(np.mean(psi))
        se = float(np.std(psi, ddof=1) / np.sqrt(len(psi)))
        return EstimatorOutput.from_point_and_se("OneSample-DR", est, se, kappa=kappa)

    n1 = len(delta_q_hat_target)
    n0 = len(corr)
    est = float(np.mean(delta_q_hat_target) + np.mean(corr))
    var_total = float(np.var(delta_q_hat_target, ddof=1) / n1 + np.var(corr, ddof=1) / n0)
    se = float(np.sqrt(max(var_total, 0.0)))
    return EstimatorOutput.from_point_and_se("TwoSample-T-DR", est, se, kappa=kappa)


def estimate_dr_unweighted(
    R0: np.ndarray,
    q_hat_obs: np.ndarray,
    w_action: np.ndarray,
    q_hat_all_source: np.ndarray,
    pi_0_source: np.ndarray,
    pi_e_source: np.ndarray,
    kappa: float = 1.0,
) -> EstimatorOutput:
    """Standard source-only Doubly Robust lift ignoring covariate drift (w_drift = 1)."""
    delta_q_source = np.sum((pi_e_source - pi_0_source) * q_hat_all_source, axis=1)
    psi = delta_q_source + (w_action - 1.0) * (R0 - q_hat_obs)
    est = float(np.mean(psi))
    se = float(np.std(psi, ddof=1) / np.sqrt(len(psi)))
    return EstimatorOutput.from_point_and_se("Unweighted-DR", est, se, kappa=kappa)


def estimate_dros(
    R0: np.ndarray,
    q_hat_obs: np.ndarray,
    w_drift: np.ndarray,
    w_action: np.ndarray,
    delta_q_hat_target: np.ndarray,
    shrinkage_lambda: float = 10.0,
    kappa: float = 1.0,
) -> EstimatorOutput:
    """Doubly Robust with Optimistic Shrinkage (DRos, Su et al. 2020) baseline.

    Applies shrinkage w_lambda = (lambda * w) / (w^2 + lambda) to combined weights.
    """
    w_tilde = w_drift * w_action
    w_shrunk = (shrinkage_lambda * w_tilde) / (w_tilde ** 2 + shrinkage_lambda)
    w_base_shrunk = (shrinkage_lambda * w_drift) / (w_drift ** 2 + shrinkage_lambda)
    corr = (w_shrunk - w_base_shrunk) * (R0 - q_hat_obs)

    est = float(np.mean(delta_q_hat_target) + np.mean(corr))
    var_total = float(
        np.var(delta_q_hat_target, ddof=1) / len(delta_q_hat_target)
        + np.var(corr, ddof=1) / len(corr)
    )
    se = float(np.sqrt(max(var_total, 0.0)))
    return EstimatorOutput.from_point_and_se("T-DRos", est, se, kappa=kappa)
