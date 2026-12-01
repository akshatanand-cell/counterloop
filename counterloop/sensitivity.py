"""Marginal Sensitivity Model (Tan, 2006; Dorn & Guo, 2022) confounding bounds."""

from dataclasses import dataclass
import numpy as np


@dataclass
class SensitivityBounds:
    """Lower and upper policy lift bounds under hidden confounding strength Gamma."""

    gamma: float
    lower_bound: float
    upper_bound: float
    preserves_sign: bool


def _exact_fractional_extrema(scores: np.ndarray, gamma: float) -> tuple[float, float]:
    """Solve min/max sum(u_i * s_i) / sum(u_i) subject to 1/gamma <= u_i <= gamma.

    By quasiconvexity/quasiconcavity of linear-fractional ratios, exact extrema occur
    at prefix splits of sorted scores in O(N log N).
    """
    if gamma <= 1.0:
        mean_val = float(np.mean(scores))
        return mean_val, mean_val

    s_sorted = np.sort(scores)
    n = len(s_sorted)
    lo_w = 1.0 / gamma
    hi_w = gamma

    prefix_s = np.concatenate([[0.0], np.cumsum(s_sorted)])
    total_s = prefix_s[-1]

    k = np.arange(n + 1, dtype=float)
    # Lower bound: first k smallest get hi_w, remaining get lo_w
    num_min = hi_w * prefix_s + lo_w * (total_s - prefix_s)
    den_min = hi_w * k + lo_w * (n - k)
    min_val = float(np.min(num_min / den_min))

    # Upper bound: first k smallest get lo_w, remaining get hi_w
    num_max = lo_w * prefix_s + hi_w * (total_s - prefix_s)
    den_max = lo_w * k + hi_w * (n - k)
    max_val = float(np.max(num_max / den_max))

    return min_val, max_val


def compute_msm_bounds(
    R0: np.ndarray,
    q_hat_obs: np.ndarray,
    w_drift: np.ndarray,
    w_action: np.ndarray,
    delta_q_hat_target: np.ndarray,
    gamma: float = 1.0,
    standard_error: float = 0.0,
) -> SensitivityBounds:
    """Compute MSM sensitivity interval [V_low(Gamma), V_high(Gamma)] around T-DR lift."""
    if gamma < 1.0:
        raise ValueError("Sensitivity parameter gamma must satisfy gamma >= 1.0.")

    corr_scores = w_drift * (w_action - 1.0) * (R0 - q_hat_obs)
    dm_base = float(np.mean(delta_q_hat_target))

    corr_min, corr_max = _exact_fractional_extrema(corr_scores, gamma)
    margin = 1.96 * standard_error
    lb = dm_base + corr_min - margin
    ub = dm_base + corr_max + margin

    preserves = (lb > 0.0) or (ub < 0.0)
    return SensitivityBounds(
        gamma=float(gamma),
        lower_bound=float(lb),
        upper_bound=float(ub),
        preserves_sign=bool(preserves),
    )


def find_breakdown_gamma(
    R0: np.ndarray,
    q_hat_obs: np.ndarray,
    w_drift: np.ndarray,
    w_action: np.ndarray,
    delta_q_hat_target: np.ndarray,
    standard_error: float = 0.0,
    max_gamma: float = 5.0,
    tol: float = 1e-3,
) -> float:
    """Binary-search breakdown threshold Gamma* = sup{Gamma : CI_bounds(Gamma) do not cross 0}."""
    b1 = compute_msm_bounds(
        R0, q_hat_obs, w_drift, w_action, delta_q_hat_target, gamma=1.0, standard_error=standard_error
    )
    if not b1.preserves_sign:
        return 1.0

    lo, hi = 1.0, max_gamma
    for _ in range(25):
        mid = 0.5 * (lo + hi)
        bm = compute_msm_bounds(
            R0, q_hat_obs, w_drift, w_action, delta_q_hat_target, gamma=mid, standard_error=standard_error
        )
        if bm.preserves_sign:
            lo = mid
        else:
            hi = mid
        if hi - lo < tol:
            break
    return float(round(lo, 3))
