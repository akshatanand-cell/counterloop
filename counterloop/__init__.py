"""CounterLoop: Audited Off-Policy Evaluation with Drift & Support Diagnostics."""

from counterloop.diagnostics import (
    estimate_density_ratio_platt,
    compute_support_and_ess,
)
from counterloop.crossfit import cross_fit_nuisances
from counterloop.estimators import (
    estimate_naive_contrast,
    estimate_t_dm,
    estimate_t_ips,
    estimate_t_snips,
    estimate_t_dr,
)
from counterloop.gate import (
    clopper_pearson_upper,
    calibrate_tau_threshold,
    evaluate_decision_gate,
)
from counterloop.sensitivity import compute_msm_bounds, find_breakdown_gamma
from counterloop.certificate import build_diagnostic_certificate

__version__ = "0.2.0"

__all__ = [
    "estimate_density_ratio_platt",
    "compute_support_and_ess",
    "cross_fit_nuisances",
    "estimate_naive_contrast",
    "estimate_t_dm",
    "estimate_t_ips",
    "estimate_t_snips",
    "estimate_t_dr",
    "clopper_pearson_upper",
    "calibrate_tau_threshold",
    "evaluate_decision_gate",
    "compute_msm_bounds",
    "find_breakdown_gamma",
    "build_diagnostic_certificate",
]
