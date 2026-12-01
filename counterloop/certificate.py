"""Standardized numeric JSON Diagnostic Certificate generator."""

from typing import Any, Dict, Optional
from counterloop.diagnostics import SupportDiagnostics
from counterloop.estimators import EstimatorOutput
from counterloop.gate import GateDecision


def build_diagnostic_certificate(
    run_id: str,
    seed: int,
    n_source: int,
    n_target: int,
    diagnostics: SupportDiagnostics,
    naive_lift: float,
    delta_mu_drift: float,
    tdr_out: EstimatorOutput,
    gate_decision: GateDecision,
    true_deployment_lift: Optional[float] = None,
    breakdown_gamma: Optional[float] = None,
    query_latency_ms: float = 0.0,
    peak_ram_mb: float = 0.0,
    held_out_metrics: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Emit standardized strictly-numeric JSON Diagnostic Certificate."""
    return {
        "audit_mode": "COUNTERLOOP_AUDITED_OPE_CERTIFICATE",
        "run_id": run_id,
        "random_seed": int(seed),
        "sample_sizes": {
            "N_source_D0": int(n_source),
            "N_target_D1": int(n_target),
        },
        "support_audit": {
            "min_propensity": round(float(diagnostics.min_propensity), 4),
            "effective_sample_size": round(float(diagnostics.effective_sample_size), 1),
            "ess_fraction": round(float(diagnostics.ess_fraction), 4),
            "calibrated_threshold_tau_star": round(float(gate_decision.tau_threshold), 4),
            "calibrated_n_star": round(float(gate_decision.tau_threshold * n_source), 1),
            "static_005N_threshold": round(float(0.05 * n_source), 1),
            "clip_threshold_m99": round(float(diagnostics.clip_threshold_m), 4),
            "audit_passed": bool(gate_decision.audit_passed),
        },
        "naive_observational_lift": {
            "value": round(float(naive_lift), 4),
            "status": "SPURIOUS_DRIFT_RISK" if (naive_lift > 0 > tdr_out.estimated_lift) else "OBSERVATIONAL_CONTRAST",
            "drift_shift_delta_mu": round(float(delta_mu_drift), 3),
        },
        "two_sample_transportable_dr": {
            "estimated_lift": round(float(tdr_out.estimated_lift), 4),
            "true_deployment_lift": round(float(true_deployment_lift), 4) if true_deployment_lift is not None else None,
            "two_sample_se": round(float(tdr_out.standard_error), 4),
            "wald_95_ci": [round(float(gate_decision.ci_low), 4), round(float(gate_decision.ci_high), 4)],
            "verdict": gate_decision.verdict,
            "action": gate_decision.action,
        },
        "held_out_validation_metrics": held_out_metrics or {},
        "system_performance": {
            "peak_ram_mb": round(float(peak_ram_mb), 1),
            "query_latency_ms": round(float(query_latency_ms), 2),
            "breakdown_threshold_gamma": round(float(breakdown_gamma), 3) if breakdown_gamma is not None else None,
        },
        "final_auditor_verdict": gate_decision.verdict,
        "deployment_recommendation": gate_decision.action,
    }
