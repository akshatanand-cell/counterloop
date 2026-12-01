"""Midway checkpoint demonstration script: reproducible sign-flip interception."""

import json
import os
import sys
import time
import tracemalloc

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from counterloop.benchmarks import generate_sign_flip_dataset, run_auditor_pipeline
from counterloop.crossfit import predict_cached_target_contrast
from counterloop.estimators import estimate_t_dr


def main():
    tracemalloc.start()
    ds = generate_sign_flip_dataset(seed=42, n_source=10000, n_target=5000, delta_mu=0.8)

    print("=" * 72)
    print("CounterLoop Midway Prototype Demo (Seed=42, Covariate Shift Δμ=0.8σ)")
    print("=" * 72)
    print(f"True Target Deployment Lift ΔV*: {ds.true_deployment_lift:+.4f}\n")

    for backend in ("ridge", "gbdt"):
        res = run_auditor_pipeline(ds, backend=backend, seed=42)
        cf = res["crossfit"]
        diag = res["diagnostics"]
        dec = res["decision"]

        # Measure cached inference speed on pre-fitted fold models
        t0 = time.perf_counter()
        dq_cached = predict_cached_target_contrast(
            cf.fold_models, ds.X1, ds.pi_0_target, ds.pi_e_target
        )
        _ = estimate_t_dr(
            ds.R0, cf.q_hat_obs, diag.w_drift, diag.w_action_clipped, dq_cached
        )
        cached_ms = (time.perf_counter() - t0) * 1000.0

        print(f"--- Backend: {cf.backend_used} (OOF MSE: {cf.oof_mse:.4f}) ---")
        print(f"Full Cross-Fit Time: {res['elapsed_ms']:.1f} ms | Cached Query Time: {cached_ms:.2f} ms")
        print(f"Support Audit: min(pi_0)={diag.min_propensity:.4f}, n_eff={diag.effective_sample_size:.1f} ({diag.ess_fraction*100:.1f}% of N_0)")
        for name, est_out in res["estimators"].items():
            print(
                f"  {name:16s}: {est_out.estimated_lift:+.4f} "
                f"(95% CI: [{est_out.ci_low:+.4f}, {est_out.ci_high:+.4f}])"
            )
        print(f"Verdict: {dec.verdict} | Action: {dec.action} ({dec.reason})\n")

    current_bytes, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    res_ridge = run_auditor_pipeline(ds, backend="ridge", seed=42)
    res_ridge["certificate"]["system_performance"]["peak_ram_mb"] = round(peak_bytes / (1024 * 1024), 2)

    print("--- Standardized JSON Diagnostic Certificate (Ridge Fast Path) ---")
    print(json.dumps(res_ridge["certificate"], indent=2))


if __name__ == "__main__":
    main()
