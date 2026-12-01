"""Generates Priority-1 Benchmark Sheets (CSVs) & High-DPI Plots across Synthetic Drift & Zozo OBD."""

import os
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from counterloop.benchmarks import generate_sign_flip_dataset
from counterloop.diagnostics import estimate_density_ratio_platt, compute_support_and_ess
from counterloop.crossfit import cross_fit_nuisances
from counterloop.estimators import (
    estimate_naive_contrast,
    estimate_t_dm,
    estimate_t_ips,
    estimate_t_snips,
    estimate_dr_unweighted,
    estimate_dros,
    estimate_t_dr,
)
from counterloop.gate import calibrate_tau_threshold, clopper_pearson_upper
from counterloop.zozo_adapter import run_zozo_tilted_drift_experiment


RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def run_multi_estimator_drift_sheet(n_seeds: int = 20, delta_mus=(0.0, 0.4, 0.8, 1.2)):
    """Run all 7 estimators across drift levels and Ridge vs LightGBM backends."""
    rows = []
    for backend in ("ridge", "lightgbm"):
        for delta_mu in delta_mus:
            est_records = {
                k: []
                for k in (
                    "Naive",
                    "T-DM",
                    "T-IPS",
                    "T-SNIPS",
                    "Unweighted-DR",
                    "T-DRos",
                    "TwoSample-T-DR",
                )
            }
            trues = []
            latencies = []
            oof_mses = []

            for s in range(n_seeds):
                seed = 100 + s
                ds = generate_sign_flip_dataset(
                    seed=seed, n_source=4000, n_target=2000, delta_mu=delta_mu
                )
                t0 = time.perf_counter()
                row_idx = np.arange(len(ds.X0))
                pi0_act = ds.pi_0_source[row_idx, ds.A0]
                pie_act = ds.pi_e_source[row_idx, ds.A0]

                w_drift = estimate_density_ratio_platt(ds.X0, ds.X1, random_state=seed)
                diag = compute_support_and_ess(w_drift, pie_act, pi0_act, clip_quantile=0.99)
                cf = cross_fit_nuisances(
                    ds.X0,
                    ds.A0,
                    ds.R0,
                    ds.X1,
                    ds.pi_0_target,
                    ds.pi_e_target,
                    n_actions=ds.pi_0_source.shape[1],
                    backend=backend,
                    random_state=seed,
                )

                outs = {
                    "Naive": estimate_naive_contrast(
                        ds.R0, diag.w_action_clipped, cf.q_hat_all_source, ds.pi_0_source, ds.pi_e_source
                    ),
                    "T-DM": estimate_t_dm(cf.delta_q_hat_target),
                    "T-IPS": estimate_t_ips(ds.R0, diag.w_drift, diag.w_action_clipped),
                    "T-SNIPS": estimate_t_snips(ds.R0, diag.w_drift, diag.w_action_clipped),
                    "Unweighted-DR": estimate_dr_unweighted(
                        ds.R0, cf.q_hat_obs, diag.w_action_clipped, cf.q_hat_all_source, ds.pi_0_source, ds.pi_e_source
                    ),
                    "T-DRos": estimate_dros(
                        ds.R0, cf.q_hat_obs, diag.w_drift, diag.w_action_clipped, cf.delta_q_hat_target
                    ),
                    "TwoSample-T-DR": estimate_t_dr(
                        ds.R0, cf.q_hat_obs, diag.w_drift, diag.w_action_clipped, cf.delta_q_hat_target
                    ),
                }
                latencies.append((time.perf_counter() - t0) * 1000.0)
                oof_mses.append(cf.oof_mse)
                trues.append(ds.true_deployment_lift)
                for k, v in outs.items():
                    est_records[k].append(v)

            trues_arr = np.array(trues)
            for name, outs in est_records.items():
                ests = np.array([o.estimated_lift for o in outs])
                lows = np.array([o.ci_low for o in outs])
                highs = np.array([o.ci_high for o in outs])

                rmse = float(np.sqrt(np.mean((ests - trues_arr) ** 2)))
                bias = float(np.mean(ests - trues_arr))
                cov95 = float(np.mean((lows <= trues_arr) & (trues_arr <= highs)))
                decided = (lows > 0.0) | (highs < 0.0)
                n_dec = int(np.sum(decided))
                wsr = (
                    float(np.sum(decided & (np.sign(ests) != np.sign(trues_arr))) / n_dec)
                    if n_dec > 0
                    else 0.0
                )

                rows.append({
                    "backend": backend,
                    "delta_mu_sigma": delta_mu,
                    "estimator": name,
                    "n_seeds": n_seeds,
                    "mean_true_lift": round(float(np.mean(trues_arr)), 5),
                    "mean_est_lift": round(float(np.mean(ests)), 5),
                    "rmse": round(rmse, 5),
                    "bias": round(bias, 5),
                    "ci95_coverage": round(cov95, 4),
                    "wrong_sign_rate": round(wsr, 4),
                    "decided_fraction": round(n_dec / float(n_seeds), 4),
                    "mean_oof_mse": round(float(np.mean(oof_mses)), 4),
                    "mean_pipeline_ms": round(float(np.mean(latencies)), 1),
                })

    df_bench = pd.DataFrame(rows)
    out_csv = RESULTS_DIR / "benchmark_summary.csv"
    df_bench.to_csv(out_csv, index=False)
    print(f"Saved Sheet 1 -> {out_csv} ({len(df_bench)} rows)")
    return df_bench


def run_zozo_sheet(n_tilts: int = 20):
    """Run Priority 1 Zozo Open Bandit real-data covariate-shift benchmark."""
    records = run_zozo_tilted_drift_experiment(n_tilts=n_tilts, tilt_strength=0.5, base_seed=42, backend="ridge")
    df_zozo = pd.DataFrame(records)
    out_csv = RESULTS_DIR / "zozo_real_obd_sheet.csv"
    df_zozo.to_csv(out_csv, index=False)
    cov = float(df_zozo["covered_95"].mean())
    w2se = float(df_zozo["within_2se"].mean())
    print(
        f"Saved Sheet 2 -> {out_csv} ({len(df_zozo)} tilts | "
        f"CI95 Coverage={cov*100:.1f}% | |err|<=2SE={w2se*100:.1f}%)"
    )
    return df_zozo


def generate_plots(df_bench: pd.DataFrame, df_zozo: pd.DataFrame):
    """Render clean high-DPI benchmark plots for Mentor Report and README."""
    # Plot 1: Sign-Flip Bias & RMSE across Covariate Drift (Ridge backend)
    sub = df_bench[df_bench["backend"] == "ridge"]
    focus_ests = ["Naive", "Unweighted-DR", "T-SNIPS", "T-DRos", "TwoSample-T-DR"]
    colors = {
        "Naive": "#dc2626",
        "Unweighted-DR": "#ea580c",
        "T-SNIPS": "#0284c7",
        "T-DRos": "#7c3aed",
        "TwoSample-T-DR": "#15803d",
    }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0), dpi=180)
    for est_name in focus_ests:
        s_df = sub[sub["estimator"] == est_name].sort_values("delta_mu_sigma")
        ax1.plot(
            s_df["delta_mu_sigma"],
            s_df["rmse"],
            marker="o",
            linewidth=2.0,
            label=est_name,
            color=colors[est_name],
        )
        ax2.plot(
            s_df["delta_mu_sigma"],
            s_df["mean_est_lift"],
            marker="s",
            linewidth=2.0,
            label=est_name,
            color=colors[est_name],
        )

    true_curve = sub[sub["estimator"] == "TwoSample-T-DR"].sort_values("delta_mu_sigma")
    ax2.plot(
        true_curve["delta_mu_sigma"],
        true_curve["mean_true_lift"],
        linestyle="--",
        color="#0f172a",
        linewidth=2.0,
        label="True Target Lift ΔV*",
    )
    ax2.axhline(0.0, color="#94a3b8", linestyle=":", linewidth=1.0)

    ax1.set_title("RMSE vs. Covariate Shift (20 Seeds/Point)", fontsize=10, fontweight="bold")
    ax1.set_xlabel("Covariate Shift Δμ_x (σ)")
    ax1.set_ylabel("Root Mean Squared Error (RMSE)")
    ax1.grid(alpha=0.3)
    ax1.legend(fontsize=8)

    ax2.set_title("Sign-Flip Interception Under Drift", fontsize=10, fontweight="bold")
    ax2.set_xlabel("Covariate Shift Δμ_x (σ)")
    ax2.set_ylabel("Mean Estimated Policy Lift")
    ax2.grid(alpha=0.3)
    ax2.legend(fontsize=7.5)

    plt.tight_layout()
    p1 = RESULTS_DIR / "benchmark_sign_flip_and_rmse.png"
    fig.savefig(p1, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved Plot 1 -> {p1}")

    # Plot 2: Zozo Tilted Drift Recovery across 20 Disjoint Splits
    fig2, ax = plt.subplots(figsize=(8.8, 3.8), dpi=180)
    tilts = df_zozo["tilt_id"].to_numpy()
    ests = df_zozo["t_dr_est"].to_numpy()
    err_bars = 1.96 * df_zozo["t_dr_se"].to_numpy()
    trues_z = df_zozo["true_tilted_lift"].to_numpy()

    ax.errorbar(tilts, ests, yerr=err_bars, fmt="o", capsize=3.5, color="#1e3a8a", label="CounterLoop T-DR (95% CI)")
    ax.scatter(tilts, trues_z, color="#16a34a", marker="D", s=34, zorder=5, label="Tilted Random Ground Truth")
    ax.axhline(0.0, color="#cbd5e1", linestyle="--", linewidth=1.0)
    ax.set_title("Zozo Open Bandit Real-Log Covariate Shift (20 Disjoint Half-Splits)", fontsize=10, fontweight="bold")
    ax.set_xlabel("Independent Disjoint Exponential-Tilt Split ID")
    ax.set_ylabel("Estimated Policy Lift (CTR Scale)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8.5)

    plt.tight_layout()
    p2 = RESULTS_DIR / "zozo_tilted_drift_recovery.png"
    fig2.savefig(p2, bbox_inches="tight")
    plt.close(fig2)
    print(f"Saved Plot 2 -> {p2}")


def main():
    df_bench = run_multi_estimator_drift_sheet(n_seeds=20)
    df_zozo = run_zozo_sheet(n_tilts=20)
    generate_plots(df_bench, df_zozo)

    print("\n--- Summary Snapshot at Heavy Drift (Δμ = 0.8σ, Ridge vs LightGBM) ---")
    snap = df_bench[df_bench["delta_mu_sigma"] == 0.8][
        ["backend", "estimator", "mean_true_lift", "mean_est_lift", "rmse", "ci95_coverage", "wrong_sign_rate"]
    ]
    print(snap.to_string(index=False))


if __name__ == "__main__":
    main()
