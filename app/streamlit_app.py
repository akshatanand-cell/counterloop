"""CounterLoop Interactive Diagnostic Console (scoped strictly to certificate & sweeps)."""

import json
import os
import sys
import numpy as np
import matplotlib.pyplot as plt
import streamlit as st

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from counterloop.benchmarks import generate_sign_flip_dataset, run_auditor_pipeline
from counterloop.sensitivity import compute_msm_bounds


st.set_page_config(page_title="CounterLoop Diagnostic Auditor", layout="wide")

st.title("CounterLoop: Audited Off-Policy Evaluation Console")
st.caption(
    "Perceptron Hackathon 2026 (IIT Bombay - Optiver AI Innovation Lab) | "
    "Problem Statement 3: Off-Policy Evaluation under Drift & Support Collapse"
)

with st.sidebar:
    st.header("Audit Simulation Controls")
    seed = st.number_input("Random Seed", min_value=1, max_value=9999, value=42, step=1)
    delta_mu = st.slider("Covariate Shift (Delta mu_x in sigma)", 0.0, 1.5, 0.8, 0.1)
    min_prop_floor = st.slider("Logging Support Floor min(pi_0)", 0.002, 0.10, 0.05, 0.002)
    tau_star = st.slider("ESS Gate Fraction tau* = n_eff*/N_0", 0.01, 0.15, 0.033, 0.005)
    backend = st.selectbox("Nuisance Cross-Fit Model (5-Fold DML)", ["ridge", "gbdt"])
    gamma_max = st.slider("Sensitivity Sweep Max Gamma", 1.1, 3.0, 2.0, 0.1)

dataset = generate_sign_flip_dataset(
    seed=int(seed),
    n_source=10000,
    n_target=5000,
    delta_mu=float(delta_mu),
    min_propensity_floor=float(min_prop_floor),
)
res = run_auditor_pipeline(dataset, backend=backend, tau_star=float(tau_star), seed=int(seed))
cert = res["certificate"]
dec = res["decision"]
diag = res["diagnostics"]
cf = res["crossfit"]

# Top KPI Cards
c1, c2, c3, c4 = st.columns(4)
c1.metric("True Target Lift", f"{dataset.true_deployment_lift:+.4f}")
c2.metric("Naive Source Lift", f"{cert['naive_observational_lift']['value']:+.4f}")
c3.metric("Two-Sample T-DR", f"{cert['two_sample_transportable_dr']['estimated_lift']:+.4f}")
c4.metric("Auditor Verdict", f"{dec.verdict} -> {dec.action}")

st.info(
    f"**Support Audit:** min(pi_0) = `{diag.min_propensity:.4f}` | "
    f"ESS `n_eff` = `{diag.effective_sample_size:.1f}` ({diag.ess_fraction*100:.1f}% of N_0) | "
    f"OOF MSE (`{cf.backend_used}`) = `{cf.oof_mse:.4f}` | "
    f"Runtime = `{res['elapsed_ms']:.1f} ms` | "
    f"Reason: {dec.reason}"
)

col_left, col_right = st.columns(2)

with col_left:
    st.subheader("Estimator Comparison (95% Wald CIs)")
    names = list(res["estimators"].keys())
    ests = [res["estimators"][k].estimated_lift for k in names]
    errs = [1.96 * res["estimators"][k].standard_error for k in names]

    fig1, ax1 = plt.subplots(figsize=(6, 3.6))
    y_pos = np.arange(len(names))
    ax1.errorbar(ests, y_pos, xerr=errs, fmt="o", capsize=4, color="#1e3a8a")
    ax1.axvline(0.0, color="#64748b", linestyle="--", linewidth=1.0, label="Zero Lift")
    ax1.axvline(dataset.true_deployment_lift, color="#16a34a", linestyle=":", linewidth=1.6, label="True Target Lift")
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(names)
    ax1.set_xlabel("Estimated Policy Lift")
    ax1.legend(loc="best", fontsize=8)
    ax1.grid(axis="x", alpha=0.3)
    st.pyplot(fig1)

with col_right:
    st.subheader("Marginal Sensitivity Sweep (Unobserved Confounding Gamma)")
    gammas = np.linspace(1.0, float(gamma_max), 15)
    tdr_out = res["estimators"]["TwoSample-T-DR"]
    lbs, ubs = [], []
    for g in gammas:
        b = compute_msm_bounds(
            dataset.R0,
            cf.q_hat_obs,
            diag.w_drift,
            diag.w_action_clipped,
            cf.delta_q_hat_target,
            gamma=float(g),
            standard_error=tdr_out.standard_error,
        )
        lbs.append(b.lower_bound)
        ubs.append(b.upper_bound)

    fig2, ax2 = plt.subplots(figsize=(6, 3.6))
    ax2.fill_between(gammas, lbs, ubs, color="#93c5fd", alpha=0.45, label="MSM 95% Interval")
    ax2.plot(gammas, lbs, color="#1d4ed8", linewidth=1.4)
    ax2.plot(gammas, ubs, color="#1d4ed8", linewidth=1.4)
    ax2.axhline(0.0, color="#dc2626", linestyle="--", linewidth=1.1, label="Zero Sign Flip Line")
    ax2.set_xlabel("Sensitivity Factor Gamma = exp(gamma)")
    ax2.set_ylabel("Policy Lift Bounds")
    ax2.legend(loc="best", fontsize=8)
    ax2.grid(alpha=0.3)
    st.pyplot(fig2)

st.subheader("Standardized Machine-Readable Diagnostic Certificate")
cert_json = json.dumps(cert, indent=2)
st.code(cert_json, language="json")
st.download_button(
    "Download Diagnostic Certificate (.json)",
    data=cert_json,
    file_name=f"counterloop_certificate_seed{int(seed)}.json",
    mime="application/json",
)
