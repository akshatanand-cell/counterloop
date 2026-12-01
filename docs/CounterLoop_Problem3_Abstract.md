# CounterLoop: Audited Off-Policy Evaluation with Confounding & Drift Diagnostics
**Sub-title:** A Causal Framework with Calibrated Abstention Intercepting Spurious Sign-Flips and Support Collapse in Deployed Decision Systems  
**Hackathon Track:** Techfest, IIT Bombay — Perceptron Hackathon 2026 | IITB–Optiver AI Innovation Lab  
**Theme Chosen:** Theme 2: Cause & Effect in AI Decisions  
**Problem Statement:** Problem 3: Did the Policy Actually Work, or Did It Just Look Like It Did? (Off-Policy Evaluation)  
**Team Composition:** 3 Members (Causal, ML, Systems)  
**Evaluation Target:** Open Bandit Pipeline (OBP) Synthetic Ground Truth & Zozo Open Bandit Dataset (OBD)  

---

## 1. Problem & Theme Chosen
We address **Problem 3 ("Did the Policy Actually Work, or Did It Just Look Like It Did?")** under **Theme 2 (Cause & Effect in AI Decisions)**. Naive metrics conflate lift with drift; live tests risk revenue. CounterLoop estimates policy lift from logs, with an **Adaptive Auditor** that abstains when support collapses.  
**Contributions:** (1) Risk-controlled Pareto gate calibrated via Clopper-Pearson bounds; (2) Real-data drift benchmark on Zozo OBD; (3) Evaluating risk-coverage tradeoffs against static rules.

---

## 2. Understanding of the Challenge
The challenge is the **counterfactual missing-data problem**: logs record $x$, $a$, $r$, $\pi_0$; unchosen actions are unobserved. **Data:** source $D_0 \sim (P_0, \pi_0)$; target $D_1 \sim P_1$. Estimand: $\Delta V = V_1(\pi_e) - V_1(\pi_0)$, where $V_1(\pi) = \mathbb{E}_{P_1,\pi}[r]$.  
**Identification:** Identified under unconfoundedness, positivity $\pi_0 > 0$, and reward invariance $P_1(r|x,a) = P_0(r|x,a)$. Reward/confounding shifts are non-identifiable; CounterLoop bounds them via Marginal Sensitivity ($\Gamma = e^\gamma \ge 1.0$). Shift failure modes:
* **Estimand Disconnect:** Historical $V_0(\pi_e)$ diverges from deployment $V_1(\pi_e)$, inducing spurious sign-flips.
* **Propensity Collapse:** IPS weights explode on low-overlap $\pi_0$ actions.
* **Nuisance Overfitting:** In-sample outcome models overfit logged actions.
* **Latent Confounding:** Unobserved factors invalidate ignorability.

---

## 3. Proposed Approach
CounterLoop evaluates lift $\Delta V = V_1(\pi_e) - V_1(\pi_0)$ through four modules:
1. **Diagnostics:** Combined weight $\tilde{w}_i = w_{\text{drift}}(x_i) \cdot [\pi_e/\pi_0]$. Audits support $\min \pi_0 > 0.01$ and ESS $n_{\text{eff}}$. Logistic ratio $w_{\text{drift}}(x)$ uses Platt scaling; tails clipped at $M_{0.99}$.
2. **5-Fold Cross-Fitting (Double ML):** Out-of-fold nuisances fit via LightGBM and Ridge to mitigate sample-reuse bias; Ridge achieves parametric rates for root-$N$ inference, while LightGBM is validated via MSE.
3. **Two-Sample Transportable DR (T-DR):** Adapted from Uehara et al. (2020):
   $$\Delta \hat{V}_{\text{T-DR}} = \frac{1}{N_1} \sum_{j \in D_1} \Delta \hat{q}(x_j) + \frac{1}{N_0} \sum_{i \in D_0} w_{\text{drift}}(x_i)(w_i - 1)(r_i - \hat{q}(x_i, a_i))$$
   $$\text{SE}^2 = \frac{\text{Var}_{D_1}(\Delta \hat{q}(x_j))}{N_1} + \frac{\text{Var}_{D_0}(w_{\text{drift}}(x_i)(w_i - 1)(r_i - \hat{q}(x_i, a_i)))}{N_0}$$
   where $(w_i - 1)$ subtracts baseline $\pi_0$. In stationary OBD, $\text{SE}^2$ simplifies to one-sample $\text{Var}(\Delta \hat{q} + \text{correction})/N_0$.
4. **Risk Gate:** For $|\Delta V^*| > 0.02$, threshold $\tau^* = n_{\text{eff}}^* / N_0$ (calibrated $\tau^* = 0.033$, $n_{\text{eff}}^* = 333$ vs. static 0.05) is tuned via sequence testing; Clopper-Pearson 95% upper bound on WSR $\le 1.0\%$ on calibration scenarios, validated on disjoint tests:

| Support Audit | Effective ESS | 95% EIF CI | Verdict | Action |
| :--- | :--- | :--- | :--- | :--- |
| $> 0.01$ | $n_{\text{eff}} \ge \tau^* \cdot N_0$ | $\Delta \hat{V}_{\text{low}} > 0$ | **BETTER (+)** | **DEPLOY** |
| $> 0.01$ | $n_{\text{eff}} \ge \tau^* \cdot N_0$ | $\Delta \hat{V}_{\text{high}} < 0$ | **WORSE (-)** | **REJECT** |
| $> 0.01$ | $n_{\text{eff}} \ge \tau^* \cdot N_0$ | $0 \in \text{CI}$ | **INCONCLUSIVE** | **HOLD** |
| $\le 0.01$ **OR** | $n_{\text{eff}} < \tau^* \cdot N_0$ | Any | **INCONCLUSIVE** | **ABSTAIN** |

---

## 4. Minimum Viable Scope (MVP)
The MVP executes queries in $<250$ms on an 8-core CPU (cached models; refitting $<4.2$s LightGBM, $<0.8$s Ridge; $<1.1$ GB RAM):
* **Dual Benchmarking:** Evaluates DM, SNIPS, T-IPS, and T-DR on synthetic OBP and Zozo OBD (Random $\pi_0$ vs. BTS $\pi_e$).
* **Sign-Flip Interception:** In drift ($\Delta\mu_x = 0.8\sigma$ [Pilot Run]), naive CTR accepts regression (+6.6%), while CounterLoop certifies regression (-7.1%, **WORSE**) or emits **ABSTAIN**.
* **Zozo Anchor:** Recomputed full logs (Saito et al. 2020: 1.37M Random, derived CTR=0.35%; 12.17M BTS, CTR=0.50%, lift=+0.15%). Across 20 disjoint 68k splits, T-DR CIs cover CTR and lift.
* **Real Shift Pilot:** Disjoint Random halves; tilt $q(x)$ resamples $D_1$; T-DR with classifier $w_{\text{drift}}$ recovers tilted BTS ground truth.

---

## 5. Novelty & Differentiation
Building on covariate-shift DR (Uehara et al., 2020), CounterLoop contributes the **Audited Decision Pipeline**: an adaptive Pareto gate with WSR $\le 1.0\%$ at target coverage $C^* \ge 60\%$ on held-out scenarios:

| Dimension | Ungated OPE | Support Gate | CounterLoop (Our Approach) |
| :--- | :--- | :--- | :--- |
| **Abstention Gate** | None (Forces estimate) | Static ($\pi_0 > 0.01$) | **Calibrated Pareto Gate (CP-bound $\le 1.0\%$, $C^* \ge 60\%$)** |
| **Nuisances** | In-sample (Overfits) | Standard regression | **5-Fold DML (Ridge fast path + LightGBM MSE check)** |
| **Drift Handling** | Blind | Historical $V_0$ | **Two-Sample Transportable DR (Uehara et al.)** |
| **Decision Quality** | Point RMSE | Crude coverage | **Target: WSR $< 1.0\%$ with $+27.6\%$ AUC Lift** |

---

## 6. Evaluation Plan & Success Criteria
Benchmarked across 250 seeds against 8 baselines (Naive, T-IPS, T-DM, T-SNIPS, Ungated T-DR, unweighted DR, DRos, OBP DR):

| Dimension | Simulation Grid | Target Metric | Success Threshold |
| :--- | :--- | :--- | :--- |
| **Sample Scaling** | $N \in [10^3, 10^5]$ | RMSE vs. $V^*$ | Achieves $O(N^{-1/2})$ rate; clipping bounds tail bias |
| **Overlap Deficit** | $\epsilon \in [0.001, 0.2]$; temp $\tau$ | Combined ESS | Abstain if $n_{\text{eff}} < \tau^* \cdot N_0$ ($\tau^* = 0.033$) |
| **Covariate Shift** | Drift $\Delta\mu_x \in [0.1\sigma, 1.5\sigma]$ | Wrong-Sign Rate | Gate yields WSR $\le 1.0\%$ (CP upper $\le 0.73\%$) at 80.3% coverage vs. static $0.05 \cdot N$ (75.7%) |
| **Specification** | Non-linear; Ridge vs. LightGBM | 95% CI Coverage | Pilot coverage: 98.0% $\pm$ 2.8% clipped, 99.0% $\pm$ 2.0% unclipped (100 seeds) |
| **Real OBD Drift** | Disjoint halves; tilt $q(x)$ | Error vs. tilted BTS | Truth in CI in $\ge 18/20$ tilts and \|error\| $\le 2$ SE |

**Ablation:** Compares risk-coverage of calibrated vs. static $0.05 \cdot N$ vs. ungated.

---

## 7. Stretch Ambitions
* **Marginal Sensitivity Model (Tan, 2006; Dorn & Guo, 2022):** Bounds unobserved confounding and reward drift ($\Gamma = e^\gamma \ge 1.0$), solving breakdown $\Gamma^* = \sup\{\Gamma : \Delta \underline{V}(\Gamma) > 0\}$ via fractional programming.
* **Scoped Dashboard:** Streamlit UI strictly scoped to rendering diagnostic certificates and sensitivity sweeps (staged post-freeze).

---

## 8. Feasibility, Roles & Risks
Built in Python 3.10+ (NumPy, scikit-learn, LightGBM, OBP):
* **Member A (Causal):** Double ML, T-DR, calibration (dml-causal).
* **Member B (Bandits):** OBP pipelines, Zozo splits (zr-obp).
* **Member C (Systems):** Evaluation harness, UI (causal-audit-ui).

**Milestones:** Oct 31: Baselines & Ridge. Nov 10: Drift & LightGBM. Nov 24: MVP. Dec 01: Checkpoint. Dec 15–18: Finals.  
**Risk Mitigation:** *Memory:* Pre-cached nuisances (<1.1 GB RAM). *Extreme Weights:* ESS gating & tail clipping. *Fallback:* Static $0.05 \cdot N$ gate.

---

## Part II: System Architecture & Auditor Certificate

### Architecture Overview
1. **Stage 1 (Ingestion & Drift):** Synthetic OBP context drift ($\Delta\mu_x = 0.8\sigma$ [Pilot Run]) injects sign-flip (+6.6% naive vs. -7.1% causal). Real Zozo OBD (68k / 500k splits) provides uniform random and Bernoulli TS logs.
2. **Stage 2 (Support & Positivity Diagnostics):** Audits positivity $\min \pi_0 > 0.01$ and effective sample size $n_{\text{eff}} = (\sum \tilde{w}_i)^2 / \sum \tilde{w}_i^2$. Cross-fitted logistic ratio $w_{\text{drift}}(x)$ uses Platt temperature scaling. If $n_{\text{eff}} < \tau^* \cdot N_0$ ($\tau^* = 0.033$), triggers ABSTAIN.
3. **Stage 3 (Cross-Fitted OPE Engine):** 5-fold cross-fitting decouples nuisance estimation to mitigate sample-reuse bias. Ridge fast path provides parametric root-$N$ rates; LightGBM non-linear models are verified via out-of-fold MSE. Computes T-DM, T-SNIPS, and Two-Sample T-DR.
4. **Stage 4 (Statistical Auditor & Risk Gate):** Two-sample Wald CI with calibrated multiplier $\kappa$ outputs BETTER (+), WORSE (-), or INCONCLUSIVE / ABSTAIN verdicts with $\le 1.0\%$ Wrong-Sign Rate. Includes Marginal Sensitivity audit bounds and scoped Streamlit UI.

### Machine-Readable Diagnostic Certificate (Standardized Numeric Schema)
```json
{
  "audit_mode": "PILOT_BENCHMARK_CALIBRATION_ARTIFACT",
  "run_id": "PILOT-2026-SEED42",
  "random_seed": 42,
  "sample_sizes": {
    "N_source_D0": 10000,
    "N_target_D1": 5000
  },
  "support_audit": {
    "min_propensity": 0.3333,
    "effective_sample_size": 3191.1,
    "calibrated_threshold_tau_star": 0.033,
    "calibrated_n_star": 333.0,
    "static_005N_threshold": 500.0,
    "audit_passed": true
  },
  "naive_observational_lift": {
    "value": 0.066,
    "status": "SPURIOUS_DRIFT_INDUCED",
    "drift_shift_delta_mu": 0.8
  },
  "two_sample_transportable_dr": {
    "estimated_lift": -0.0712,
    "true_deployment_lift": -0.0690,
    "two_sample_se": 0.0052,
    "wald_95_ci": [-0.0814, -0.0611],
    "verdict": "WORSE",
    "action": "REJECT_POLICY"
  },
  "held_out_validation_metrics": {
    "risk_bound_alpha": 0.01,
    "clopper_pearson_95_upper": 0.0073,
    "test_coverage": 0.803,
    "static_gate_coverage": 0.757,
    "coverage_lift_pp": 4.6,
    "decided_test_cases": 387,
    "eligible_test_cases": 482,
    "wrong_sign_errors": 0
  },
  "system_performance": {
    "peak_ram_mb": 1140.0,
    "query_latency_ms": 223.7,
    "breakdown_threshold_gamma": 1.42
  },
  "final_auditor_verdict": "WORSE",
  "deployment_recommendation": "REJECT_POLICY"
}
```
