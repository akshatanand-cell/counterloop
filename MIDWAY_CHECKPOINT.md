# CounterLoop — Dec 1 Midway Checkpoint & Finals Build Guide

**Track:** Perceptron Hackathon 2026 (Techfest, IIT Bombay – Optiver AI Innovation Lab)  
**Problem Statement:** Problem 3 — *"Did the Policy Actually Work, or Did It Just Look Like It Did?"*  
**Milestone Date:** December 1, 2026 (Intermediate Progress Submission) $\rightarrow$ **Target Finals:** December 15–18, 2026

---

## 1. What Is Already Built & Verified (Dec 1 Status)

| Module / Component | File | Verification Status |
| :--- | :--- | :--- |
| **Platt Density Ratio & ESS Diagnostics** | `counterloop/diagnostics.py` | Verified via `pytest`: cross-fitted logistic `w_drift(x)`, Platt calibration, $M_{0.99}$ clipping, and bounded `n_eff`. |
| **5-Fold Cross-Fitting (Double ML)** | `counterloop/crossfit.py` | Verified: out-of-fold `Ridge` (fast path) & `HistGradientBoostingRegressor` / optional `LGBMRegressor` + OOF MSE audit + cached inference helper. |
| **Core OPE Estimators** | `counterloop/estimators.py` | Verified: `Naive`, `T-DM`, `T-IPS`, `T-SNIPS` (drift-weighted baseline), and **Two-Sample T-DR** with two-sample $\text{SE}^2$ & stationary 1-sample mode. |
| **Risk-Controlled Pareto Gate** | `counterloop/gate.py` | Verified: exact Clopper-Pearson upper bound, fixed-sequence $\tau^*$ tuner, `DEPLOY / REJECT / HOLD / ABSTAIN` logic. |
| **Marginal Sensitivity Model (Stretch)** | `counterloop/sensitivity.py` | Verified: exact $O(N \log N)$ linear-fractional MSM bounds + binary-search breakdown $\Gamma^*$. |
| **JSON Diagnostic Certificate** | `counterloop/certificate.py` | Verified: strict numeric JSON schema (no unparsed expressions). |
| **Interactive Streamlit Audit Console** | `app/streamlit_app.py` | Ready: live drift/support sliders, estimator CI plot, MSM sweep curve, JSON export. |
| **Automated Test Suite** | `tests/` | **11 / 11 tests passing** (`python -m pytest -v`). |

---

## 2. What to Build Next (Gap to Finals: Dec 1 $\rightarrow$ Dec 15)

To convert this working midway prototype into a **1st-place Finals submission**, build the remaining 4 high-impact deliverables:

1. **Zozo Open Bandit Dataset (OBD) Pipeline & Real-Data Drift Benchmark** *(Priority #1)*
2. **Full 8-Baseline, 250-Seed Synthetic Evaluation Harness + Risk-Coverage AUC Curves** *(Priority #2)*
3. **Pre-Cached Nuisance Artifacts & Real Data Ingestion in Streamlit UI** *(Priority #3)*
4. **Live Benchmark Plots & Finals Pitch Deck Assets** *(Priority #4)*

---

## 3. Exact Step-by-Step Guide: How to Build Each Remaining Piece

### Step 1: Add the Zozo Open Bandit Dataset Loader (`counterloop/zozo_adapter.py`)
**Why:** Judges specifically check whether your estimator works on real bandit production logs (`1.37M Random` vs. `12.17M Bernoulli TS`), not only synthetic data.

**How to build:**
1. Install `obp`: `pip install obp lightgbm`
2. Create `counterloop/zozo_adapter.py` using `obp.dataset.OpenBanditDataset`:
   - Load `"all"` campaign with `"random"` behavior policy ($\pi_0$) and `"bts"` candidate policy ($\pi_e$).
   - **Stationary Anchor:** Partition the Random log into **20 disjoint 68k-row splits** (and **2 disjoint 500k-row splits**) so splits never overlap. Estimate BTS value from each Random split using CounterLoop (`stationary=True` one-sample DR mode) and verify 95% CI coverage against the empirical full BTS CTR (`0.50%`, lift `+0.15%` over `0.35%` Random CTR).
   - **Real Covariate-Shift Pilot:** Split the 1.37M Random log into **two strictly disjoint halves**: $D_0$ (source) and $D_1$ (target pool). Apply an exponential tilt $q(x) = \exp(0.5 \cdot x_{\text{user\_feature}})$ to resample $D_1$, compute tilted BTS ground truth directly on $D_1$, and run CounterLoop's two-sample `T-DR` with Platt-scaled $w_{\text{drift}}(x)$ from `counterloop/diagnostics.py`. Verify truth falls in CI in $\ge 18/20$ random tilts with $|\text{error}| \le 2\text{ SE}$.

### Step 2: Implement Missing Baselines & 250-Seed Evaluation Grid (`scripts/run_full_benchmark.py`)
**Why:** Section 6 of the abstract commits to benchmarking **8 baselines across 250 seeds** (adding **unweighted DR**, **Shrinkage DRos**, and **OBP built-in DR** alongside Naive, T-IPS, T-DM, T-SNIPS, and Ungated T-DR).

**How to build:**
1. Add `estimate_dr_unweighted()` and `estimate_dros()` (Su et al., 2020 shrinkage weighting $w_{\lambda} = \frac{\lambda w}{w^2 + \lambda}$) in `counterloop/estimators.py`.
2. Write `scripts/run_full_benchmark.py` sweeping:
   - Sample scaling $N \in [10^3, 10^4, 5 \cdot 10^4, 10^5]$ (save RMSE vs $N^{-1/2}$ log-log slope).
   - Overlap deficit $\epsilon \in [0.001, 0.2]$ and policy temperature $\tau$.
   - Covariate drift $\Delta\mu_x \in [0.1\sigma, 0.5\sigma, 0.8\sigma, 1.2\sigma, 1.5\sigma]$.
   - Specification check: compare `ridge` vs `lightgbm` out-of-fold MSE and 95% empirical CI coverage.
3. Compute **Risk-Coverage AUC** (`np.trapz(wsr_curve, coverage_curve)`) comparing Calibrated Pareto Gate vs Static $0.05 N_0$ vs Ungated across all 250 seeds, saving results to `results/benchmark_summary.csv`.

### Step 3: Export Publication Plots (`scripts/generate_plots.py`)
Create 3 high-DPI plots from `results/benchmark_summary.csv` for the Finals presentation and `README.md`:
1. `risk_coverage_pareto.png`: Risk (WSR) vs Coverage curve highlighting the $\alpha = 1\%$ safety floor and $+4.6\text{ pp}$ / AUC win over static $0.05 N_0$.
2. `sign_flip_waterfall.png`: Naive ($+9.5\%$) vs T-IPS / T-SNIPS vs Two-Sample T-DR ($-2.7\%$) vs True Lift ($-2.8\%$).
3. `scaling_and_sensitivity.png`: $O(N^{-1/2})$ RMSE scaling + Marginal Sensitivity $\Gamma^*$ breakdown curves.

### Step 4: Wire CSV / OBP Upload into Streamlit Console (`app/streamlit_app.py`)
Add an optional file uploader (`Upload Bandit Log Parquet/CSV`) in the sidebar alongside the built-in synthetic drift simulator so judges at the Finals booth can upload an unseen shift log and inspect its live JSON Diagnostic Certificate in `< 5s`.

---

## 4. Target Execution Timeline to Finals

| Date | Deliverable | Owner |
| :--- | :--- | :--- |
| **Dec 01 (Today)** | Core prototype (`counterloop`), tests (11/11), calibration benchmark, Streamlit UI, GitHub repo | All Members (Done) |
| **Dec 04 – Dec 07** | `zozo_adapter.py` + `obp` install + 20 disjoint 68k splits & real tilt verification | Member B (Bandits) |
| **Dec 08 – Dec 11** | `estimate_dros()`, 250-seed full grid + Risk-Coverage AUC plots + `lightgbm` tuning | Member A (Causal) |
| **Dec 12 – Dec 14** | Real CSV log mode in Streamlit + freeze tagged release `v1.0.0` + 5-min pitch rehearsal | Member C (Systems) |
| **Dec 15 – Dec 18** | **IIT Bombay – Optiver Finals Live Demo** | Full Team |
