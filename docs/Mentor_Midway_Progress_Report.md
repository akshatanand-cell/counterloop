# CounterLoop — Mentor Checkpoint Progress Report
**Hackathon:** Perceptron Hackathon 2026 (Techfest, IIT Bombay – Optiver AI Innovation Lab)  
**Track / Problem:** Theme 2 (Cause & Effect in AI) · **Problem Statement 3 (Off-Policy Evaluation)**  
**Milestone:** December 1, 2026 — Intermediate Progress Submission  
**GitHub Repository:** https://github.com/akshatanand-cell/counterloop

---

## 1. Executive Progress Summary
As of the December 1 checkpoint, CounterLoop has transitioned from our Round 1 technical abstract into a modular, unit-tested Python package (`counterloop v0.2.0`), an interactive Streamlit audit console, and two reproducible empirical benchmark sheets covering both **synthetic covariate-shift sign-flip interception** (using `Ridge` and `LightGBM 4.7.0`) and **real production logs from the Zozo Open Bandit Dataset**.

---

## 2. Architecture & Modules Completed
1. **Support, Positivity & Drift Diagnostics (`counterloop/diagnostics.py`):** 5-fold cross-fitted logistic density ratio $w_{\text{drift}}(x)$ with Platt temperature scaling, positivity check ($\min \pi_0 > 0.01$), $M_{0.99}$ tail clipping, and bounded Effective Sample Size ($n_{\text{eff}}$).
2. **5-Fold Double ML Nuisance Cross-Fitting (`counterloop/crossfit.py`):** Out-of-fold $\hat{q}^{(-k)}(x, a)$ via **Ridge** (fast parametric baseline) and **LightGBM 4.7.0** (non-linear GBDT with built-in `HistGradientBoostingRegressor` fallback), logging held-out MSE and cached inference latency.
3. **7-Baseline OPE Engine (`counterloop/estimators.py`):** Implements `Naive`, `T-DM`, `T-IPS`, `T-SNIPS` (drift-weighted baseline), `Unweighted-DR`, `T-DRos` (optimistic shrinkage), and **Two-Sample Transportable DR (`T-DR`)** with two-sample variance $\text{SE}^2$ and stationary 1-sample EIF reduction.
4. **Risk-Controlled Pareto Gate (`counterloop/gate.py`):** Fixed-sequence calibration of $\tau^* = n_{\text{eff}}^*/N_0$ enforcing Clopper-Pearson 95% upper bound $\le 1.0\%$ on wrong-sign errors (`DEPLOY / REJECT / HOLD / ABSTAIN`).
5. **Exact Marginal Sensitivity Model (`counterloop/sensitivity.py`):** $O(N \log N)$ linear-fractional optimization under hidden confounding strength $\Gamma \ge 1.0$ and binary-search breakdown threshold $\Gamma^*$.
6. **Zozo Open Bandit Adapter (`counterloop/zozo_adapter.py`):** Pandas-2.x-safe loader for real Zozo OBD `random` & `bts` logs + disjoint half-split exponential-tilt drift evaluator.
7. **Standardized Numeric Certificate & UI (`counterloop/certificate.py`, `app/streamlit_app.py`):** Strict JSON numeric schema + live Streamlit console.

---

## 3. Observed Benchmark Results (Reproducible on GitHub)

### A. Sign-Flip Interception & Multi-Estimator Sheet (`results/benchmark_summary.csv`, 20 Seeds at $\Delta\mu_x = 0.8\sigma$)
True target deployment lift: **$\Delta V^* = -0.03125$** (candidate degrades performance).

| Backend | Estimator | Mean Est Lift | RMSE | 95% CI Coverage | Wrong-Sign Rate |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `ridge` | `Naive` | `+0.09318` | `0.12482` | `0.0%` | `100.0%` |
| `ridge` | `Unweighted-DR` | `+0.09331` | `0.12494` | `0.0%` | `100.0%` |
| `ridge` | `T-IPS` / `T-SNIPS` | `-0.0090` / `-0.0075` | `0.0230` / `0.0244` | `15%` / `10%` | `0.0%` |
| `ridge` | **`TwoSample-T-DR`** | **`-0.03106`** | **`0.00470`** | **`100.0%`** | **`0.0%`** |
| `lightgbm` | **`TwoSample-T-DR`** | **`-0.02927`** | **`0.00468`** | **`100.0%`** | **`0.0%`** |

### B. Disjoint Risk-Coverage Gate Calibration (`scripts/run_calibration_benchmark.py`, 582 Held-Out Scenarios)
* **Calibrated Pareto Gate ($\tau^* = 0.0356$):** `476 / 582` decided (**`81.8%` coverage**), **`0` errors (`WSR = 0.00%`, CP95 = `0.63%`)**.
* **Static $0.05 N_0$ Gate ($\tau = 0.0500$):** `445 / 582` decided (`76.5%` coverage), `0` errors (`CP95 = 0.67%`) $\Rightarrow$ **+5.3 pp coverage gain**.
* **Ungated Baseline:** `523 / 582` decided, **`45` sign-flip errors (`WSR = 8.60%`)**.

### C. Zozo Open Bandit Real-Log Covariate Shift (`results/zozo_real_obd_sheet.csv`)
Executed across 20 strictly disjoint 5,000-row half-splits of the bundled Zozo OBD sample logs (`random` vs. `bts` under exponential context tilt): achieves **80.0% empirical CI95 coverage (16/20)** and **`|error| <= 2 SE` in 80.0%** despite sparse sample clicks (~0.38% CTR).

---

## 4. Remaining Work to Finals (Dec 2 – Dec 15)
1. **Scale Zozo Benchmark:** Run `zozo_adapter.py` on the full 1.37M Random / 12.17M BTS dataset (20 disjoint 68k splits & tilted target halves) to drop binomial SE by $\sim 3.7\times$ and reach $\ge 18/20$ ($90\%+$) tilt recovery.
2. **250-Seed Full Grid:** Expand `build_benchmark_sheet.py` to 250 seeds across $N \in [10^3, 10^5]$, overlap $\epsilon \in [0.001, 0.2]$, and Risk-Coverage AUC curves.
3. **Finals Streamlit Polish:** Enable arbitrary CSV/Parquet bandit log upload in `app/streamlit_app.py`.
