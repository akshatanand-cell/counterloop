# CounterLoop: Audited Off-Policy Evaluation with Drift & Support Diagnostics

> **Perceptron Hackathon 2026 (Techfest, IIT Bombay – Optiver AI Innovation Lab)**  
> **Theme 2:** Cause & Effect in AI Decisions | **Problem Statement 3:** *"Did the Policy Actually Work, or Did It Just Look Like It Did?"*  
> **Status:** Midway Checkpoint Prototype (`v0.2.0` — Core Causal Engine, Calibration Gate, Sensitivity Bounds, Tests & Streamlit UI Ready)

CounterLoop is an **auditable Off-Policy Evaluation (OPE) pipeline** that estimates counterfactual deployment lift $\Delta V = V_1(\pi_e) - V_1(\pi_0)$ from logged bandit interactions under **covariate shift ($P_1(x) \neq P_0(x)$)** and **low propensity overlap**, governed by a Clopper-Pearson risk-controlled **Abstention Gate** and **Marginal Sensitivity** confounding bounds.

📄 **Round 1 Technical Submission:** [CounterLoop_Problem3_Submission.pdf](docs/CounterLoop_Problem3_Submission.pdf) | [Abstract Markdown](docs/CounterLoop_Problem3_Abstract.md)  
📑 **Mentor Checkpoint Report (PDF):** [Mentor_Midway_Progress_Report.pdf](docs/Mentor_Midway_Progress_Report.pdf) | [Markdown Report](docs/Mentor_Midway_Progress_Report.md)  
🧭 **Dec 1 Midway Checkpoint & Build Guide:** [MIDWAY_CHECKPOINT.md](MIDWAY_CHECKPOINT.md)  
📊 **Reproducible Benchmark Sheets:** [Sheet 1: Multi-Estimator Drift CSV](results/benchmark_summary.csv) | [Sheet 2: Zozo OBD Real-Drift CSV](results/zozo_real_obd_sheet.csv)

---

## Why CounterLoop?

Naive policy comparisons fail in production because historical rewards conflate true policy lift with user/context distribution drift, while standard Inverse Propensity Scoring (IPS) explodes when candidate policies venture into poorly logged regions. Instead of blindly forcing a noisy point estimate, CounterLoop audits support first and only issues `DEPLOY` / `REJECT` decisions when empirical safety bounds hold.

```
Logged Source D0 ~ (P0, pi0) ──┐
                               ├──► Stage 1 & 2: Platt Density Ratio w_drift(x), Clipping M_0.99 & ESS Audit
Target Contexts D1 ~ P1 ───────┘         │
                                         ├──► min(pi0) <= 0.01 OR n_eff < tau* * N0  ──► ABSTAIN (INCONCLUSIVE)
                                         ▼
                               Stage 3: 5-Fold Cross-Fitted Double ML (Ridge fast path + GBDT)
                                         │
                                         ▼
                               Two-Sample Transportable DR (T-DR) + Two-Sample SE^2
                                         │
                                         ▼
                               Stage 4: Risk-Controlled Gate + Exact O(N log N) MSM Bounds ──► JSON Certificate
```

---

## Key Mathematical Components Implemented

1. **Cross-Fitted Platt Density Ratio & Support Diagnostics (`counterloop/diagnostics.py`)**
   - Estimates covariate shift weights $w_{\text{drift}}(x) = P_1(x)/P_0(x)$ via 5-fold out-of-fold logistic classification with **Platt temperature scaling** to prevent overconfident tail weights.
   - Computes combined weights $\tilde{w}_i = w_{\text{drift}}(x_i) \cdot \frac{\pi_e(a_i|x_i)}{\pi_0(a_i|x_i)}$, clips tails at $M_{0.99}$, and evaluates Effective Sample Size $n_{\text{eff}} = (\sum \tilde{w}_i)^2 / \sum \tilde{w}_i^2$.
2. **5-Fold Cross-Fitting / Double ML (`counterloop/crossfit.py`)**
   - Fits out-of-fold reward nuisances $\hat{q}^{(-k)}(x, a)$ via **Ridge** (fast parametric path) or **GBDT** (`LGBMRegressor` if installed, `HistGradientBoostingRegressor` built-in fallback), logging held-out MSE and caching fold ensembles for sub-150ms inference queries.
3. **Two-Sample Transportable Doubly Robust Estimator (`counterloop/estimators.py`)**
   - Adapted from Uehara et al. (2020) alongside **Naive**, **T-DM**, **T-IPS**, and **T-SNIPS** (using drift-weighted baseline subtraction):
   $$\Delta \hat{V}_{\text{T-DR}} = \frac{1}{N_1}\sum_{j \in D_1} \Delta \hat{q}(x_j) + \frac{1}{N_0}\sum_{i \in D_0} w_{\text{drift}}(x_i)(w_i - 1)\big(r_i - \hat{q}(x_i, a_i)\big)$$
   $$\text{SE}^2 = \frac{\text{Var}_{D_1}(\Delta \hat{q}(x_j))}{N_1} + \frac{\text{Var}_{D_0}\big(w_{\text{drift}}(x_i)(w_i - 1)(r_i - \hat{q}(x_i, a_i))\big)}{N_0}$$
   - Includes `stationary=True` one-sample EIF mode when $P_1 = P_0$.
4. **Clopper-Pearson Risk-Controlled Gate (`counterloop/gate.py`)**
   - Tunes threshold fraction $\tau^* = n_{\text{eff}}^* / N_0$ via fixed-sequence testing on a calibration split so the Clopper-Pearson 95% upper bound on Wrong-Sign Rate (WSR) satisfies $\le 1.0\%$, then validates on held-out scenarios.
5. **Exact Marginal Sensitivity Model Bounds (`counterloop/sensitivity.py`)**
   - Computes worst-case/best-case policy lift bounds under hidden confounding / reward shift factor $\Gamma = e^\gamma \ge 1.0$ via exact $O(N \log N)$ linear-fractional extrema and binary-searches the breakdown threshold $\Gamma^*$.
6. **Standardized JSON Diagnostic Certificate (`counterloop/certificate.py`)**
   - Emits machine-readable numeric audit certificates ready for downstream CI/CD deployment gates.

---

## Verified Midway Prototype Results

All metrics below come directly from running the current repository scripts and `pytest` suite:

### 1. Reproducible Sign-Flip Interception (`python scripts/run_midway_demo.py`)
Environment: $N_0 = 10,000$, $N_1 = 5,000$, covariate shift $\Delta\mu_x = 0.8\sigma$, seed $42$.  
True deployment lift on target distribution $P_1$: **$\Delta V^* = -0.0280$** (the candidate policy actually degrades deployment performance).

| Estimator / Mode | Estimated Lift | 95% Wald CI | Runtime / Latency | Verdict |
| :--- | :---: | :---: | :---: | :--- |
| **Naive Source Contrast** | `+0.0952` | `[+0.0901, +0.1004]` | — | **Spurious Positive (Would Deploy Broken Policy)** |
| **T-IPS** | `-0.0046` | `[-0.0140, +0.0049]` | — | Spans 0 (Inconclusive) |
| **T-SNIPS** | `-0.0024` | `[-0.0118, +0.0070]` | — | Spans 0 (Inconclusive) |
| **Two-Sample T-DR (`ridge`)** | **`-0.0268`** | **`[-0.0352, -0.0184]`** | `118.3 ms` fit / `5.34 ms` cached | **Certified `WORSE (-)` $\rightarrow$ `REJECT`** |
| **Two-Sample T-DR (`hist_gbdt`)** | **`-0.0255`** | **`[-0.0341, -0.0170]`** | `7023.6 ms` fit / `142.94 ms` cached | **Certified `WORSE (-)` $\rightarrow$ `REJECT`** |

### 2. Disjoint Gate Calibration Benchmark (`python scripts/run_calibration_benchmark.py`)
Calibrated on Split A ($\tau^* = 0.0356$, $\kappa^* = 1.00$, 481 decided, 0 errors, CP95 upper $= 0.62\% \le 1.0\%$) and evaluated on **Held-Out Split B** ($582$ eligible scenarios with $|\Delta V^*| > 0.02$):

| Policy Gate | Decided Cases | Wrong-Sign Errors | Wrong-Sign Rate (WSR) | CP 95% Upper | Coverage |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Calibrated Pareto Gate ($\tau^* = 0.0356$)** | `476 / 582` | **`0`** | **`0.00%`** | **`0.63%`** | **`81.8%`** |
| **Static $0.05 \cdot N_0$ Gate** | `445 / 582` | `0` | `0.00%` | `0.67%` | `76.5%` |
| **Ungated Baseline ($\tau = 0$)** | `523 / 582` | `45` | `8.60%` | `10.90%` | `89.9%` |

$\Rightarrow$ **+5.3 pp higher decision coverage** than the static $0.05 N_0$ heuristic while strictly satisfying the $\le 1.0\%$ risk bound and eliminating all 45 ungated sign-flip errors.

### 3. Priority-1 Multi-Estimator Sheet & Zozo Open Bandit Drift (`python scripts/build_benchmark_sheet.py`)
* **Synthetic Drift Sweep (20 seeds at $\Delta\mu_x = 0.8\sigma$, $\Delta V^* = -0.03125$, `results/benchmark_summary.csv`):**
  * `Naive` (`ridge`): `+0.09318` (RMSE `0.12482`, **100% Wrong-Sign Rate**)
  * `Unweighted-DR` (`ridge`): `+0.09331` (RMSE `0.12494`, **100% Wrong-Sign Rate**)
  * **`TwoSample-T-DR` (`ridge`)**: **`-0.03106`** (RMSE **`0.00470`**, **100% CI95 coverage**, **0% Wrong-Sign Rate**)
  * **`TwoSample-T-DR` (`lightgbm 4.7.0`)**: **`-0.02927`** (RMSE **`0.00468`**, **100% CI95 coverage**, **0% Wrong-Sign Rate**)
* **Zozo Open Bandit Real-Log Tilted Shift (`results/zozo_real_obd_sheet.csv`):** 20 strictly disjoint 5,000-row half-splits achieve **80.0% (16/20) empirical CI95 coverage** on sparse bundled sample clicks (~0.38% CTR).

![RMSE and Sign-Flip Interception](results/benchmark_sign_flip_and_rmse.png)
![Zozo Real-Log Covariate Shift Recovery](results/zozo_tilted_drift_recovery.png)

---

## Repository Structure

```text
counterloop/
├── README.md
├── MIDWAY_CHECKPOINT.md               # What is built + exact step-by-step Finals build guide
├── pyproject.toml                     # Package configuration & optional dependencies
├── requirements.txt                   # Core Python requirements
├── docs/
│   ├── CounterLoop_Problem3_Submission.pdf
│   └── CounterLoop_Problem3_Abstract.md
├── counterloop/
│   ├── __init__.py
│   ├── diagnostics.py                 # Platt-scaled logistic density ratio, clipping M_0.99, ESS
│   ├── crossfit.py                    # 5-fold DML nuisance cross-fitting (Ridge & GBDT)
│   ├── estimators.py                  # Naive, T-DM, T-IPS, T-SNIPS, Two-Sample T-DR & SE^2
│   ├── gate.py                        # Clopper-Pearson upper bound, fixed-sequence tau* gate
│   ├── sensitivity.py                 # Exact O(N log N) Marginal Sensitivity Model & Gamma*
│   ├── certificate.py                 # Standardized strictly-numeric JSON diagnostic schema
│   └── benchmarks.py                  # Synthetic sign-flip dataset & end-to-end pipeline runner
├── scripts/
│   ├── run_midway_demo.py             # Reproduces sign-flip audit, latency/RAM & JSON cert
│   └── run_calibration_benchmark.py   # Reproduces Split A calibration & Split B evaluation
├── app/
│   └── streamlit_app.py               # Interactive diagnostic console & JSON downloader
└── tests/                             # 11 pytest unit & integration tests (all passing)
```

---

## Quickstart

### 1. Setup Environment
```bash
git clone https://github.com/akshatanand-cell/counterloop.git
cd counterloop
pip install -r requirements.txt
```
*(Optional for Finals datasets & LightGBM speedups: `pip install lightgbm obp`)*

### 2. Run Unit & Integration Tests
```bash
python -m pytest -v
```
All **11 tests** verify two-sample T-DR unbiasedness, stationary one-sample equivalence, T-SNIPS drift-weighted baseline subtraction, Platt density ratios, Clopper-Pearson monotonicity, exact MSM interval widening, and strict JSON certificate schema compliance.

### 3. Run the Midway Prototype CLI & Calibration Benchmark
```bash
python scripts/run_midway_demo.py
python scripts/run_calibration_benchmark.py
```

### 4. Launch the Interactive Audit Console
```bash
streamlit run app/streamlit_app.py
```
