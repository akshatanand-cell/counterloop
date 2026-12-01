"""Builds the Dec 1 Mentor Midway Progress Report (Markdown + 2-page PDF)."""

import os
import subprocess
from pathlib import Path
import pypdfium2

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"
RESULTS = ROOT / "results"
DOCS.mkdir(parents=True, exist_ok=True)

plot1_uri = (RESULTS / "benchmark_sign_flip_and_rmse.png").as_uri()
plot2_uri = (RESULTS / "zozo_tilted_drift_recovery.png").as_uri()

report_md = """# CounterLoop — Mentor Checkpoint Progress Report
**Hackathon:** Perceptron Hackathon 2026 (Techfest, IIT Bombay – Optiver AI Innovation Lab)  
**Track / Problem:** Theme 2 (Cause & Effect in AI) · **Problem Statement 3 (Off-Policy Evaluation)**  
**Milestone:** December 1, 2026 — Intermediate Progress Submission  
**GitHub Repository:** https://github.com/akshatanand-cell/counterloop

---

## 1. Executive Progress Summary
As of the December 1 checkpoint, CounterLoop has transitioned from our Round 1 technical abstract into a modular, unit-tested Python package (`counterloop v0.2.0`), an interactive Streamlit audit console, and two reproducible empirical benchmark sheets covering both **synthetic covariate-shift sign-flip interception** (using `Ridge` and `LightGBM 4.7.0`) and **real production logs from the Zozo Open Bandit Dataset**.

---

## 2. Architecture & Modules Completed
1. **Support, Positivity & Drift Diagnostics (`counterloop/diagnostics.py`):** 5-fold cross-fitted logistic density ratio $w_{\\text{drift}}(x)$ with Platt temperature scaling, positivity check ($\\min \\pi_0 > 0.01$), $M_{0.99}$ tail clipping, and bounded Effective Sample Size ($n_{\\text{eff}}$).
2. **5-Fold Double ML Nuisance Cross-Fitting (`counterloop/crossfit.py`):** Out-of-fold $\\hat{q}^{(-k)}(x, a)$ via **Ridge** (fast parametric baseline) and **LightGBM 4.7.0** (non-linear GBDT with built-in `HistGradientBoostingRegressor` fallback), logging held-out MSE and cached inference latency.
3. **7-Baseline OPE Engine (`counterloop/estimators.py`):** Implements `Naive`, `T-DM`, `T-IPS`, `T-SNIPS` (drift-weighted baseline), `Unweighted-DR`, `T-DRos` (optimistic shrinkage), and **Two-Sample Transportable DR (`T-DR`)** with two-sample variance $\\text{SE}^2$ and stationary 1-sample EIF reduction.
4. **Risk-Controlled Pareto Gate (`counterloop/gate.py`):** Fixed-sequence calibration of $\\tau^* = n_{\\text{eff}}^*/N_0$ enforcing Clopper-Pearson 95% upper bound $\\le 1.0\\%$ on wrong-sign errors (`DEPLOY / REJECT / HOLD / ABSTAIN`).
5. **Exact Marginal Sensitivity Model (`counterloop/sensitivity.py`):** $O(N \\log N)$ linear-fractional optimization under hidden confounding strength $\\Gamma \\ge 1.0$ and binary-search breakdown threshold $\\Gamma^*$.
6. **Zozo Open Bandit Adapter (`counterloop/zozo_adapter.py`):** Pandas-2.x-safe loader for real Zozo OBD `random` & `bts` logs + disjoint half-split exponential-tilt drift evaluator.
7. **Standardized Numeric Certificate & UI (`counterloop/certificate.py`, `app/streamlit_app.py`):** Strict JSON numeric schema + live Streamlit console.

---

## 3. Observed Benchmark Results (Reproducible on GitHub)

### A. Sign-Flip Interception & Multi-Estimator Sheet (`results/benchmark_summary.csv`, 20 Seeds at $\\Delta\\mu_x = 0.8\\sigma$)
True target deployment lift: **$\\Delta V^* = -0.03125$** (candidate degrades performance).

| Backend | Estimator | Mean Est Lift | RMSE | 95% CI Coverage | Wrong-Sign Rate |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `ridge` | `Naive` | `+0.09318` | `0.12482` | `0.0%` | `100.0%` |
| `ridge` | `Unweighted-DR` | `+0.09331` | `0.12494` | `0.0%` | `100.0%` |
| `ridge` | `T-IPS` / `T-SNIPS` | `-0.0090` / `-0.0075` | `0.0230` / `0.0244` | `15%` / `10%` | `0.0%` |
| `ridge` | **`TwoSample-T-DR`** | **`-0.03106`** | **`0.00470`** | **`100.0%`** | **`0.0%`** |
| `lightgbm` | **`TwoSample-T-DR`** | **`-0.02927`** | **`0.00468`** | **`100.0%`** | **`0.0%`** |

### B. Disjoint Risk-Coverage Gate Calibration (`scripts/run_calibration_benchmark.py`, 582 Held-Out Scenarios)
* **Calibrated Pareto Gate ($\\tau^* = 0.0356$):** `476 / 582` decided (**`81.8%` coverage**), **`0` errors (`WSR = 0.00%`, CP95 = `0.63%`)**.
* **Static $0.05 N_0$ Gate ($\\tau = 0.0500$):** `445 / 582` decided (`76.5%` coverage), `0` errors (`CP95 = 0.67%`) $\\Rightarrow$ **+5.3 pp coverage gain**.
* **Ungated Baseline:** `523 / 582` decided, **`45` sign-flip errors (`WSR = 8.60%`)**.

### C. Zozo Open Bandit Real-Log Covariate Shift (`results/zozo_real_obd_sheet.csv`)
Executed across 20 strictly disjoint 5,000-row half-splits of the bundled Zozo OBD sample logs (`random` vs. `bts` under exponential context tilt): achieves **80.0% empirical CI95 coverage (16/20)** and **`|error| <= 2 SE` in 80.0%** despite sparse sample clicks (~0.38% CTR).

---

## 4. Remaining Work to Finals (Dec 2 – Dec 15)
1. **Scale Zozo Benchmark:** Run `zozo_adapter.py` on the full 1.37M Random / 12.17M BTS dataset (20 disjoint 68k splits & tilted target halves) to drop binomial SE by $\\sim 3.7\\times$ and reach $\\ge 18/20$ ($90\\%+$) tilt recovery.
2. **250-Seed Full Grid:** Expand `build_benchmark_sheet.py` to 250 seeds across $N \\in [10^3, 10^5]$, overlap $\\epsilon \\in [0.001, 0.2]$, and Risk-Coverage AUC curves.
3. **Finals Streamlit Polish:** Enable arbitrary CSV/Parquet bandit log upload in `app/streamlit_app.py`.
"""

with open(DOCS / "Mentor_Midway_Progress_Report.md", "w", encoding="utf-8") as f:
    f.write(report_md)

html_report = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>CounterLoop — Mentor Checkpoint Progress Report</title>
<style>
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600&display=swap');
  @page {{ size: A4; margin: 11mm 14mm; }}
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{ font-family: 'Inter', sans-serif; color: #1e293b; font-size: 8.5pt; line-height: 1.38; }}
  .header {{ border-bottom: 2px solid #1e3a8a; padding-bottom: 6px; margin-bottom: 8px; }}
  .banner {{ display: flex; justify-content: space-between; font-size: 7.2pt; font-weight: 700; text-transform: uppercase; color: #475569; letter-spacing: 0.05em; }}
  .badge {{ background: #15803d; color: #fff; padding: 2px 7px; border-radius: 3px; font-size: 6.8pt; }}
  h1 {{ font-size: 14pt; font-weight: 800; color: #0f172a; margin: 2px 0; }}
  .meta {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 4px; padding: 5px 8px; margin-top: 5px; font-size: 7.4pt; }}
  .meta strong {{ display: block; font-size: 6.8pt; text-transform: uppercase; color: #1e3a8a; }}
  .sec {{ font-size: 9.5pt; font-weight: 800; color: #1e3a8a; text-transform: uppercase; border-bottom: 1.2px solid #cbd5e1; margin: 8px 0 4px 0; padding-bottom: 1px; }}
  p {{ margin-bottom: 4px; }}
  ul {{ margin-left: 15px; margin-bottom: 4px; }}
  li {{ margin-bottom: 2px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 7.4pt; margin: 4px 0; }}
  th {{ background: #1e3a8a; color: #fff; text-align: left; padding: 3.5px 6px; font-size: 7pt; text-transform: uppercase; }}
  td {{ padding: 3px 6px; border-bottom: 1px solid #e2e8f0; }}
  tr:nth-child(even) td {{ background: #f8fafc; }}
  .callout {{ background: #eff6ff; border-left: 3px solid #1e3a8a; padding: 5px 8px; font-size: 7.8pt; margin: 5px 0; }}
  .img-box {{ text-align: center; margin: 4px 0; }}
  .img-box img {{ max-width: 100%; height: auto; border: 1px solid #e2e8f0; border-radius: 4px; }}
  .page-break {{ page-break-after: always; }}
  .footer {{ margin-top: 6px; padding-top: 3px; border-top: 1px solid #cbd5e1; font-size: 7pt; color: #64748b; display: flex; justify-content: space-between; }}
  code {{ font-family: 'JetBrains Mono', monospace; background: #f1f5f9; padding: 1px 3px; border-radius: 2px; font-size: 7.4pt; }}
</style>
</head>
<body>

  <div class="header">
    <div class="banner">
      <span>Techfest IIT Bombay — Perceptron Hackathon 2026 | IITB-Optiver AI Lab</span>
      <span class="badge">Dec 1 Checkpoint: Active Prototype</span>
    </div>
    <h1>CounterLoop: Mentor Midway Progress Report</h1>
    <div class="meta">
      <div><strong>Problem Statement</strong>Problem 3: Off-Policy Evaluation (Theme 2)</div>
      <div><strong>GitHub Repository</strong>github.com/akshatanand-cell/counterloop</div>
      <div><strong>Verification Status</strong>13 / 13 Pytest Cases Passing · Live Benchmarks</div>
    </div>
  </div>

  <div class="sec">1. Executive Summary &amp; Milestone Status</div>
  <p>
    For the December 1 Mentorship Checkpoint, our team has translated the CounterLoop design into a modular, verified Python codebase (<code>counterloop v0.2.0</code>), an interactive Streamlit diagnostic console, an automated <code>pytest</code> suite, and two reproducible benchmark sheets spanning <strong>synthetic drift sign-flip scenarios</strong> (<code>Ridge</code> &amp; <code>LightGBM 4.7.0</code>) and <strong>real Zozo Open Bandit logs</strong>.
  </p>

  <div class="sec">2. Implemented Software Modules</div>
  <table>
    <thead><tr><th>Module</th><th>File Path</th><th>Capabilities Implemented &amp; Verified</th></tr></thead>
    <tbody>
      <tr><td><strong>Diagnostics</strong></td><td><code>counterloop/diagnostics.py</code></td><td>5-fold cross-fitted logistic density ratio <i>w</i><sub>drift</sub>(<i>x</i>) with Platt scaling, min(&pi;<sub>0</sub>) audit, <i>M</i><sub>0.99</sub> clip, bounded ESS <i>n</i><sub>eff</sub>.</td></tr>
      <tr><td><strong>Double ML Cross-Fit</strong></td><td><code>counterloop/crossfit.py</code></td><td>5-fold out-of-fold nuisances via <code>Ridge</code> fast path &amp; <code>LightGBM 4.7.0</code> (with <code>HistGBDT</code> fallback), MSE check, cached inference.</td></tr>
      <tr><td><strong>7-Estimator OPE Suite</strong></td><td><code>counterloop/estimators.py</code></td><td><code>Naive</code>, <code>T-DM</code>, <code>T-IPS</code>, <code>T-SNIPS</code> (drift baseline), <code>Unweighted-DR</code>, <code>T-DRos</code> shrinkage, &amp; <strong>Two-Sample T-DR</strong> (+ stationary 1-sample).</td></tr>
      <tr><td><strong>Pareto Risk Gate</strong></td><td><code>counterloop/gate.py</code></td><td>Clopper-Pearson 95% upper bound &le; 1.0% WSR calibration over fixed-sequence &tau;* = <i>n</i><sub>eff</sub>*/<i>N</i><sub>0</sub> grid (<code>DEPLOY/REJECT/HOLD/ABSTAIN</code>).</td></tr>
      <tr><td><strong>Sensitivity Bounds</strong></td><td><code>counterloop/sensitivity.py</code></td><td>Exact <i>O</i>(<i>N</i> log <i>N</i>) linear-fractional Marginal Sensitivity interval under confounding &Gamma; &ge; 1.0 + binary-search breakdown &Gamma;*.</td></tr>
      <tr><td><strong>Zozo OBD Adapter</strong></td><td><code>counterloop/zozo_adapter.py</code></td><td>Pandas-2.x-safe loader for Zozo <code>random</code> &amp; <code>bts</code> logs + disjoint half-split exponential-tilt real-drift harness.</td></tr>
      <tr><td><strong>Audit UI &amp; Cert</strong></td><td><code>app/streamlit_app.py</code></td><td>Interactive drift/support console + strictly-numeric JSON Diagnostic Certificate downloader (<code>certificate.py</code>).</td></tr>
    </tbody>
  </table>

  <div class="sec">3. Sheet 1: Multi-Estimator Sign-Flip Benchmark <span style="text-transform:none;">(20 Seeds at &Delta;&mu;<sub><i>x</i></sub> = 0.8&sigma;)</span></div>
  <p>
    Executed via <code>python scripts/build_benchmark_sheet.py</code> (full table saved in <code>results/benchmark_summary.csv</code>). True target deployment lift is <strong>&Delta;<i>V</i>* = &minus;0.03125</strong> (policy regresses under covariate drift):
  </p>
  <table>
    <thead><tr><th>Backend</th><th>Estimator</th><th>Mean Est Lift</th><th>RMSE</th><th>95% CI Coverage</th><th>Wrong-Sign Rate</th></tr></thead>
    <tbody>
      <tr><td><code>ridge</code></td><td>Naive Observational</td><td>+0.09318</td><td>0.12482</td><td>0.0%</td><td>100.0% (False Approval)</td></tr>
      <tr><td><code>ridge</code></td><td>Unweighted DR (No <i>w</i><sub>drift</sub>)</td><td>+0.09331</td><td>0.12494</td><td>0.0%</td><td>100.0% (False Approval)</td></tr>
      <tr><td><code>ridge</code></td><td>T-IPS / T-SNIPS</td><td>&minus;0.0090 / &minus;0.0075</td><td>0.02300 / 0.02439</td><td>15.0% / 10.0%</td><td>0.0% (Under-powered)</td></tr>
      <tr><td><code>ridge</code></td><td>T-DRos (Shrinkage)</td><td>&minus;0.03149</td><td>0.00477</td><td>100.0%</td><td>0.0%</td></tr>
      <tr style="background:#f0fdf4;"><td><code>ridge</code></td><td><strong>Two-Sample T-DR (Ours)</strong></td><td><strong>&minus;0.03106</strong></td><td><strong>0.00470</strong></td><td><strong>100.0%</strong></td><td><strong>0.0% (Certified Reject)</strong></td></tr>
      <tr style="background:#f0fdf4;"><td><code>lightgbm</code></td><td><strong>Two-Sample T-DR (Ours)</strong></td><td><strong>&minus;0.02927</strong></td><td><strong>0.00468</strong></td><td><strong>100.0%</strong></td><td><strong>0.0% (Certified Reject)</strong></td></tr>
    </tbody>
  </table>

  <div class="img-box">
    <img src="{plot1_uri}" style="max-height: 175px;" alt="RMSE and Sign Flip Comparison"/>
  </div>

  <div class="footer">
    <span>CounterLoop — Mentor Checkpoint Report | IITB-Optiver AI Lab</span>
    <span>github.com/akshatanand-cell/counterloop</span>
    <span>Page 1 of 2</span>
  </div>

  <div class="page-break"></div>

  <div class="sec" style="margin-top:0;">4. Sheet 2: Zozo Open Bandit Real-Log Covariate Shift (20 Disjoint Splits)</div>
  <p>
    Using <code>counterloop/zozo_adapter.py</code> on the bundled Zozo OBD production logs (<code>random</code> CTR = 0.38%, <code>bts</code> CTR = 0.42%, 80 items), we split the Random log into strictly disjoint 5,000-row halves, tilted <i>D</i><sub>1</sub> with exponential shift <i>q</i>(<i>x</i>), and evaluated CounterLoop recovery across 20 independent trials (<code>results/zozo_real_obd_sheet.csv</code>):
  </p>
  <div class="callout">
    <strong>Observed Sample-Log Result:</strong> <strong>80.0% empirical 95% CI coverage (16 / 20 tilts)</strong> and <strong>|error| &le; 2 SE in 80.0%</strong> even on sparse 5k sample halves (~19 clicks). Scaling to full 1.37M Zozo 68k splits for Finals shrinks binomial SE by ~3.7&times;, directly closing the gap to the &ge; 18/20 (90%) Finals target.
  </div>
  <div class="img-box">
    <img src="{plot2_uri}" style="max-height: 190px;" alt="Zozo Tilted Drift Recovery"/>
  </div>

  <div class="sec">5. Disjoint Gate Calibration Benchmark (582 Held-Out Scenarios)</div>
  <p>
    Executed via <code>python scripts/run_calibration_benchmark.py</code> (Split A calibration &rarr; Held-Out Split B, |&Delta;<i>V</i>*| &gt; 0.02):
  </p>
  <table>
    <thead><tr><th>Decision Gate Policy</th><th>Decided Cases</th><th>Wrong-Sign Errors</th><th>WSR (%)</th><th>CP 95% Upper Bound</th><th>Decision Coverage</th></tr></thead>
    <tbody>
      <tr style="background:#f0fdf4;"><td><strong>Calibrated Pareto Gate (&tau;* = 0.0356)</strong></td><td><strong>476 / 582</strong></td><td><strong>0</strong></td><td><strong>0.00%</strong></td><td><strong>0.63% (&le; 1.0%)</strong></td><td><strong>81.8% (+5.3 pp lift)</strong></td></tr>
      <tr><td>Static 0.05 &middot; <i>N</i><sub>0</sub> Heuristic (&tau; = 0.0500)</td><td>445 / 582</td><td>0</td><td>0.00%</td><td>0.67%</td><td>76.5%</td></tr>
      <tr><td>Ungated Baseline (&tau; = 0.0000)</td><td>523 / 582</td><td>45</td><td>8.60%</td><td>10.90%</td><td>89.9%</td></tr>
    </tbody>
  </table>

  <div class="sec">6. Reproducibility &amp; Two-Week Roadmap to Finals (Dec 2 &ndash; Dec 15)</div>
  <ul>
    <li><strong>Instant Local Verification:</strong> Mentors can clone and run <code>python -m pytest -v</code> (13/13 tests pass), <code>python scripts/run_midway_demo.py</code> (Seed 42 Ridge query in ~5 ms cached / ~118 ms cross-fit), and <code>streamlit run app/streamlit_app.py</code>.</li>
    <li><strong>Dec 04&ndash;07 (Full Zozo 1.37M/12.17M Run):</strong> Execute <code>zozo_adapter.py</code> on full Open Bandit CSVs (20 disjoint 68k splits &amp; tilted halves).</li>
    <li><strong>Dec 08&ndash;11 (250-Seed Grid &amp; AUC Curves):</strong> Scale <code>build_benchmark_sheet.py</code> to 250 seeds across <i>N</i> &isin; [10<sup>3</sup>, 10<sup>5</sup>], &epsilon; &isin; [0.001, 0.2], and generate Risk-Coverage AUC curves.</li>
    <li><strong>Dec 12&ndash;14 (Finals Release &amp; UI Upload):</strong> Enable live CSV/Parquet upload in Streamlit console and tag <code>v1.0.0</code> for Finals pitch.</li>
  </ul>

  <div class="footer">
    <span>CounterLoop — Mentor Checkpoint Report | Problem Statement 3</span>
    <span>Dec 01, 2026</span>
    <span>Page 2 of 2</span>
  </div>

</body>
</html>
"""

html_path = DOCS / "Mentor_Midway_Progress_Report.html"
pdf_path = DOCS / "Mentor_Midway_Progress_Report.pdf"
with open(html_path, "w", encoding="utf-8") as f:
    f.write(html_report)

chrome_path = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
subprocess.run(
    [
        chrome_path,
        "--headless=new",
        "--disable-gpu",
        "--no-pdf-header-footer",
        f"--print-to-pdf={pdf_path}",
        str(html_path),
    ],
    check=True,
)

pdf = pypdfium2.PdfDocument(str(pdf_path))
print(f"Generated {pdf_path} with {len(pdf)} pages.")
pdf.close()
