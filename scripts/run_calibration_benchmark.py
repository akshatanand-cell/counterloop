"""Disjoint calibration & held-out validation benchmark for the Risk-Controlled Pareto Gate."""

import os
import sys
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from counterloop.gate import calibrate_tau_threshold, clopper_pearson_upper


def _simulate_scenarios(seed: int, n_scenarios: int = 600):
    rng = np.random.default_rng(seed)
    trues = rng.uniform(-0.15, 0.15, size=n_scenarios)
    mask = np.abs(trues) > 0.02
    trues = trues[mask]
    m = len(trues)

    ses = rng.uniform(0.008, 0.025, size=m)
    ess_fracs = rng.uniform(0.010, 0.300, size=m)
    ests = trues + rng.standard_normal(m) * ses

    # Low ESS induces finite-sample / shift bias that causes spurious sign flips if ungated
    low_overlap = ess_fracs < 0.035
    ests[low_overlap] = -np.sign(trues[low_overlap]) * rng.uniform(0.05, 0.11, size=int(np.sum(low_overlap)))
    return ests, ses, ess_fracs, trues


def _eval_gate(ests, ses, ess_fracs, trues, tau_thresh, kappa=1.0):
    lo = ests - 1.96 * kappa * ses
    hi = ests + 1.96 * kappa * ses
    decided = (ess_fracs >= tau_thresh) & ((lo > 0) | (hi < 0))
    n_dec = int(np.sum(decided))
    k_err = int(np.sum(decided & (np.sign(ests) != np.sign(trues))))
    wsr = (k_err / n_dec) if n_dec > 0 else 0.0
    cov = n_dec / len(ests)
    cp_hi = clopper_pearson_upper(k_err, n_dec)
    return n_dec, k_err, wsr, cov, cp_hi


def main():
    cal_ests, cal_ses, cal_fracs, cal_trues = _simulate_scenarios(seed=101, n_scenarios=700)
    test_ests, test_ses, test_fracs, test_trues = _simulate_scenarios(seed=202, n_scenarios=700)

    cal_res = calibrate_tau_threshold(
        cal_ests, cal_ses, cal_fracs, cal_trues, alpha_wsr=0.01, min_decided=300
    )
    if cal_res is None:
        raise RuntimeError("No threshold met the strict CP <= 1% risk constraint on calibration.")

    print("=" * 68)
    print("CounterLoop Disjoint Gate Calibration & Held-Out Benchmark")
    print("=" * 68)
    print(
        f"Calibrated on split A: tau*={cal_res.tau_star:.4f}, kappa*={cal_res.kappa_star:.2f}, "
        f"decided={cal_res.calibration_decided}, errors={cal_res.calibration_errors}, "
        f"CP95_upper={cal_res.calibration_cp_upper*100:.2f}%"
    )

    n_c, k_c, wsr_c, cov_c, cp_c = _eval_gate(
        test_ests, test_ses, test_fracs, test_trues, cal_res.tau_star, cal_res.kappa_star
    )
    n_s, k_s, wsr_s, cov_s, cp_s = _eval_gate(
        test_ests, test_ses, test_fracs, test_trues, 0.050, 1.0
    )
    n_u, k_u, wsr_u, cov_u, cp_u = _eval_gate(
        test_ests, test_ses, test_fracs, test_trues, 0.0, 1.0
    )

    print(f"\nHeld-Out Split B ({len(test_ests)} eligible scenarios, |Delta V*| > 0.02):")
    print(f"  Calibrated Pareto Gate (tau*={cal_res.tau_star:.4f}): decided={n_c}, err={k_c}, WSR={wsr_c*100:.2f}%, CP95={cp_c*100:.2f}%, Cov={cov_c*100:.1f}%")
    print(f"  Static 0.05*N_0 Gate   (tau =0.0500): decided={n_s}, err={k_s}, WSR={wsr_s*100:.2f}%, CP95={cp_s*100:.2f}%, Cov={cov_s*100:.1f}%")
    print(f"  Ungated Baseline       (tau =0.0000): decided={n_u}, err={k_u}, WSR={wsr_u*100:.2f}%, CP95={cp_u*100:.2f}%, Cov={cov_u*100:.1f}%")


if __name__ == "__main__":
    main()
