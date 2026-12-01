"""Pandas-2.x-safe Zozo Open Bandit Dataset (OBD) loader and real-drift benchmark."""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from counterloop.diagnostics import estimate_density_ratio_platt, compute_support_and_ess
from counterloop.crossfit import cross_fit_nuisances
from counterloop.estimators import (
    estimate_naive_contrast,
    estimate_t_dr,
    estimate_t_snips,
    estimate_dr_unweighted,
)
from counterloop.gate import evaluate_decision_gate


@dataclass
class ZozoLogs:
    """Loaded Zozo Open Bandit feedback arrays."""

    X: np.ndarray
    A: np.ndarray
    R: np.ndarray
    pi_0: np.ndarray
    n_actions: int
    empirical_ctr: float
    source_name: str


def _resolve_obd_csv_path(behavior_policy: str, campaign: str, data_path: Optional[Path] = None) -> Path:
    if data_path is not None:
        candidate = Path(data_path) / behavior_policy / campaign / f"{campaign}.csv"
        if candidate.exists():
            return candidate
        raise FileNotFoundError(f"OBD CSV not found at {candidate}")

    import obp
    obp_root = Path(obp.__file__).parent / "dataset" / "obd"
    candidate = obp_root / behavior_policy / campaign / f"{campaign}.csv"
    if not candidate.exists():
        raise FileNotFoundError(f"Bundled OBP sample CSV not found at {candidate}")
    return candidate


def load_zozo_campaign(
    behavior_policy: str = "random",
    campaign: str = "all",
    data_path: Optional[Path] = None,
    n_actions_cap: int = 80,
) -> ZozoLogs:
    """Load real Zozo Open Bandit Dataset CSV directly (pandas 2.x safe)."""
    csv_path = _resolve_obd_csv_path(behavior_policy, campaign, data_path=data_path)
    df = pd.read_csv(csv_path)

    # Encode categorical user_feature_* cleanly into deterministic numeric design matrix
    user_cols = [c for c in df.columns if c.startswith("user_feature_")]
    X_cat = pd.get_dummies(df[user_cols].astype(str), drop_first=False, dtype=float)
    # Append position indicator + summary affinity features to keep dimension compact & numeric
    aff_cols = [c for c in df.columns if c.startswith("user-item_affinity_")]
    pos_vals = pd.get_dummies(df["position"].astype(str), prefix="pos", dtype=float)
    aff_mean = df[aff_cols].mean(axis=1).to_numpy(dtype=float).reshape(-1, 1) if aff_cols else np.zeros((len(df), 1))
    aff_max = df[aff_cols].max(axis=1).to_numpy(dtype=float).reshape(-1, 1) if aff_cols else np.zeros((len(df), 1))

    X = np.hstack([X_cat.to_numpy(dtype=float), pos_vals.to_numpy(dtype=float), aff_mean, aff_max])
    A = df["item_id"].to_numpy(dtype=int)
    R = df["click"].to_numpy(dtype=float)
    pi_0 = df["propensity_score"].to_numpy(dtype=float)

    n_actions = int(max(n_actions_cap, np.max(A) + 1))
    return ZozoLogs(
        X=X,
        A=A,
        R=R,
        pi_0=pi_0,
        n_actions=n_actions,
        empirical_ctr=float(np.mean(R)),
        source_name=f"zozo_{behavior_policy}_{campaign}",
    )


def fit_candidate_bts_policy(bts_logs: ZozoLogs, smoothing: float = 1.0) -> np.ndarray:
    """Compute empirical action distribution pi_e(a) from Bernoulli TS logs with Laplace smoothing."""
    counts = np.bincount(bts_logs.A, minlength=bts_logs.n_actions).astype(float) + smoothing
    return counts / np.sum(counts)


def run_zozo_tilted_drift_experiment(
    n_tilts: int = 20,
    tilt_strength: float = 0.5,
    base_seed: int = 42,
    backend: str = "ridge",
) -> List[Dict[str, float]]:
    """Run real-data covariate shift experiment on Zozo OBD using strictly disjoint halves.

    Splits the Random log into D0 (source) and a disjoint target pool, resamples D1 with
    exponential tilt q(x) on the first context coordinate + affinity signal, evaluates
    the empirical tilted BTS reward ground truth on D1 via on-policy random IPS/DR oracle,
    and checks CounterLoop Two-Sample T-DR recovery across n_tilts seeds.
    """
    random_logs = load_zozo_campaign("random", "all")
    bts_logs = load_zozo_campaign("bts", "all")

    # Learn global BTS candidate marginal/action probabilities on BTS log
    pi_e_vec = fit_candidate_bts_policy(bts_logs, smoothing=0.5)
    n_total = len(random_logs.X)
    n_actions = random_logs.n_actions

    results: List[Dict[str, float]] = []
    for t_idx in range(n_tilts):
        seed = base_seed + t_idx
        rng = np.random.default_rng(seed)
        perm = rng.permutation(n_total)
        half = n_total // 2
        idx0, idx1_pool = perm[:half], perm[half:]

        X0, A0, R0, pi0_act0 = random_logs.X[idx0], random_logs.A[idx0], random_logs.R[idx0], random_logs.pi_0[idx0]
        X1_pool, A1_pool, R1_pool, pi0_act1_pool = (
            random_logs.X[idx1_pool],
            random_logs.A[idx1_pool],
            random_logs.R[idx1_pool],
            random_logs.pi_0[idx1_pool],
        )

        # Exponential tilt q(x) on active user covariates (shift across leading columns)
        score = X1_pool[:, 0] - 0.5 * X1_pool[:, 1] + 0.5 * X1_pool[:, -2]
        probs_tilt = np.exp(np.clip(tilt_strength * score, -3.0, 3.0))
        probs_tilt /= np.sum(probs_tilt)
        resamp_idx = rng.choice(len(X1_pool), size=len(X1_pool), replace=True, p=probs_tilt)

        X1 = X1_pool[resamp_idx]
        A1_t = A1_pool[resamp_idx]
        R1_t = R1_pool[resamp_idx]
        pi0_act1_t = pi0_act1_pool[resamp_idx]

        # Exact unbiased oracle target lift evaluated on the held-out tilted D1 random sample
        w1_oracle = pi_e_vec[A1_t] / np.maximum(pi0_act1_t, 1e-4)
        true_tilted_lift = float(np.mean((w1_oracle - 1.0) * R1_t))

        # Construct policy probability matrices for target D1 & source D0
        # On Uniform Random OBD, baseline logging propensity is uniform 1 / n_actions (~0.0125 per position)
        pi0_uniform = np.full((len(X0), n_actions), 1.0 / n_actions)
        pi0_uniform_1 = np.full((len(X1), n_actions), 1.0 / n_actions)
        pie_mat0 = np.tile(pi_e_vec, (len(X0), 1))
        pie_mat1 = np.tile(pi_e_vec, (len(X1), 1))

        # CounterLoop Pipeline: Platt Drift Ratio + Diagnostics + 5-Fold Cross-Fit + Two-Sample T-DR
        w_drift = estimate_density_ratio_platt(X0, X1, random_state=seed)
        pie_act0 = pi_e_vec[A0]
        diag = compute_support_and_ess(w_drift, pie_act0, pi0_act0, clip_quantile=0.99)

        cf = cross_fit_nuisances(
            X0,
            A0,
            R0,
            X1,
            pi0_uniform_1,
            pie_mat1,
            n_actions=n_actions,
            backend=backend,
            random_state=seed,
        )

        naive_out = estimate_naive_contrast(
            R0, diag.w_action_clipped, cf.q_hat_all_source, pi0_uniform, pie_mat0
        )
        unw_out = estimate_dr_unweighted(
            R0, cf.q_hat_obs, diag.w_action_clipped, cf.q_hat_all_source, pi0_uniform, pie_mat0
        )
        tsnips_out = estimate_t_snips(R0, diag.w_drift, diag.w_action_clipped)
        tdr_out = estimate_t_dr(
            R0, cf.q_hat_obs, diag.w_drift, diag.w_action_clipped, cf.delta_q_hat_target, stationary=False
        )
        dec = evaluate_decision_gate(
            tdr_out.estimated_lift,
            tdr_out.standard_error,
            diag.min_propensity,
            diag.effective_sample_size,
            n_source=len(X0),
            tau_star=0.033,
        )

        covered = (tdr_out.ci_low <= true_tilted_lift <= tdr_out.ci_high)
        within_2se = abs(tdr_out.estimated_lift - true_tilted_lift) <= 2.0 * tdr_out.standard_error
        results.append({
            "tilt_id": t_idx,
            "seed": seed,
            "true_tilted_lift": true_tilted_lift,
            "naive_est": naive_out.estimated_lift,
            "unweighted_dr_est": unw_out.estimated_lift,
            "t_snips_est": tsnips_out.estimated_lift,
            "t_dr_est": tdr_out.estimated_lift,
            "t_dr_se": tdr_out.standard_error,
            "ci_low": tdr_out.ci_low,
            "ci_high": tdr_out.ci_high,
            "abs_error": abs(tdr_out.estimated_lift - true_tilted_lift),
            "covered_95": float(covered),
            "within_2se": float(within_2se),
            "n_eff": diag.effective_sample_size,
            "action": dec.action,
        })
    return results
