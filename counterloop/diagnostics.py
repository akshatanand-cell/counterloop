"""Support, positivity, and Platt-calibrated density ratio diagnostics."""

from dataclasses import dataclass
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler


@dataclass
class SupportDiagnostics:
    """Summary of propensity overlap, combined weights, clipping, and ESS."""

    w_drift: np.ndarray
    w_action_raw: np.ndarray
    w_action_clipped: np.ndarray
    w_combined_clipped: np.ndarray
    clip_threshold_m: float
    min_propensity: float
    effective_sample_size: float
    ess_fraction: float


def estimate_density_ratio_platt(
    X0: np.ndarray,
    X1: np.ndarray,
    n_splits: int = 5,
    max_ratio: float = 20.0,
    random_state: int = 42,
) -> np.ndarray:
    """Estimate w_drift(x) = P1(x)/P0(x) via cross-fitted logistic classifier + Platt scaling.

    Args:
        X0: Source context matrix of shape (N0, d).
        X1: Target context matrix of shape (N1, d).
        n_splits: Number of cross-fitting folds.
        max_ratio: Upper bound applied symmetrically via [1/max_ratio, max_ratio] for stability.
        random_state: Seed for fold splitting.

    Returns:
        Density ratio weights on source contexts X0, normalized to mean 1.0.
    """
    n0, n1 = len(X0), len(X1)
    X_all = np.vstack([X0, X1])
    y_all = np.concatenate([np.zeros(n0, dtype=int), np.ones(n1, dtype=int)])

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    oof_logits = np.zeros(len(X_all), dtype=float)

    for train_idx, val_idx in skf.split(X_all, y_all):
        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X_all[train_idx])
        X_va = scaler.transform(X_all[val_idx])

        clf = LogisticRegression(C=1.0, max_iter=500, random_state=random_state)
        clf.fit(X_tr, y_all[train_idx])
        oof_logits[val_idx] = clf.decision_function(X_va)

    # Platt / temperature scaling fit on out-of-fold logits to curb overconfidence
    platt = LogisticRegression(C=1e6, max_iter=500, random_state=random_state)
    platt.fit(oof_logits.reshape(-1, 1), y_all)
    probs_source = platt.predict_proba(oof_logits[:n0].reshape(-1, 1))[:, 1]
    probs_source = np.clip(probs_source, 1e-4, 1.0 - 1e-4)

    prior_ratio = n0 / float(n1)
    w_drift = (probs_source / (1.0 - probs_source)) * prior_ratio
    w_drift = np.clip(w_drift, 1.0 / max_ratio, max_ratio)
    w_drift /= float(np.mean(w_drift))
    return w_drift


def compute_support_and_ess(
    w_drift: np.ndarray,
    pi_e_act: np.ndarray,
    pi_0_act: np.ndarray,
    clip_quantile: float = 0.99,
    propensity_floor: float = 1e-6,
) -> SupportDiagnostics:
    """Compute combined weights w_tilde = w_drift * (pi_e / pi_0), M_0.99 clip, and ESS."""
    pi_0_safe = np.maximum(pi_0_act, propensity_floor)
    w_action_raw = pi_e_act / pi_0_safe
    w_combined_raw = w_drift * w_action_raw

    clip_m = float(np.percentile(w_combined_raw, clip_quantile * 100.0))
    w_combined_clipped = np.minimum(w_combined_raw, clip_m)
    w_action_clipped = w_combined_clipped / np.maximum(w_drift, 1e-8)

    denom = float(np.sum(w_combined_clipped ** 2))
    n0 = len(w_drift)
    neff = float((np.sum(w_combined_clipped) ** 2) / denom) if denom > 0 else 0.0
    neff = min(neff, float(n0))

    return SupportDiagnostics(
        w_drift=w_drift,
        w_action_raw=w_action_raw,
        w_action_clipped=w_action_clipped,
        w_combined_clipped=w_combined_clipped,
        clip_threshold_m=clip_m,
        min_propensity=float(np.min(pi_0_act)),
        effective_sample_size=neff,
        ess_fraction=neff / float(n0) if n0 > 0 else 0.0,
    )
