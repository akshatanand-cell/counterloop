"""5-fold Double ML cross-fitting for reward nuisance estimation."""

from dataclasses import dataclass
from typing import Dict, List, Literal
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

try:
    from lightgbm import LGBMRegressor
    _HAS_LIGHTGBM = True
except ImportError:
    _HAS_LIGHTGBM = False


ModelBackend = Literal["ridge", "gbdt", "lightgbm"]


@dataclass
class CrossFitResult:
    """Out-of-fold nuisance predictions, target contrasts, and MSE audit."""

    q_hat_obs: np.ndarray
    q_hat_all_source: np.ndarray
    q_hat_all_target: np.ndarray
    delta_q_hat_target: np.ndarray
    oof_mse: float
    backend_used: str
    fold_models: List[Dict[int, object]]


def _make_regressor(backend: ModelBackend, random_state: int):
    if backend == "ridge":
        return Pipeline([
            ("scaler", StandardScaler()),
            ("ridge", Ridge(alpha=1.0, random_state=random_state)),
        ]), "ridge"
    if backend in ("gbdt", "lightgbm"):
        if _HAS_LIGHTGBM and backend == "lightgbm":
            return (
                LGBMRegressor(
                    n_estimators=60,
                    max_depth=4,
                    learning_rate=0.08,
                    n_jobs=1,
                    random_state=random_state,
                    verbose=-1,
                ),
                "lightgbm",
            )
        return (
            HistGradientBoostingRegressor(
                max_iter=80,
                max_depth=4,
                learning_rate=0.08,
                random_state=random_state,
            ),
            "hist_gbdt" if backend == "gbdt" else "hist_gbdt_fallback",
        )
    raise ValueError(f"Unsupported backend: {backend}")


def cross_fit_nuisances(
    X0: np.ndarray,
    A0: np.ndarray,
    R0: np.ndarray,
    X1: np.ndarray,
    pi_0_target: np.ndarray,
    pi_e_target: np.ndarray,
    n_actions: int,
    backend: ModelBackend = "ridge",
    n_splits: int = 5,
    random_state: int = 42,
) -> CrossFitResult:
    """Fit out-of-fold reward models q_hat^(-k)(x, a) via K-fold cross-fitting."""
    n0, n1 = len(X0), len(X1)
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    q_hat_obs = np.zeros(n0, dtype=float)
    q_hat_all_source = np.zeros((n0, n_actions), dtype=float)
    q_hat_all_target_sum = np.zeros((n1, n_actions), dtype=float)
    fold_models: List[Dict[int, object]] = []
    backend_name = backend

    for fold_idx, (tr_idx, va_idx) in enumerate(kf.split(X0)):
        action_models: Dict[int, object] = {}
        X_tr, A_tr, R_tr = X0[tr_idx], A0[tr_idx], R0[tr_idx]
        X_va, A_va = X0[va_idx], A0[va_idx]
        global_mean = float(np.mean(R_tr))

        for a in range(n_actions):
            mask_a = A_tr == a
            if np.sum(mask_a) < 10:
                model = None
                preds_va = np.full(len(va_idx), global_mean)
                preds_tgt = np.full(n1, global_mean)
            else:
                model, backend_name = _make_regressor(backend, random_state + fold_idx)
                model.fit(X_tr[mask_a], R_tr[mask_a])
                preds_va = model.predict(X_va)
                preds_tgt = model.predict(X1)

            action_models[a] = model
            q_hat_all_source[va_idx, a] = preds_va
            q_hat_all_target_sum[:, a] += preds_tgt

        q_hat_obs[va_idx] = q_hat_all_source[va_idx, A_va]
        fold_models.append(action_models)

    q_hat_all_target = q_hat_all_target_sum / float(n_splits)
    delta_q_hat_target = np.sum((pi_e_target - pi_0_target) * q_hat_all_target, axis=1)
    oof_mse = float(np.mean((R0 - q_hat_obs) ** 2))

    return CrossFitResult(
        q_hat_obs=q_hat_obs,
        q_hat_all_source=q_hat_all_source,
        q_hat_all_target=q_hat_all_target,
        delta_q_hat_target=delta_q_hat_target,
        oof_mse=oof_mse,
        backend_used=backend_name,
        fold_models=fold_models,
    )


def predict_cached_target_contrast(
    fold_models: List[Dict[int, object]],
    X1: np.ndarray,
    pi_0_target: np.ndarray,
    pi_e_target: np.ndarray,
    fallback_mean: float = 0.0,
) -> np.ndarray:
    """Fast inference helper using pre-fitted cross-fit ensemble."""
    n1, n_actions = pi_0_target.shape
    q_sum = np.zeros((n1, n_actions), dtype=float)
    for action_models in fold_models:
        for a in range(n_actions):
            m = action_models[a]
            q_sum[:, a] += m.predict(X1) if m is not None else fallback_mean
    q_avg = q_sum / float(len(fold_models))
    return np.sum((pi_e_target - pi_0_target) * q_avg, axis=1)
