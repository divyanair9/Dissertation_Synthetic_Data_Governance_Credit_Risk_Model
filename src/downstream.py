# Downstream XGBoost modelling and the loss metrics.
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .data import align_columns, model_frame


# model
def train_xgb(cfg, X: pd.DataFrame, y: pd.Series, seed: int = 0):
    from xgboost import XGBClassifier

    params = dict(cfg["downstream"]["params"])
    params.update(random_state=int(seed))
    model = XGBClassifier(**params)
    model.fit(X, y)
    return model


def predict_pd(model, X: pd.DataFrame) -> np.ndarray:
    return model.predict_proba(X)[:, 1]


# loss
def expected_loss(pd_hat: np.ndarray, ead: np.ndarray, lgd: float) -> np.ndarray:
    # Loan-level EL = PD x LGD x EAD.
    return pd_hat * float(lgd) * ead


@dataclass
class TailSet:
    # The frozen top-5% loss-risk index set, derived from the real baseline.

    indices: np.ndarray
    pct: float
    source: str = "real_data_baseline"

    @classmethod
    def from_baseline(cls, el_baseline: np.ndarray, pct: float = 0.05) -> "TailSet":
        k = max(1, int(round(pct * len(el_baseline))))
        idx = np.argsort(el_baseline)[::-1][:k]  # highest loss risk
        return cls(indices=np.sort(idx), pct=float(pct))


def gini(y_true, y_score) -> float:
    return float(2.0 * roc_auc_score(y_true, y_score) - 1.0)


def ks_statistic(y_true, y_score) -> float:
    from scipy.stats import ks_2samp

    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    return float(ks_2samp(y_score[y_true == 1], y_score[y_true == 0]).statistic)


# evaluation
def evaluate_condition(
    cfg,
    model,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    ead_test: np.ndarray,
    baseline: dict | None,
    tail_set: TailSet | None,
) -> dict:
    # Score one trained model and express every loss metric against the baseline.
    ecfg = cfg["downstream"]["expected_loss"]
    lgd = float(ecfg["lgd"])

    p = predict_pd(model, X_test)
    el = expected_loss(p, ead_test, lgd)

    out = {
        "auc": float(roc_auc_score(y_test, p)),
        "gini": gini(y_test, p),
        "ks": ks_statistic(y_test, p),
        "portfolio_el": float(el.sum()),
        "mean_el": float(el.mean()),
    }

    if tail_set is not None:
        out["tail_mean_el"] = float(el[tail_set.indices].mean())
        out["tail_n"] = int(len(tail_set.indices))

    if baseline is not None:
        b_el = baseline["mean_el"]
        out["delta_el_pct"] = float(100.0 * (out["mean_el"] - b_el) / b_el) if b_el else float("nan")
        out["abs_delta_el_pct"] = abs(out["delta_el_pct"])
        out["delta_auc"] = float(out["auc"] - baseline["auc"])
        out["delta_gini"] = float(baseline["gini"] - out["gini"])
        if tail_set is not None and "tail_mean_el" in baseline:
            bt = baseline["tail_mean_el"]
            out["delta_tail_el_pct"] = (
                float(100.0 * (out["tail_mean_el"] - bt) / bt) if bt else float("nan")
            )
            out["abs_delta_tail_el_pct"] = abs(out["delta_tail_el_pct"])

    return out


def fit_and_evaluate(
    cfg,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_columns: list[str],
    baseline: dict | None = None,
    tail_set: TailSet | None = None,
    seed: int = 0,
    return_model: bool = False,
):
    # Train on `train_df`, score on the common held-out real test set.
    Xtr, ytr = model_frame(cfg, train_df)
    Xte, yte = model_frame(cfg, test_df)
    Xtr = align_columns(Xtr, feature_columns)
    Xte = align_columns(Xte, feature_columns)

    model = train_xgb(cfg, Xtr, ytr, seed=seed)
    ead = test_df[cfg["downstream"]["expected_loss"]["ead_column"]].to_numpy(dtype=float)
    res = evaluate_condition(cfg, model, Xte, yte, ead, baseline, tail_set)
    return (res, model) if return_model else res


def build_real_baseline(cfg, real_train: pd.DataFrame, test: pd.DataFrame, seed: int = 0):
    # Fit the real-data comparator and freeze the tail set from it.
    Xtr, ytr = model_frame(cfg, real_train)
    Xte, yte = model_frame(cfg, test)
    feature_columns = list(Xtr.columns)
    Xte = align_columns(Xte, feature_columns)

    model = train_xgb(cfg, Xtr, ytr, seed=seed)
    ecfg = cfg["downstream"]["expected_loss"]
    ead = test[ecfg["ead_column"]].to_numpy(dtype=float)
    el = expected_loss(predict_pd(model, Xte), ead, float(ecfg["lgd"]))

    tail_set = TailSet.from_baseline(el, pct=float(ecfg["tail_pct"]))
    metrics = evaluate_condition(cfg, model, Xte, yte, ead, None, tail_set)
    return metrics, model, feature_columns, tail_set


# TSTR
def tstr_auc(cfg, synthetic: pd.DataFrame, test: pd.DataFrame,
             feature_columns: list[str], seed: int = 0) -> float:
    # Train on Synthetic, Test on Real — the utility gate.
    res = fit_and_evaluate(cfg, synthetic, test, feature_columns, seed=seed)
    return res["auc"]


# sensitivity
def lgd_sensitivity(cfg, pd_hat: np.ndarray, ead: np.ndarray,
                    baseline_pd: np.ndarray, tail_set: TailSet) -> dict:
    # Stability of Delta-EL% to alternative fixed LGD values.
    out = {}
    for lgd in cfg["downstream"]["sensitivity"]["lgd_values"]:
        el = expected_loss(pd_hat, ead, lgd)
        bl = expected_loss(baseline_pd, ead, lgd)
        out[f"lgd_{lgd}"] = {
            "delta_el_pct": float(100.0 * (el.mean() - bl.mean()) / bl.mean()),
            "delta_tail_el_pct": float(
                100.0 * (el[tail_set.indices].mean() - bl[tail_set.indices].mean())
                / bl[tail_set.indices].mean()
            ),
        }
    return out
