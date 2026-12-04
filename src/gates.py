# threshold calibration and gate application.
from __future__ import annotations

from dataclasses import dataclass, asdict, field

import numpy as np
import pandas as pd

from .fidelity import MMDScorer, FrechetScorer, default_rate_ratio, feature_tail_coverage


@dataclass
class GateThresholds:
    mmd_max: float
    frechet: float
    default_ratio_lo: float
    default_ratio_hi: float
    coverage_lo: float
    coverage_hi: float
    auc_tolerance: float
    real_baseline_auc: float
    baseline_default_rate: float
    n_clean_draws: int
    percentile: float
    provenance: dict = field(default_factory=dict)

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, d):
        return cls(**d)


def calibrate_thresholds(
    cfg,
    clean_synthetic_frames: list[pd.DataFrame],
    reference: pd.DataFrame,
    mmd: MMDScorer,
    frechet: FrechetScorer,
    real_baseline_auc: float,
    baseline_default_rate: float,
) -> GateThresholds:
    # Build the null distribution from clean baselines and cut at the 95th pct.
    gcfg = cfg["gates"]
    pct = float(gcfg["calibration"]["percentile"])

    mmd_vals, fd_vals = [], []
    for i, frame in enumerate(clean_synthetic_frames):
        mmd_vals.append(mmd.score(frame, seed=1000 + i)["max"])
        fd_vals.append(frechet.score(frame))

    return GateThresholds(
        mmd_max=float(np.percentile(mmd_vals, pct)),
        frechet=float(np.percentile(fd_vals, pct)),
        default_ratio_lo=float(gcfg["tail"]["default_ratio_lo"]),
        default_ratio_hi=float(gcfg["tail"]["default_ratio_hi"]),
        coverage_lo=float(gcfg["tail"]["feature_coverage_lo"]),
        coverage_hi=float(gcfg["tail"]["feature_coverage_hi"]),
        auc_tolerance=float(gcfg["utility"]["auc_tolerance"]),
        real_baseline_auc=float(real_baseline_auc),
        baseline_default_rate=float(baseline_default_rate),
        n_clean_draws=len(clean_synthetic_frames),
        percentile=pct,
        provenance={
            "mmd_null": {"min": float(np.min(mmd_vals)), "median": float(np.median(mmd_vals)),
                         "max": float(np.max(mmd_vals))},
            "frechet_null": {"min": float(np.min(fd_vals)), "median": float(np.median(fd_vals)),
                             "max": float(np.max(fd_vals))},
            "note": "Calibrated on clean baselines only, before any artefact was evaluated.",
        },
    )


def apply_gate(
    cfg,
    synthetic: pd.DataFrame,
    reference: pd.DataFrame,
    thresholds: GateThresholds,
    mmd: MMDScorer,
    frechet: FrechetScorer,
    tstr_auc: float | None = None,
    seed: int = 0,
) -> dict:
    # Run every gate and return per-gate results plus the overall verdict.
    dcfg = cfg["data"]
    t = thresholds

    m = mmd.score(synthetic, seed=seed)
    fd = frechet.score(synthetic)
    ratio = default_rate_ratio(synthetic, t.baseline_default_rate, dcfg["target"])
    cov = feature_tail_coverage(
        synthetic, reference, dcfg["tail_variables"],
        pct=float(cfg["gates"]["tail"]["feature_tail_pct"]),
    )

    gates = {
        "fidelity_marginal": {
            "metric": "mmd_max", "value": m["max"], "threshold": t.mmd_max,
            "pass": bool(m["max"] <= t.mmd_max), "per_feature": m["per_feature"],
        },
        "fidelity_multivariate": {
            "metric": "frechet", "value": fd, "threshold": t.frechet,
            "pass": bool(fd <= t.frechet),
        },
        "tail_default_ratio": {
            "metric": "default_rate_ratio", "value": ratio,
            "threshold": [t.default_ratio_lo, t.default_ratio_hi],
            "pass": bool(t.default_ratio_lo <= ratio <= t.default_ratio_hi),
        },
        "tail_feature_coverage": {
            "metric": "coverage_ratio", "value": [cov["min"], cov["max"]],
            "threshold": [t.coverage_lo, t.coverage_hi],
            "pass": bool(cov["min"] >= t.coverage_lo and cov["max"] <= t.coverage_hi),
            "per_variable": cov["per_variable"],
        },
    }

    if tstr_auc is not None:
        gap = t.real_baseline_auc - float(tstr_auc)
        gates["utility_tstr"] = {
            "metric": "auc_gap", "value": float(gap), "threshold": t.auc_tolerance,
            "pass": bool(gap <= t.auc_tolerance), "tstr_auc": float(tstr_auc),
        }

    scored = [g for k, g in gates.items() if k != "privacy"]
    overall = all(g["pass"] for g in scored)
    return {
        "gates": gates,
        "overall_pass": bool(overall),
        "failed_gates": [k for k, g in gates.items() if not g["pass"]],
    }


def flatten_gate(g: dict) -> dict:
    # One flat row per gated dataset.
    out = {"gate_overall_pass": g["overall_pass"],
           "gate_failed": "|".join(g["failed_gates"])}
    for name, res in g["gates"].items():
        out[f"gate_{name}_pass"] = res["pass"]
        v = res["value"]
        out[f"gate_{name}_value"] = v if not isinstance(v, list) else v[0]
    return out


# privacy (unscored)
def membership_inference_probe(
    synthetic: pd.DataFrame, members: pd.DataFrame, non_members: pd.DataFrame,
    features: list[str], seed: int = 0,
) -> dict:
    # Distance-to-closest-record attack accuracy.
    from sklearn.neighbors import NearestNeighbors
    from sklearn.preprocessing import StandardScaler

    feats = [f for f in features if f in synthetic.columns]
    sc = StandardScaler().fit(synthetic[feats].to_numpy(dtype=float))
    nn = NearestNeighbors(n_neighbors=1).fit(sc.transform(synthetic[feats].to_numpy(dtype=float)))

    rng = np.random.default_rng(seed)
    k = min(len(members), len(non_members), 5000)
    mi = members.iloc[rng.choice(len(members), k, replace=False)]
    ni = non_members.iloc[rng.choice(len(non_members), k, replace=False)]

    dm, _ = nn.kneighbors(sc.transform(mi[feats].to_numpy(dtype=float)))
    dn, _ = nn.kneighbors(sc.transform(ni[feats].to_numpy(dtype=float)))
    dm, dn = dm.ravel(), dn.ravel()

    # threshold at the pooled median; "closer than typical" => predicted member
    thr = float(np.median(np.concatenate([dm, dn])))
    acc = float((np.mean(dm < thr) + np.mean(dn >= thr)) / 2.0)
    return {
        "attack_accuracy": acc,
        "advantage_over_random": acc - 0.5,
        "threshold": thr,
        "scored_in_h4": False,
        "note": "Governance control only; excluded from GDR, FPR and BR.",
    }
