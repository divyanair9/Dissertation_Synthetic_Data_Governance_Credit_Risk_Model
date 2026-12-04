# Propagation coefficients, benefit metrics and the H1-H4 tests.
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


# bootstrap
def bootstrap_ci(values, n_boot: int = 2000, ci: float = 0.95, seed: int = 0, stat=np.mean):
    v = np.asarray([x for x in values if np.isfinite(x)], dtype=float)
    if len(v) == 0:
        return {"point": float("nan"), "lo": float("nan"), "hi": float("nan"), "n": 0}
    rng = np.random.default_rng(seed)
    draws = np.array([stat(rng.choice(v, size=len(v), replace=True)) for _ in range(n_boot)])
    a = (1.0 - ci) / 2.0
    return {
        "point": float(stat(v)),
        "lo": float(np.percentile(draws, 100 * a)),
        "hi": float(np.percentile(draws, 100 * (1 - a))),
        "n": int(len(v)),
    }


# H1: propagation coefficient
def add_standardised_severity(df: pd.DataFrame) -> pd.DataFrame:
    # Add `severity_std` — severity z-scored WITHIN each condition.
    out = df.copy()
    sev = out["realised_severity"] if "realised_severity" in out.columns else out["severity"]
    out["_sev"] = pd.to_numeric(sev, errors="coerce")
    g = out.groupby("condition")["_sev"]
    mu, sd = g.transform("mean"), g.transform("std")
    out["severity_std"] = np.where(sd > 0, (out["_sev"] - mu) / sd, 0.0)
    return out.drop(columns="_sev")


def add_severity_level(df: pd.DataFrame) -> pd.DataFrame:
    # Add `severity_level`: 1 (lowest) to 3 (highest) within each condition.
    out = df.copy()
    out["severity_level"] = (
        out.groupby("condition")["severity"].rank(method="dense").astype(int)
    )
    return out


def beta_auc(df: pd.DataFrame, severity_col="severity_std", auc_col="delta_auc",
             n_boot=2000, ci=0.95, seed=0) -> dict:
    # Slope of AUC distortion on standardised severity, with a bootstrap CI.
    d = df[[severity_col, auc_col]].dropna()
    if len(d) < 3:
        return {"slope": float("nan"), "n": int(len(d))}
    x = d[severity_col].to_numpy(float)
    y = d[auc_col].to_numpy(float)
    lr = stats.linregress(x, y)

    rng = np.random.default_rng(seed)
    slopes = []
    for _ in range(n_boot):
        i = rng.choice(len(x), size=len(x), replace=True)
        if len(np.unique(x[i])) > 1:
            slopes.append(stats.linregress(x[i], y[i]).slope)
    a = (1 - ci) / 2
    return {
        "slope": float(lr.slope),
        "intercept": float(lr.intercept),
        "r_squared": float(lr.rvalue**2),
        "p_value": float(lr.pvalue),
        "ci_lo": float(np.percentile(slopes, 100 * a)) if slopes else float("nan"),
        "ci_hi": float(np.percentile(slopes, 100 * (1 - a))) if slopes else float("nan"),
        "n": int(len(d)),
    }


def monotonicity(df: pd.DataFrame, severity_col="severity_level", value_col="abs_delta_el_pct") -> dict:
    # H1 asks for monotonicity, not linearity — Spearman answers that directly.
    g = df.groupby(severity_col)[value_col].mean().sort_index()
    if len(g) < 3:
        return {"monotonic_increasing": None, "n_levels": int(len(g))}
    rho, p = stats.spearmanr(g.index.to_numpy(float), g.to_numpy(float))
    return {
        "severity_means": {float(k): float(v) for k, v in g.items()},
        "spearman_rho": float(rho),
        "p_value": float(p),
        "monotonic_increasing": bool(np.all(np.diff(g.to_numpy()) > 0)),
        "n_levels": int(len(g)),
    }


# H2: tail sensitivity
def h2_tail_signature(df: pd.DataFrame, n_boot=2000, ci=0.95, seed=0) -> dict:
    # Is |Delta-tail_EL%| larger than |Delta-EL%| for the tail conditions?
    d = df[["abs_delta_tail_el_pct", "abs_delta_el_pct"]].dropna()
    if len(d) < 3:
        return {"n": int(len(d))}
    diff = d["abs_delta_tail_el_pct"].to_numpy() - d["abs_delta_el_pct"].to_numpy()
    # Sign test: does the tail error exceed the portfolio error in more models
    # than chance would give? It counts signs only, so unlike the Wilcoxon
    # signed-rank test it does not assume the differences are symmetric.
    n_pos, n_neg = int((diff > 0).sum()), int((diff < 0).sum())
    sign_p = float(stats.binomtest(n_pos, n_pos + n_neg, 0.5).pvalue) if n_pos + n_neg else None
    return {
        "mean_abs_delta_tail_el_pct": float(d["abs_delta_tail_el_pct"].mean()),
        "mean_abs_delta_el_pct": float(d["abs_delta_el_pct"].mean()),
        "mean_difference": float(diff.mean()),
        "difference_ci": bootstrap_ci(diff, n_boot, ci, seed),
        "median_difference": float(np.median(diff)),
        "n_tail_larger": n_pos,
        "n_portfolio_larger": n_neg,
        "sign_test_p": sign_p,
        "ratio": float(d["abs_delta_tail_el_pct"].mean() / d["abs_delta_el_pct"].mean())
        if d["abs_delta_el_pct"].mean() else float("nan"),
        "n": int(len(d)),
    }


# H3: hidden risk detection rate
def hidden_risk_detection_rate(df: pd.DataFrame) -> dict:
    # Share of dependency-distortion runs that pass MMD but fail Fréchet.
    d = df[df["condition"] == "dependency_distortion"]
    if len(d) == 0:
        return {"hrdr": float("nan"), "n": 0}
    hidden = d["gate_fidelity_marginal_pass"] & (~d["gate_fidelity_multivariate_pass"])
    by_sev = (
        d.assign(hidden=hidden).groupby("severity")["hidden"].mean().to_dict()
        if "severity" in d.columns else {}
    )
    return {
        "hrdr": float(hidden.mean()),
        "by_severity": {float(k): float(v) for k, v in by_sev.items()},
        "n": int(len(d)),
        "definition": "passes Marginal MMD AND fails multivariate Frechet",
    }


# H4: gate performance + BR
def gate_performance(artefact_df: pd.DataFrame, clean_df: pd.DataFrame) -> dict:
    # GDR, FPR and GDR by severity.
    gdr = float((~artefact_df["gate_overall_pass"]).mean()) if len(artefact_df) else float("nan")
    fpr = float((~clean_df["gate_overall_pass"]).mean()) if len(clean_df) else float("nan")
    out = {
        "gdr": gdr,
        "fpr": fpr,
        "n_artefact": int(len(artefact_df)),
        "n_clean": int(len(clean_df)),
    }
    if "severity_level" in artefact_df.columns:
        out["gdr_by_severity_level"] = {
            int(k): float(v)
            for k, v in (~artefact_df.set_index("severity_level")["gate_overall_pass"])
            .groupby(level=0).mean().items()
        }
    if {"condition", "severity"} <= set(artefact_df.columns):
        out["gdr_by_cell"] = {
            f"{c}@{sv}": float(v)
            for (c, sv), v in (~artefact_df.set_index(["condition", "severity"])["gate_overall_pass"])
            .groupby(level=[0, 1]).mean().items()
        }
    if "architecture" in clean_df.columns and len(clean_df):
        out["fpr_by_architecture"] = {
            str(k): float(v)
            for k, v in (~clean_df.set_index("architecture")["gate_overall_pass"])
            .groupby(level=0).mean().items()
        }
    if "condition" in artefact_df.columns:
        out["gdr_by_condition"] = {
            str(k): float(v)
            for k, v in (~artefact_df.set_index("condition")["gate_overall_pass"])
            .groupby(level=0).mean().items()
        }
    return out


def benefit_ratio(df: pd.DataFrame, n_boot=2000, ci=0.95, seed=0,
                  clean_df: pd.DataFrame | None = None) -> dict:
    # BR = mean |Delta-EL%| unscreened / mean |Delta-EL%| among gate-passers.
    uns_parts = [df["abs_delta_el_pct"].dropna().to_numpy()]
    scr_parts = [df.loc[df["gate_overall_pass"], "abs_delta_el_pct"].dropna().to_numpy()]
    if clean_df is not None and "abs_delta_el_pct" in clean_df.columns:
        c = clean_df.copy()
        if "gate_overall_pass" not in c.columns:
            c["gate_overall_pass"] = True
        uns_parts.append(c["abs_delta_el_pct"].dropna().to_numpy())
        scr_parts.append(c.loc[c["gate_overall_pass"], "abs_delta_el_pct"].dropna().to_numpy())

    uns = np.concatenate(uns_parts) if uns_parts else np.array([])
    scr = np.concatenate(scr_parts) if scr_parts else np.array([])

    if len(uns) == 0 or len(scr) == 0 or scr.mean() == 0:
        return {
            "br": float("nan"),
            "n_unscreened": int(len(uns)), "n_screened": int(len(scr)),
            "warning": (
                "No dataset passed the gate, so BR has no denominator. Include the "
                "clean synthetic baselines in the screened pool (pass clean_df), or "
                "report BR by severity where lower levels still pass."
            ),
        }

    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n_boot):
        a = rng.choice(uns, size=len(uns), replace=True).mean()
        b = rng.choice(scr, size=len(scr), replace=True).mean()
        if b > 0:
            draws.append(a / b)
    lo = (1 - ci) / 2
    return {
        "br": float(uns.mean() / scr.mean()),
        "mean_unscreened": float(uns.mean()),
        "mean_screened": float(scr.mean()),
        "ci_lo": float(np.percentile(draws, 100 * lo)) if draws else float("nan"),
        "ci_hi": float(np.percentile(draws, 100 * (1 - lo))) if draws else float("nan"),
        "n_unscreened": int(len(uns)),
        "n_screened": int(len(scr)),
    }


def auc_recovery_rate(df: pd.DataFrame) -> dict:
    # Share of the unscreened-versus-real AUC gap closed by screening.
    uns = df["delta_auc"].dropna().abs().mean()
    scr = df.loc[df["gate_overall_pass"], "delta_auc"].dropna().abs().mean()
    if not np.isfinite(uns) or uns == 0:
        return {"recovery_rate": float("nan")}
    return {
        "recovery_rate": float((uns - scr) / uns),
        "mean_abs_gap_unscreened": float(uns),
        "mean_abs_gap_screened": float(scr),
    }


# verdicts
def hypothesis_verdicts(results: dict, cfg) -> dict:
    # Turn the computed statistics into pass / fail verdicts.
    th = cfg["analysis"]["thresholds"]
    v = {}

    h1 = results.get("h1", {})
    by_cond = h1.get("monotonicity_by_condition", {})
    v["H1"] = {
        "claim": "severity increases downstream distortion (monotonic)",
        "supported": bool(h1.get("monotonicity", {}).get("monotonic_increasing")),
        "evidence": {
            "pooled_spearman_rho": h1.get("monotonicity", {}).get("spearman_rho"),
            "monotonic_by_condition": {c: m.get("monotonic_increasing") for c, m in by_cond.items()},
        },
        "note": "pooled across conditions by within-condition severity level",
    }

    h2 = results.get("h2", {})
    v["H2"] = {
        "claim": "|delta_tail_EL%| exceeds |delta_EL%| for tail conditions",
        "supported": bool(
            h2.get("mean_difference", 0) > 0
            and (h2.get("difference_ci", {}).get("lo", -1) > 0)
        ),
        "evidence": {"ratio": h2.get("ratio"), "ci": h2.get("difference_ci")},
    }

    h3 = results.get("h3", {})
    v["H3"] = {
        "claim": "dependency distortion passes MMD but is material downstream",
        "supported": bool(
            h3.get("hrdr", 0) > 0
            and h3.get("mean_abs_delta_el_pct", 0) > th["el_pct"]
        ),
        "evidence": {"hrdr": h3.get("hrdr"), "mean_abs_delta_el_pct": h3.get("mean_abs_delta_el_pct")},
    }

    h4 = results.get("h4", {})
    br = h4.get("benefit_ratio", {}).get("br", float("nan"))
    fpr = h4.get("gate_performance", {}).get("fpr", float("nan"))
    gdr = h4.get("gate_performance", {}).get("gdr", float("nan"))
    v["H4"] = {
        "claim": "gating materially reduces EL distortion, with acceptable specificity",
        "supported": bool(
            np.isfinite(br) and br >= th["br_min"]
            and np.isfinite(fpr) and fpr <= th["fpr_max"]
            and np.isfinite(gdr) and gdr >= th["gdr_min"]
        ),
        "evidence": {"br": br, "gdr": gdr, "fpr": fpr,
                     "thresholds": {"br_min": th["br_min"], "fpr_max": th["fpr_max"],
                                    "gdr_min": th["gdr_min"]}},
    }
    return v


def clean_failure_breakdown(clean_df: pd.DataFrame) -> dict:
    # Which gate is driving clean-baseline false positives?
    cols = [c for c in clean_df.columns if c.startswith("gate_") and c.endswith("_pass")
            and c != "gate_overall_pass"]
    # cast to bool: columns read back from CSV can have `object` dtype
    return {c.replace("gate_", "").replace("_pass", ""):
            float((~clean_df[c].dropna().astype(bool)).mean())
            for c in cols}


def run_all(df: pd.DataFrame, clean_df: pd.DataFrame, cfg) -> dict:
    # Full analysis over the condition-level results frame.
    acfg = cfg["analysis"]
    nb, ci, seed = acfg["bootstrap_n"], acfg["ci"], cfg["seed"]
    df = add_severity_level(add_standardised_severity(df))

    tails = df[df["condition"].isin(["tail_truncation", "tail_overrepresentation"])]
    dep = df[df["condition"] == "dependency_distortion"]

    results = {
        "h1": {
            "beta_auc_overall": beta_auc(df, n_boot=nb, ci=ci, seed=seed),
            "beta_auc_by_condition": {
                c: beta_auc(g, n_boot=nb, ci=ci, seed=seed)
                for c, g in df.groupby("condition")
            },
            "monotonicity": monotonicity(df),
            "monotonicity_by_condition": {
                c: monotonicity(g) for c, g in df.groupby("condition")
            },
        },
        "h2": h2_tail_signature(tails, n_boot=nb, ci=ci, seed=seed),
        "h3": {
            **hidden_risk_detection_rate(df),
            "mean_abs_delta_el_pct": float(dep["abs_delta_el_pct"].mean()) if len(dep) else float("nan"),
            "delta_el_ci": bootstrap_ci(dep["abs_delta_el_pct"], nb, ci, seed) if len(dep) else {},
        },
        "h4": {
            "gate_performance": gate_performance(df, clean_df),
            "clean_failure_breakdown": clean_failure_breakdown(clean_df),
            "benefit_ratio": benefit_ratio(df, n_boot=nb, ci=ci, seed=seed,
                                           clean_df=clean_df),
            "benefit_ratio_artefact_only": benefit_ratio(df, n_boot=nb, ci=ci, seed=seed),
            "benefit_ratio_by_severity_level": {
                int(sv): benefit_ratio(g, n_boot=nb, ci=ci, seed=seed, clean_df=clean_df)
                for sv, g in df.groupby("severity_level")
            },
            "auc_recovery": auc_recovery_rate(df),
        },
        "materiality": {
            "share_el_material": float((df["abs_delta_el_pct"] > acfg["thresholds"]["el_pct"]).mean()),
            "share_tail_el_material": float(
                (df["abs_delta_tail_el_pct"] > acfg["thresholds"]["tail_el_pct"]).mean()
            ) if "abs_delta_tail_el_pct" in df.columns else float("nan"),
            "share_gini_material": float((df["delta_gini"] > acfg["thresholds"]["gini"]).mean()),
        },
    }
    results["verdicts"] = hypothesis_verdicts(results, cfg)
    return results
