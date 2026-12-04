# Exploratory post-hoc gate recalibration, leave-one-run-out (no data generated, no models retrained).
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.analysis import benefit_ratio

# Arguments: one results folder per run
ap = argparse.ArgumentParser()
ap.add_argument("--runs", nargs="+", required=True, help="name=folder, e.g. Kaggle=results_kaggle")
ap.add_argument("--out", default="results_calibrated")
ap.add_argument("--pct", type=float, default=95.0)
args = ap.parse_args()
runs = dict(r.split("=", 1) for r in args.runs)


def load(folder):
    art = pd.read_csv(Path(folder) / "experiment_rows.csv")
    clean = pd.read_csv(Path(folder) / "clean_baseline_metrics.csv")
    return art, clean[clean["source"] == "clean_synthetic"].copy()


data = {name: load(folder) for name, folder in runs.items()}


# New limits from clean synthetic draws (same percentile rule as MMD and Frechet)
def calibrate(clean, pct):
    q = (100 - pct) / 2
    return {"dr_lo": float(np.percentile(clean.gate_tail_default_ratio_value, q)),
            "dr_hi": float(np.percentile(clean.gate_tail_default_ratio_value, 100 - q)),
            "cov_lo": float(np.percentile(clean.gate_tail_feature_coverage_value, 100 - pct)),
            "auc_tol": float(np.percentile(clean.gate_utility_tstr_value, pct))}


# Re-score saved gate values; MMD and Frechet keep their original limits
def rescore(df, t):
    out = df.copy()
    out["gate_overall_pass"] = (df.gate_tail_default_ratio_value.between(t["dr_lo"], t["dr_hi"])
                                & (df.gate_tail_feature_coverage_value >= t["cov_lo"])
                                & (df.gate_utility_tstr_value <= t["auc_tol"])
                                & df.gate_fidelity_marginal_pass.astype(bool)
                                & df.gate_fidelity_multivariate_pass.astype(bool))
    return out


rows, limits = [], {}
for test in runs:
    others = pd.concat([data[r][1] for r in runs if r != test])
    art, clean = data[test]
    for scope in ("pooled", "per_architecture"):
        if scope == "pooled":
            t = calibrate(others, args.pct)
            a2, c2, used = rescore(art, t), rescore(clean, t), {"all": t}
        else:
            used, pa, pc = {}, [], []
            for arch in sorted(art.architecture.unique()):
                t = calibrate(others[others.architecture == arch], args.pct); used[arch] = t
                pa.append(rescore(art[art.architecture == arch], t)); pc.append(rescore(clean[clean.architecture == arch], t))
            a2, c2 = pd.concat(pa), pd.concat(pc)
        br = benefit_ratio(a2, n_boot=2000, seed=0, clean_df=c2)
        fail_c = ~c2.gate_overall_pass
        rows.append({"test_run": test, "calibration": scope,
                     "GDR": round(float((~a2.gate_overall_pass).mean()), 3),
                     "FPR": round(float(fail_c.mean()), 3),
                     "FPR_ctgan": round(float(fail_c[c2.architecture == "ctgan"].mean()), 3),
                     "FPR_gaussian_copula": round(float(fail_c[c2.architecture == "gaussian_copula"].mean()), 3),
                     "BR": round(br["br"], 2), "BR_ci_lo": round(br.get("ci_lo", np.nan), 2), "BR_ci_hi": round(br.get("ci_hi", np.nan), 2),
                     **{f"GDR_{k}": round(float(v), 2) for k, v in (~a2.gate_overall_pass).groupby(a2.condition).mean().items()}})
        limits[f"{test}|{scope}"] = used

out = Path(args.out); out.mkdir(exist_ok=True)
res = pd.DataFrame(rows)
res.to_csv(out / "recalibration_results.csv", index=False)
json.dump(limits, open(out / "recalibrated_thresholds.json", "w"), indent=1)
pd.set_option("display.width", 200)
print(res[["test_run", "calibration", "GDR", "FPR", "FPR_ctgan", "FPR_gaussian_copula", "BR", "BR_ci_lo", "BR_ci_hi"]].to_string(index=False))
print(f"\nwritten to {out}/recalibration_results.csv and recalibrated_thresholds.json")
