#!/usr/bin/env python3
# Analysis and the H1-H4 verdicts.
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.analysis import run_all
from src.config import load_config, resolve, setup_logging, write_json


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    log = setup_logging()
    cfg = load_config(args.config)
    R = resolve(cfg, "results")

    df = pd.read_csv(R / "experiment_rows.csv")
    clean = pd.read_csv(R / "clean_baseline_metrics.csv")
    # FPR and the clean side of BR use the clean synthetic draws only
    if "source" in clean.columns:
        clean = clean[clean["source"] == "clean_synthetic"].copy()
    if "gate_overall_pass" not in clean.columns or clean["gate_overall_pass"].isna().any():
        raise SystemExit(
            "clean_baseline_metrics.csv has no gate results for the clean synthetic "
            "draws, so FPR cannot be measured."
        )
    clean["gate_overall_pass"] = clean["gate_overall_pass"].astype(bool)

    log.info(f"{len(df)} artefact rows, {len(clean)} clean rows")
    res = run_all(df, clean, cfg)
    write_json(res, R / "analysis.json")

    th = cfg["analysis"]["thresholds"]
    P = log.info
    P("H1  severity relationship")
    m = res["h1"]["monotonicity"]
    b = res["h1"]["beta_auc_overall"]
    P(f"    monotonic increasing : {m.get('monotonic_increasing')}  "
      f"(spearman {m.get('spearman_rho', float('nan')):+.3f})")
    P(f"    beta_AUC             : {b.get('slope', float('nan')):+.5f}  "
      f"[{b.get('ci_lo', float('nan')):+.5f}, {b.get('ci_hi', float('nan')):+.5f}]")

    P("H2  tail sensitivity  (tail conditions only)")
    h2 = res["h2"]
    P(f"    mean |dTailEL%|      : {h2.get('mean_abs_delta_tail_el_pct', float('nan')):.2f}%")
    P(f"    mean |dEL%|          : {h2.get('mean_abs_delta_el_pct', float('nan')):.2f}%")
    P(f"    ratio                : {h2.get('ratio', float('nan')):.2f}x   "
      f"sign test p {h2.get('sign_test_p')}  "
      f"(tail larger in {h2.get('n_tail_larger')} of {h2.get('n')})")

    P("H3  hidden dependency distortion")
    h3 = res["h3"]
    P(f"    HRDR (pass MMD, fail Frechet) : {h3.get('hrdr', float('nan')):.2%}")
    P(f"    mean |dEL%| on dependency     : {h3.get('mean_abs_delta_el_pct', float('nan')):.2f}%")
    if h3.get("by_severity"):
        P(f"    by severity                   : "
          + "  ".join(f"{k}:{v:.0%}" for k, v in h3["by_severity"].items()))

    P("H4  governance effectiveness")
    gp, br = res["h4"]["gate_performance"], res["h4"]["benefit_ratio"]
    P(f"    GDR {gp.get('gdr', float('nan')):.2%}  (target >= {th['gdr_min']:.0%})"
      f"    FPR {gp.get('fpr', float('nan')):.2%}  (target <= {th['fpr_max']:.0%})")
    P(f"    Benefit Ratio        : {br.get('br', float('nan')):.2f}  "
      f"[{br.get('ci_lo', float('nan')):.2f}, {br.get('ci_hi', float('nan')):.2f}]  "
      f"(target >= {th['br_min']})")
    if gp.get("gdr_by_severity_level"):
        P(f"    GDR by sev. level    : "
          + "  ".join(f"L{k}:{v:.0%}" for k, v in gp["gdr_by_severity_level"].items()))
    if gp.get("fpr_by_architecture"):
        P(f"    FPR by architecture  : "
          + "  ".join(f"{k}:{v:.0%}" for k, v in gp["fpr_by_architecture"].items()))

    for h, v in res["verdicts"].items():
        P(f"  {h}  {'SUPPORTED' if v['supported'] else 'NOT SUPPORTED':<14} {v['claim']}")

    # per-condition results table
    agg = (df.groupby(["architecture", "condition", "severity"])
             .agg(n=("auc", "size"), auc=("auc", "mean"),
                  abs_delta_el_pct=("abs_delta_el_pct", "mean"),
                  abs_delta_tail_el_pct=("abs_delta_tail_el_pct", "mean"),
                  delta_gini=("delta_gini", "mean"),
                  gate_pass_rate=("gate_overall_pass", "mean"))
             .round(4).reset_index())
    agg.to_csv(R / "table_results_by_condition.csv", index=False)
    log.info(f"analysis.json and table_results_by_condition.csv written to {R}")


if __name__ == "__main__":
    main()
