#!/usr/bin/env python3
# SHAP diagnostics.
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import derive_seed, load_config, read_json, resolve, setup_logging, write_json
from src.data import align_columns, model_frame
from src.downstream import TailSet, fit_and_evaluate


def mean_abs_shap(model, X: pd.DataFrame) -> dict:
    import shap

    expl = shap.TreeExplainer(model)
    vals = expl.shap_values(X)
    if isinstance(vals, list):
        vals = vals[1]
    return dict(zip(X.columns, np.abs(vals).mean(axis=0)))


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    log = setup_logging()
    cfg = load_config(args.config)
    P, S, R = (resolve(cfg, k) for k in ("partitions", "synthetic", "results"))

    real_train = pd.read_parquet(P / "real_train.parquet")
    test = pd.read_parquet(P / "test.parquet")
    bl = read_json(R / "real_baseline.json")
    feature_columns = bl["feature_columns"]
    tail_set = TailSet(indices=np.array(bl["tail_indices"]),
                       pct=cfg["downstream"]["expected_loss"]["tail_pct"])

    Xte, _ = model_frame(cfg, test)
    Xte = align_columns(Xte, feature_columns)
    sample = Xte.sample(n=min(5000, len(Xte)), random_state=0)

    # reference attribution from the real-data model
    log.info("SHAP on the real-data baseline ...")
    _, base_model = fit_and_evaluate(cfg, real_train, test, feature_columns,
                                     seed=derive_seed(cfg["seed"], "shap_base"),
                                     return_model=True)
    base_shap = mean_abs_shap(base_model, sample)

    out = {"real_baseline": base_shap, "conditions": {}}

    for arch in cfg["generators"]["architectures"]:
        for cond in ("diversity_loss", "tail_truncation",
                     "tail_overrepresentation", "dependency_distortion"):
            sev = cfg["artefacts"][cond]["severities"][-1]  # high severity
            f = S / f"synth_{arch}_{cond}_{sev}_rep0.parquet"
            if not f.exists():
                log.warning(f"missing {f.name}")
                continue
            syn = pd.read_parquet(f)
            _, model = fit_and_evaluate(cfg, syn, test, feature_columns,
                                        seed=derive_seed(cfg["seed"], "shap", arch, cond),
                                        return_model=True)
            sv = mean_abs_shap(model, sample)
            shift = {k: float(sv.get(k, 0) - base_shap.get(k, 0)) for k in base_shap}
            ranked = sorted(shift.items(), key=lambda kv: -abs(kv[1]))[:8]
            out["conditions"][f"{arch}|{cond}|{sev}"] = {
                "mean_abs_shap": sv, "shift_vs_baseline": shift,
                "top_shifted_features": ranked,
            }
            log.info(f"{arch:<16} {cond:<26} top shifts: "
                     + ", ".join(f"{k} {v:+.4f}" for k, v in ranked[:3]))

    write_json(out, R / "shap_diagnostics.json")
    log.info(f"written to {R / 'shap_diagnostics.json'}")


if __name__ == "__main__":
    main()
