#!/usr/bin/env python3
# Main experiment: 24 artefact cells, gates and downstream models.
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.artefacts import apply_artefact
from src.config import derive_seed, load_config, read_json, resolve, setup_logging, write_json
from src.downstream import TailSet, fit_and_evaluate
from src.fidelity import FrechetScorer, MMDScorer
from src.gates import GateThresholds, apply_gate, flatten_gate
from src.generators import fit_generator, sample_replicates

CONDITIONS = {
    "diversity_loss": "diversity_loss",
    "tail_truncation": "tail_truncation",
    "tail_overrepresentation": "tail_overrepresentation",
    "dependency_distortion": "dependency_distortion",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--condition", choices=list(CONDITIONS), default=None)
    ap.add_argument("--architecture", default=None)
    ap.add_argument("--dry-run", action="store_true", help="list the cells and exit")
    ap.add_argument("--config", default=None)
    args = ap.parse_args()

    log = setup_logging()
    cfg = load_config(args.config)
    P, S, R = (resolve(cfg, k) for k in ("partitions", "synthetic", "results"))

    gen = pd.read_parquet(P / "generation.parquet")
    test = pd.read_parquet(P / "test.parquet")
    frozen = read_json(P / "target_definition.json")
    base_rate = frozen["observed_default_rate"]

    bl_blob = read_json(R / "real_baseline.json")
    baseline, feature_columns = bl_blob["baseline"], bl_blob["feature_columns"]
    import numpy as np
    tail_set = TailSet(indices=np.array(bl_blob["tail_indices"]),
                       pct=cfg["downstream"]["expected_loss"]["tail_pct"])
    th = GateThresholds.from_dict(read_json(R / "gate_thresholds.json"))

    feats = [c for c in cfg["data"]["continuous_features"] if c in gen.columns]
    for e in ("grade_ord", "term", "emp_length"):
        if e in gen.columns:
            feats.append(e)
    fcfg = cfg["fidelity"]
    mmd = MMDScorer(feats, subsample=fcfg["mmd"]["subsample"], n_draws=fcfg["mmd"]["n_draws"],
                    seed=derive_seed(cfg["seed"], "mmd")).fit(gen)
    frechet = FrechetScorer(feats, eps=fcfg["frechet"]["eps"]).fit(gen)

    # the cell grid
    archs = [args.architecture] if args.architecture else cfg["generators"]["architectures"]
    conds = [args.condition] if args.condition else list(CONDITIONS)
    cells = [
        (a, c, s)
        for a in archs for c in conds
        for s in cfg["artefacts"][c]["severities"]
    ]
    log.info(f"{len(cells)} generator fits x {cfg['generators']['replicates']} replicates "
             f"= {len(cells)*cfg['generators']['replicates']} downstream models")
    if args.dry_run:
        for a, c, s in cells:
            log.info(f"  {a:<16} {c:<26} severity {s}")
        return

    rows_path = R / "experiment_rows.csv"
    done = set()
    if rows_path.exists():
        prev = pd.read_csv(rows_path)
        done = set(zip(prev.architecture, prev.condition, prev.severity, prev.replicate))
        log.info(f"resuming — {len(done)} rows already complete")

    rows, meta_all = [], {}
    for a, c, s in cells:
        if all((a, c, s, r) in done for r in range(cfg["generators"]["replicates"])):
            log.info(f"skip  {a} / {c} / {s}  (complete)")
            continue

        log.info(f"CELL  {a} / {c} / severity {s}")
        seed = derive_seed(cfg["seed"], a, c, s)

        injected, meta = apply_artefact(c, gen, s, cfg, seed, base_rate)
        meta_all[f"{a}|{c}|{s}"] = meta
        log.info(f"      injected: {meta.get('rows_out'):,} rows  "
                 + (f"realised {meta.get('realised_severity'):.3f}"
                    if "realised_severity" in meta else ""))

        syn, _ = fit_generator(a, injected, cfg,
                               cache=S / f"gen_{a}_{c}_{s}.pkl", seed=seed, logger=log)
        frames = sample_replicates(syn, cfg["generators"]["sample_n"],
                                   cfg["generators"]["replicates"], seed=seed)

        for r, frame in enumerate(frames):
            if (a, c, s, r) in done:
                continue
            if r == 0:  # keep one draw per cell for the SHAP step
                frame.to_parquet(S / f"synth_{a}_{c}_{s}_rep0.parquet", index=False)
            ds = fit_and_evaluate(cfg, frame, test, feature_columns, baseline, tail_set,
                                  seed=derive_seed(seed, "ds", r))
            gate = apply_gate(cfg, frame, gen, th, mmd, frechet,
                              tstr_auc=ds["auc"], seed=derive_seed(seed, "gate", r))
            rows.append({
                "architecture": a, "condition": c, "severity": s, "replicate": r,
                "realised_severity": meta.get("realised_severity", s),
                **ds, **flatten_gate(gate),
            })
            log.info(f"      rep {r}  AUC {ds['auc']:.4f}  "
                     f"dEL {ds.get('delta_el_pct', float('nan')):+.2f}%  "
                     f"dTailEL {ds.get('delta_tail_el_pct', float('nan')):+.2f}%  "
                     f"gate {'PASS' if gate['overall_pass'] else 'FAIL'}")

        # write after every cell so a crash never loses a fit
        if rows:
            df = pd.DataFrame(rows)
            if rows_path.exists():
                df = pd.concat([pd.read_csv(rows_path), df], ignore_index=True)
            df.to_csv(rows_path, index=False)
            rows = []

    if meta_all:
        prev = read_json(R / "artefact_metadata.json") if (R / "artefact_metadata.json").exists() else {}
        prev.update(meta_all)
        write_json(prev, R / "artefact_metadata.json")

    log.info(f"results -> {rows_path}")


if __name__ == "__main__":
    main()
