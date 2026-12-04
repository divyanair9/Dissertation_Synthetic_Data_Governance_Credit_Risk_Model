#!/usr/bin/env python3
# Real-data baseline, clean synthetic baselines and gate calibration.
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import derive_seed, load_config, read_json, resolve, setup_logging, write_json
from src.downstream import build_real_baseline, fit_and_evaluate
from src.fidelity import FrechetScorer, MMDScorer
from src.gates import apply_gate, calibrate_thresholds, flatten_gate
from src.generators import fit_generator, sample_replicates


def fidelity_features(cfg, df) -> list[str]:
    feats = [c for c in cfg["data"]["continuous_features"] if c in df.columns]
    for extra in ("grade_ord", "term", "emp_length"):
        if extra in df.columns:
            feats.append(extra)
    return feats


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    log = setup_logging()
    cfg = load_config(args.config)
    P, S, R = (resolve(cfg, k) for k in ("partitions", "synthetic", "results"))

    gen = pd.read_parquet(P / "generation.parquet")
    real_train = pd.read_parquet(P / "real_train.parquet")
    test = pd.read_parquet(P / "test.parquet")
    frozen = read_json(P / "target_definition.json")
    base_rate = frozen["observed_default_rate"]

    # real baseline
    log.info("fitting the real-data baseline and freezing the tail set ...")
    bl, bl_model, feature_columns, tail_set = build_real_baseline(
        cfg, real_train, test, seed=derive_seed(cfg["seed"], "real_baseline")
    )
    log.info(f"  baseline AUC {bl['auc']:.4f}   Gini {bl['gini']:.4f}   "
             f"mean EL {bl['mean_el']:,.2f}")
    log.info(f"  tail set frozen: top {len(tail_set.indices):,} test loans "
             f"by baseline PD x LGD x EAD")

    # replicate fits of the real baseline
    clean_rows = []
    for r in range(cfg["generators"]["replicates"]):
        m = fit_and_evaluate(cfg, real_train, test, feature_columns, bl, tail_set,
                             seed=derive_seed(cfg["seed"], "real_rep", r))
        clean_rows.append({"source": "real_baseline", "replicate": r, **m})

    write_json({"baseline": bl, "tail_indices": tail_set.indices.tolist(),
                "feature_columns": feature_columns}, R / "real_baseline.json")

    # fidelity scorers (frozen)
    feats = fidelity_features(cfg, gen)
    log.info(f"freezing MMD bandwidths and Frechet scaling on {len(feats)} features")
    fcfg = cfg["fidelity"]
    mmd = MMDScorer(feats, subsample=fcfg["mmd"]["subsample"],
                    n_draws=fcfg["mmd"]["n_draws"],
                    seed=derive_seed(cfg["seed"], "mmd")).fit(gen)
    frechet = FrechetScorer(feats, eps=fcfg["frechet"]["eps"]).fit(gen)

    # clean synthetic baselines
    n_draws = int(cfg["gates"]["calibration"]["n_clean_draws"])
    n_eval = int(cfg["generators"]["replicates"])
    calib_frames, eval_frames = [], {}

    for arch in cfg["generators"]["architectures"]:
        log.info(f"fitting clean baseline generator: {arch}")
        syn, secs = fit_generator(
            arch, gen, cfg, cache=S / f"gen_clean_{arch}.pkl",
            seed=derive_seed(cfg["seed"], "clean", arch), logger=log,
        )
        frames = sample_replicates(syn, cfg["generators"]["sample_n"], n_draws + n_eval,
                                   seed=derive_seed(cfg["seed"], "clean_s", arch))
        calib_frames.extend(frames[:n_draws])
        eval_frames[arch] = frames[n_draws:]
        for i, f in enumerate(eval_frames[arch]):
            f.to_parquet(S / f"clean_{arch}_rep{i}.parquet", index=False)

    # calibrate gates
    log.info(f"calibrating gate thresholds on {len(calib_frames)} clean draws "
             f"(p{cfg['gates']['calibration']['percentile']}) ...")
    th = calibrate_thresholds(cfg, calib_frames, gen, mmd, frechet,
                              real_baseline_auc=bl["auc"], baseline_default_rate=base_rate)
    write_json(th.to_dict(), R / "gate_thresholds.json")

    # held-out clean draws: downstream + gates
    clean_results = []
    for arch, frames in eval_frames.items():
        for i, f in enumerate(frames):
            m = fit_and_evaluate(cfg, f, test, feature_columns, bl, tail_set,
                                 seed=derive_seed(cfg["seed"], "clean_ds", arch, i))
            g = apply_gate(cfg, f, gen, th, mmd, frechet, tstr_auc=m["auc"],
                           seed=derive_seed(cfg["seed"], "clean_gate", arch, i))
            clean_results.append({"source": "clean_synthetic", "architecture": arch,
                                  "replicate": i, **m, **flatten_gate(g)})
            log.info(f"  clean {arch} rep {i}  AUC {m['auc']:.4f}  "
                     f"gate {'PASS' if g['overall_pass'] else 'FAIL ' + '|'.join(g['failed_gates'])}")

    pd.DataFrame(clean_results + clean_rows).to_csv(R / "clean_baseline_metrics.csv", index=False)
    cr = pd.DataFrame(clean_results)
    log.info(f"  held-out clean FPR {(~cr.gate_overall_pass).mean():.0%} "
             f"({(~cr.gate_overall_pass).sum()} of {len(cr)})")

    log.info(f"  MMD max threshold  {th.mmd_max:.6g}")
    log.info(f"  Frechet threshold  {th.frechet:.6g}")
    log.info(f"  default ratio band {th.default_ratio_lo}-{th.default_ratio_hi}")
    log.info(f"  TSTR AUC tolerance {th.auc_tolerance} below {th.real_baseline_auc:.4f}")


if __name__ == "__main__":
    main()
