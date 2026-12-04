#!/usr/bin/env python3
# Compute pilot: projected CTGAN runtime.
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import load_config, resolve, setup_logging, write_json
from src.generators import compute_pilot


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    log = setup_logging()
    cfg = load_config(args.config)

    gen = pd.read_parquet(resolve(cfg, "partitions") / "generation.parquet")
    log.info(f"pilot on the generation partition ({len(gen):,} rows)")

    res = compute_pilot(cfg, gen, logger=log)

    out = resolve(cfg, "results") / "compute_pilot.json"
    write_json(res, out)

    log.info(f"projected CTGAN fit at 50k/100ep : {res['projected_hours_per_ctgan_fit']:.2f} h")
    log.info(f"budget per fit                   : {res['budget_hours']:.2f} h")
    log.info(f"26 CTGAN fits would take         : "
             f"{res['projected_hours_per_ctgan_fit']*26:.1f} h")
    log.info(res["recommendation"])
    log.info(f"written to {out}")


if __name__ == "__main__":
    main()
