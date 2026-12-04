#!/usr/bin/env python3
# Preprocess the data, freeze the target definition and build three partitions.
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import data
from src.config import load_config, resolve, setup_logging


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=None, help="path to the LendingClub CSV")
    ap.add_argument("--config", default=None)
    args = ap.parse_args()

    log = setup_logging()
    cfg = load_config(args.config)

    out = resolve(cfg, "partitions")
    if (out / "target_definition.json").exists():
        log.warning("target_definition.json already exists.")
        if not sys.stdin.isatty():
            log.warning("keeping the existing frozen target.")
            return
        if input("rebuild anyway? [y/N] ").strip().lower() != "y":
            return

    log.info("loading and cleaning the raw dataset ...")
    frozen = data.run(cfg, Path(args.raw) if args.raw else None)

    log.info(f"rows after preprocessing : {frozen['rows_after_preprocessing']:,}")
    log.info(f"FROZEN default rate      : {frozen['observed_default_rate']:.6f}  "
             f"({frozen['observed_default_rate']*100:.3f}%)")
    for k, v in frozen["partition_sizes"].items():
        log.info(f"  {k:<12} {v:>8,}   default rate "
                 f"{frozen['partition_default_rates'][k]:.6f}")
    log.info(f"written to {out}")


if __name__ == "__main__":
    main()
