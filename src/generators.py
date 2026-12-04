# SDV synthesiser wrappers plus the compute pilot.
from __future__ import annotations

import pickle
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd


# seeding
def seed_everything(seed: int) -> None:
    # Seed every RNG an SDV fit can touch: Python, NumPy's global state and torch.
    seed = int(seed) % (2**32 - 1)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
    except ImportError:  # Gaussian Copula needs no torch
        pass


def _fingerprint(architecture: str, cfg, seed: int, n_rows: int) -> dict:
    # What a cached generator was fitted with — a mismatch forces a refit.
    fp = {"architecture": architecture, "seed": int(seed), "train_rows": int(n_rows)}
    if architecture == "ctgan":
        c = cfg["generators"]["ctgan"]
        fp.update(epochs=int(c["epochs"]), batch_size=int(c["batch_size"]))
    return fp


TABLE = "loans"


def _sdv_major() -> int:
    import sdv

    return int(str(sdv.__version__).split(".")[0])


def _fit(syn, df: pd.DataFrame) -> None:
    # SDV 2.x fits on {table: df}; 1.x on the DataFrame itself.
    syn.fit({TABLE: df} if _sdv_major() >= 2 else df)


def _sample(syn, n_rows: int) -> pd.DataFrame:
    # SDV 2.x returns {table: df}; 1.x returns the DataFrame.
    try:
        out = syn.sample(num_rows=n_rows)
    except TypeError:  # very old signature
        out = syn.sample(n_rows)
    return next(iter(out.values())) if isinstance(out, dict) else out


def _metadata(df: pd.DataFrame):
    # Build SDV metadata across API versions.
    from sdv import metadata as sm

    if hasattr(sm, "Metadata"):
        M = sm.Metadata
        if hasattr(M, "detect_from_dataframes"):
            return M.detect_from_dataframes({TABLE: df})
        if hasattr(M, "detect_from_dataframe"):
            return M.detect_from_dataframe(data=df, table_name=TABLE)
    md = sm.SingleTableMetadata()
    md.detect_from_dataframe(df)
    return md


def build_synthesiser(architecture: str, df: pd.DataFrame, cfg, seed: int = 0):
    md = _metadata(df)
    if architecture == "ctgan":
        from sdv.single_table import CTGANSynthesizer

        c = cfg["generators"]["ctgan"]
        return CTGANSynthesizer(
            md,
            epochs=int(c["epochs"]),
            batch_size=int(c["batch_size"]),
            verbose=bool(c.get("verbose", False)),
            enforce_min_max_values=True,
        )
    if architecture == "gaussian_copula":
        from sdv.single_table import GaussianCopulaSynthesizer

        return GaussianCopulaSynthesizer(md, enforce_min_max_values=True)
    raise ValueError(f"unknown architecture: {architecture}")


def fit_generator(architecture: str, train_df: pd.DataFrame, cfg, cache: Path | None = None,
                  seed: int = 0, logger=None):
    # Fit (or load) one generator.
    fp = _fingerprint(architecture, cfg, seed, len(train_df))
    if cache and cache.exists():
        with open(cache, "rb") as f:
            blob = pickle.load(f)
        if isinstance(blob, dict) and blob.get("fingerprint") == fp:
            if logger:
                logger.info(f"loading cached generator  {cache.name}")
            return blob["synthesiser"], 0.0
        if logger:
            logger.info(f"cached generator {cache.name} was fitted with different "
                        "settings or no recorded seed - refitting")

    seed_everything(seed)
    syn = build_synthesiser(architecture, train_df, cfg, seed=seed)
    t0 = time.time()
    _fit(syn, train_df)
    dt = time.time() - t0

    if cache:
        cache.parent.mkdir(parents=True, exist_ok=True)
        with open(cache, "wb") as f:
            pickle.dump({"synthesiser": syn, "fingerprint": fp}, f)
    if logger:
        logger.info(f"fitted {architecture} in {dt/60:.1f} min")
    return syn, dt


def sample_replicates(syn, n_rows: int, replicates: int, seed: int = 0) -> list[pd.DataFrame]:
    # Draw `replicates` synthetic datasets from one fitted generator.
    seed_everything(seed)
    if hasattr(syn, "_set_random_state"):  # SDV 1.x: seeds the model's own RNGs
        syn._set_random_state(int(seed) % (2**31 - 1))
    out = []
    for r in range(replicates):
        out.append(_sample(syn, n_rows))
    return out


# pilot
def compute_pilot(cfg, train_df: pd.DataFrame, logger=None) -> dict:
    # timing run — extrapolate to 50k/100 epochs and recommend.
    import numpy as np

    pcfg = cfg["pilot"]
    rows = []
    for n in pcfg["sample_sizes"]:
        for ep in pcfg["epochs"]:
            sub = train_df.sample(n=min(n, len(train_df)), random_state=0)
            c = dict(cfg)
            c["generators"] = dict(cfg["generators"])
            c["generators"]["ctgan"] = dict(cfg["generators"]["ctgan"], epochs=ep, verbose=False)
            seed_everything(cfg["seed"])
            t0 = time.time()
            syn = build_synthesiser("ctgan", sub, c)
            _fit(syn, sub)
            dt = time.time() - t0
            rows.append({"rows": len(sub), "epochs": ep, "seconds": dt})
            if logger:
                logger.info(f"pilot  n={len(sub):>6,}  epochs={ep:>3}  {dt/60:5.1f} min")

    df = pd.DataFrame(rows)
    work = (df["rows"] * df["epochs"]).to_numpy(float)
    sec = df["seconds"].to_numpy(float)
    rate = float(np.sum(work * sec) / np.sum(work * work))  # least squares, no intercept

    planned_work = cfg["generators"]["sample_n"] * cfg["generators"]["ctgan"]["epochs"]
    projected_h = rate * planned_work / 3600.0
    budget = float(pcfg["budget_hours_per_fit"])

    rec = "within budget"
    if projected_h > budget:
        halved = rate * cfg["generators"]["sample_n"] * 50 / 3600.0
        rec = (
            f"exceeds budget ({projected_h:.1f}h vs {budget}h); "
            f"50 epochs ~{halved:.1f}h; 50 epochs and 25k sample ~{halved/2:.1f}h"
        )

    return {
        "measurements": rows,
        "seconds_per_row_epoch": rate,
        "projected_hours_per_ctgan_fit": projected_h,
        "budget_hours": budget,
        "within_budget": bool(projected_h <= budget),
        "recommendation": rec,
        "note": "26 cells x 1 fit per architecture; CTGAN dominates total runtime.",
    }
