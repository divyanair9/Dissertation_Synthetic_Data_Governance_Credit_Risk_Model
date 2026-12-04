# Config loading and run-wide utilities.
from __future__ import annotations

import hashlib
import json
import logging
import random
from pathlib import Path
from typing import Any

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent


class Config(dict):
    # Dict with attribute access and dotted lookup.

    def __getattr__(self, k: str) -> Any:
        try:
            v = self[k]
        except KeyError as e:
            raise AttributeError(k) from e
        return Config(v) if isinstance(v, dict) else v

    def get_path(self, dotted: str, default=None):
        cur: Any = self
        for part in dotted.split("."):
            if not isinstance(cur, dict) or part not in cur:
                return default
            cur = cur[part]
        return cur


def load_config(path: str | Path | None = None) -> Config:
    path = Path(path) if path else ROOT / "config.yaml"
    with open(path) as f:
        cfg = Config(yaml.safe_load(f))
    for key in ("interim", "partitions", "synthetic", "results", "figures"):
        (ROOT / cfg["paths"][key]).mkdir(parents=True, exist_ok=True)
    return cfg


def resolve(cfg: Config, key: str) -> Path:
    # Absolute path for a configured directory or file.
    return ROOT / cfg["paths"][key]


def derive_seed(master: int, *tags: str | int) -> int:
    # Deterministic per-run seed.
    h = hashlib.sha256(f"{master}|{'|'.join(map(str, tags))}".encode()).hexdigest()
    return int(h[:8], 16)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2**32 - 1))


def setup_logging(name: str = "mrp", level: int = logging.INFO) -> logging.Logger:
    logging.basicConfig(
        level=level,
        format="%(asctime)s  %(levelname)-7s  %(message)s",
        datefmt="%H:%M:%S",
    )
    return logging.getLogger(name)


def write_json(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    def enc(o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, Path):
            return str(o)
        raise TypeError(f"not serialisable: {type(o)}")

    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=enc)


def read_json(path: Path) -> Any:
    with open(path) as f:
        return json.load(f)
