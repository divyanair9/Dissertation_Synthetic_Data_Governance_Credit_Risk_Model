# Preprocessing, frozen target definition and the three disjoint partitions.
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .config import Config, derive_seed, resolve, write_json

GRADE_ORDER = list("ABCDEFG")


# cleaning
def _is_texty(s: pd.Series) -> bool:
    # True for object OR the pandas>=3 'str' dtype.
    return not pd.api.types.is_numeric_dtype(s)


def _clean_percent(s: pd.Series) -> pd.Series:
    if _is_texty(s):
        s = s.astype("string").str.replace("%", "", regex=False).str.strip()
    return pd.to_numeric(s, errors="coerce")


def _clean_term(s: pd.Series) -> pd.Series:
    if _is_texty(s):
        return pd.to_numeric(
            s.astype("string").str.extract(r"(\d+)", expand=False), errors="coerce"
        )
    return pd.to_numeric(s, errors="coerce")


def _clean_emp_length(s: pd.Series) -> pd.Series:
    # '< 1 year' -> 0, '10+ years' -> 10, '3 years' -> 3.
    if not _is_texty(s):
        return pd.to_numeric(s, errors="coerce")
    t = s.astype("string").str.strip()
    out = pd.Series(np.nan, index=s.index, dtype=float)
    out[t.str.startswith("<")] = 0.0
    out[t.str.startswith("10+")] = 10.0
    mid = out.isna()
    out[mid] = pd.to_numeric(
        t[mid].str.extract(r"(\d+)", expand=False), errors="coerce"
    ).astype(float)
    return out


def load_and_clean(cfg: Config, raw_path: Path | None = None) -> pd.DataFrame:
    # Read the raw LendingClub export and apply preprocessing.
    path = Path(raw_path) if raw_path else resolve(cfg, "raw_csv")
    dcfg = cfg["data"]

    usecols = [
        "loan_amnt", "funded_amnt", "term", "int_rate", "annual_inc",
        "dti", "emp_length", "grade", "home_ownership", "loan_status",
    ]
    df = pd.read_csv(path, usecols=lambda c: c in usecols, low_memory=False)

    # frozen target: Charged Off = 1, Fully Paid = 0, everything else dropped
    status = df["loan_status"].astype(str).str.strip()
    is_def = status.isin(dcfg["target_default_statuses"])
    is_non = status.isin(dcfg["target_nondefault_statuses"])
    keep = is_def | is_non
    dropped_statuses = (
        status[~keep].value_counts().to_dict() if (~keep).any() else {}
    )
    df = df.loc[keep].copy()
    df[dcfg["target"]] = is_def.loc[keep].astype(int).to_numpy()
    df = df.drop(columns=["loan_status"])

    # type coercion
    df["int_rate"] = _clean_percent(df["int_rate"])
    df["term"] = _clean_term(df["term"])
    df["emp_length"] = _clean_emp_length(df["emp_length"])
    for c in ("loan_amnt", "funded_amnt", "annual_inc", "dti"):
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    # grade as ordinal — needed for the pre-registered dependency pair
    df["grade"] = df["grade"].astype(str).str.strip().str.upper()
    df["grade_ord"] = df["grade"].map({g: i + 1 for i, g in enumerate(GRADE_ORDER)})

    # imputation: median for continuous, mode for categorical
    cont = [c for c in dcfg["continuous_features"] if c in df.columns]
    cont += [c for c in ("term", "emp_length", "grade_ord", "funded_amnt") if c in df.columns]
    cats = [c for c in dcfg["categorical_features"] if c in df.columns and _is_texty(df[c])]

    # a column that parsed to all-NaN means the cleaner misread the format.
    all_nan = [c for c in cont if df[c].isna().all()]
    if all_nan:
        raise ValueError(
            f"these columns parsed to all-NaN: {all_nan}. The raw format is not what "
            "the cleaner expects — inspect the CSV before imputing over it."
        )

    impute_log = {}
    for c in cont:
        n_missing = int(df[c].isna().sum())
        if n_missing:
            v = float(df[c].median())
            df[c] = df[c].fillna(v)
            impute_log[c] = {"method": "median", "value": v, "n_filled": n_missing}
    for c in cats:
        n_missing = int(df[c].isna().sum())
        if n_missing:
            v = df[c].mode(dropna=True).iloc[0]
            df[c] = df[c].fillna(v)
            impute_log[c] = {"method": "mode", "value": str(v), "n_filled": n_missing}
        df[c] = df[c].astype(str)

    df = df.reset_index(drop=True)
    df.attrs["dropped_statuses"] = dropped_statuses
    df.attrs["impute_log"] = impute_log
    return df


# partitions
def make_partitions(cfg: Config, df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    # Three disjoint, stratified partitions.
    dcfg = cfg["data"]
    rng = np.random.default_rng(derive_seed(cfg["seed"], "partition"))
    target = dcfg["target"]

    sizes = {
        "generation": int(dcfg["generation_n"]),
        "real_train": int(dcfg["real_train_n"]),
        "test": int(dcfg["test_n"]),
    }
    if sum(sizes.values()) > len(df):
        raise ValueError(
            f"need {sum(sizes.values()):,} rows for the three partitions "
            f"but only {len(df):,} survive preprocessing"
        )

    # stratified: draw each partition preserving the observed default rate
    idx_by_class = {
        c: rng.permutation(df.index[df[target] == c].to_numpy())
        for c in (0, 1)
    }
    rate = float(df[target].mean())
    cursor = {0: 0, 1: 0}
    parts: dict[str, pd.DataFrame] = {}

    for name, n in sizes.items():
        n1 = int(round(n * rate))
        n0 = n - n1
        take = []
        for c, k in ((0, n0), (1, n1)):
            a, b = cursor[c], cursor[c] + k
            if b > len(idx_by_class[c]):
                raise ValueError(f"ran out of class-{c} rows building '{name}'")
            take.append(idx_by_class[c][a:b])
            cursor[c] = b
        sel = rng.permutation(np.concatenate(take))
        parts[name] = df.loc[sel].reset_index(drop=True)

    return parts


def model_frame(cfg: Config, df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    # One-hot encode categoricals and return (X, y) ready for XGBoost.
    dcfg = cfg["data"]
    target = dcfg["target"]
    cont = [c for c in dcfg["continuous_features"] if c in df.columns]
    extra = [c for c in ("term", "emp_length", "grade_ord") if c in df.columns]
    # use _is_texty: under pandas >= 3, text columns are not `object` dtype
    cats = [c for c in dcfg["categorical_features"] if c in df.columns and _is_texty(df[c])]

    X = pd.get_dummies(df[cont + extra + cats], columns=cats, drop_first=False)
    y = df[target].astype(int)
    return X, y


def align_columns(X: pd.DataFrame, reference: list[str]) -> pd.DataFrame:
    # Force X onto the reference column set — synthetic data may miss a level.
    missing = [c for c in reference if c not in X.columns]
    if missing:
        X = X.copy()
        for c in missing:
            X[c] = 0
    return X[reference]


def run(cfg: Config, raw_path: Path | None = None) -> dict:
    # Preprocess, partition and save the outputs.
    out = resolve(cfg, "partitions")
    df = load_and_clean(cfg, raw_path)

    baseline_rate = float(df[cfg["data"]["target"]].mean())
    parts = make_partitions(cfg, df)

    for name, part in parts.items():
        part.to_parquet(out / f"{name}.parquet", index=False)

    frozen = {
        "default_definition": {
            "default": cfg["data"]["target_default_statuses"],
            "non_default": cfg["data"]["target_nondefault_statuses"],
            "excluded": "all other loan_status values (outcome not yet observed)",
        },
        "rows_after_preprocessing": int(len(df)),
        "observed_default_rate": baseline_rate,
        "dropped_status_counts": df.attrs.get("dropped_statuses", {}),
        "imputation": df.attrs.get("impute_log", {}),
        "partition_sizes": {k: int(len(v)) for k, v in parts.items()},
        "partition_default_rates": {
            k: float(v[cfg["data"]["target"]].mean()) for k, v in parts.items()
        },
        "FROZEN": "Do not regenerate: all severities reference this rate.",
    }
    write_json(frozen, out / "target_definition.json")
    return frozen
