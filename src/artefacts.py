# The four controlled artefact conditions.
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


# PSD / correlation utils
def nearest_psd_correlation(A: np.ndarray, max_iter: int = 150, tol: float = 1e-9) -> np.ndarray:
    # Nearest correlation matrix by Higham's alternating projections.
    A = np.asarray(A, dtype=float)
    if not np.all(np.isfinite(A)):
        raise ValueError(
            "correlation matrix contains NaN/inf — usually a constant or all-NaN "
            "column upstream. Fix the input rather than projecting around it."
        )
    A = (A + A.T) / 2.0
    n = A.shape[0]
    Y, S = A.copy(), np.zeros_like(A)

    for _ in range(max_iter):
        R = Y - S
        w, V = np.linalg.eigh((R + R.T) / 2.0)
        X = (V * np.clip(w, 0.0, None)) @ V.T
        S = X - R
        Y = X.copy()
        np.fill_diagonal(Y, 1.0)
        if np.linalg.norm(Y - X, ord="fro") < tol:
            break

    w, V = np.linalg.eigh((Y + Y.T) / 2.0)
    if w.min() < 0:
        Y = (V * np.clip(w, 1e-10, None)) @ V.T
    d = np.sqrt(np.clip(np.diag(Y), 1e-12, None))
    Y = Y / np.outer(d, d)
    np.fill_diagonal(Y, 1.0)
    return (Y + Y.T) / 2.0


def spearman_to_gaussian(rho_s: float) -> float:
    # Spearman rank correlation -> Gaussian copula correlation.
    return float(2.0 * np.sin(np.pi * np.clip(rho_s, -1.0, 1.0) / 6.0))


def gaussian_to_spearman(rho: float) -> float:
    return float(6.0 / np.pi * np.arcsin(np.clip(rho, -1.0, 1.0) / 2.0))


# 1. diversity loss
def inject_diversity_loss(
    df: pd.DataFrame,
    severity: float,
    continuous,
    categorical,
    k: int = 8,
    seed: int = 0,
    gamma=None,
) -> tuple[pd.DataFrame, dict]:
    # Cluster into borrower-profile modes, then strip the smallest ones.
    from kmodes.kprototypes import KPrototypes

    continuous = [c for c in continuous if c in df.columns]
    categorical = [c for c in categorical if c in df.columns]
    work = df[continuous + categorical].copy()
    for c in categorical:
        work[c] = work[c].astype(str)

    # standardise continuous so the numeric part of the distance is scale-free
    mu = work[continuous].mean()
    sd = work[continuous].std().replace(0, 1.0)
    work[continuous] = (work[continuous] - mu) / sd

    cat_idx = [work.columns.get_loc(c) for c in categorical]
    kp = KPrototypes(n_clusters=k, init="Huang", n_init=3, random_state=seed, verbose=0,
                     **({"gamma": gamma} if gamma else {}))
    labels = kp.fit_predict(work.to_numpy(dtype=object), categorical=cat_idx)
    labels = np.asarray(labels)

    sizes = pd.Series(labels).value_counts().sort_values()  # smallest first
    median_size = float(sizes.median())
    minority = [c for c, s in sizes.items() if s < median_size]  # the minority modes
    minority_mass = int(sum(sizes[c] for c in minority))
    to_remove = int(round(severity * minority_mass))

    rng = np.random.default_rng(seed)
    drop: list[int] = []
    for c in minority:  # smallest clusters go first
        if len(drop) >= to_remove:
            break
        idx = np.where(labels == c)[0]
        need = min(len(idx), to_remove - len(drop))
        drop.extend(rng.choice(idx, size=need, replace=False).tolist())

    mask = np.ones(len(df), dtype=bool)
    mask[drop] = False
    out = df.loc[mask].reset_index(drop=True)

    realised = (len(drop) / minority_mass) if minority_mass else 0.0
    meta = {
        "condition": "diversity_loss",
        "target_severity": float(severity),
        "realised_severity": float(realised),
        "k": int(k),
        "cluster_sizes": {int(c): int(s) for c, s in sizes.items()},
        "minority_clusters": [int(c) for c in minority],
        "minority_mass": minority_mass,
        "rows_removed": len(drop),
        "rows_out": int(len(out)),
    }
    return out, meta


# 2. tail truncation
def inject_tail_truncation(
    df: pd.DataFrame, severity: float, tail_variables, seed: int = 0
) -> tuple[pd.DataFrame, dict]:
    # Drop rows above the (1 - severity) percentile of any designated tail variable.
    pct = 100.0 * (1.0 - severity)
    mask = np.ones(len(df), dtype=bool)
    cuts = {}
    for v in tail_variables:
        if v not in df.columns:
            continue
        cut = float(np.percentile(df[v].to_numpy(dtype=float), pct))
        cuts[v] = cut
        mask &= df[v].to_numpy(dtype=float) <= cut

    out = df.loc[mask].reset_index(drop=True)
    return out, {
        "condition": "tail_truncation",
        "target_severity": float(severity),
        "percentile_cut": pct,
        "cuts": cuts,
        "rows_removed": int((~mask).sum()),
        "rows_out": int(len(out)),
        "realised_removal_fraction": float((~mask).mean()),
    }


# 3. tail overrepresentation
def inject_tail_overrepresentation(
    df: pd.DataFrame, multiple: float, target: str, baseline_rate: float, seed: int = 0
) -> tuple[pd.DataFrame, dict]:
    # Stratified resampling of defaults to hit `multiple` x the frozen baseline rate.
    rng = np.random.default_rng(seed)
    target_rate = min(float(multiple) * float(baseline_rate), 0.95)

    pos = df.index[df[target] == 1].to_numpy()
    neg = df.index[df[target] == 0].to_numpy()
    n_total = len(df)
    n_pos_needed = int(round(target_rate * n_total))
    n_neg_needed = n_total - n_pos_needed

    pos_sel = rng.choice(pos, size=n_pos_needed, replace=n_pos_needed > len(pos))
    neg_sel = rng.choice(neg, size=n_neg_needed, replace=n_neg_needed > len(neg))
    sel = rng.permutation(np.concatenate([pos_sel, neg_sel]))
    out = df.loc[sel].reset_index(drop=True)

    return out, {
        "condition": "tail_overrepresentation",
        "target_multiple": float(multiple),
        "baseline_rate": float(baseline_rate),
        "target_rate": float(target_rate),
        "realised_rate": float(out[target].mean()),
        "realised_multiple": float(out[target].mean() / baseline_rate) if baseline_rate else float("nan"),
        "defaults_oversampled": bool(n_pos_needed > len(pos)),
        "rows_out": int(len(out)),
    }


# 4. dependency distortion
def _normal_scores(x: np.ndarray) -> np.ndarray:
    u = stats.rankdata(x) / (len(x) + 1.0)
    return stats.norm.ppf(np.clip(u, 1e-6, 1 - 1e-6))


def inject_dependency_distortion(
    df: pd.DataFrame,
    severity: float,
    feature_pairs,
    continuous,
    seed: int = 0,
    direction: int = -1,
    carry=None,
    target: str | None = None,
) -> tuple[pd.DataFrame, dict]:
    # Perturb the copula while holding every marginal exactly fixed.
    rng = np.random.default_rng(seed)
    num = [c for c in continuous if c in df.columns]
    if target and target in df.columns and target not in num:
        num.append(target)
    carry = [c for c in (carry or []) if c in df.columns and c not in num and c != "grade"]
    n = len(df)

    # nominal categoricals -> ordinal codes, ordered by default rate
    codes, code_maps = {}, {}
    for c in carry:
        if target and target in df.columns:
            order = df.groupby(c)[target].mean().sort_values().index.tolist()
        else:
            order = sorted(df[c].astype(str).unique())
        code_maps[c] = order
        codes[c] = df[c].map({v: i for i, v in enumerate(order)}).to_numpy(dtype=float)

    cols = num + carry
    M = np.column_stack([df[c].to_numpy(dtype=float) for c in num] + [codes[c] for c in carry])

    # 1/2. empirical copula correlation
    Z = np.column_stack([_normal_scores(M[:, j]) for j in range(M.shape[1])])
    C0 = np.corrcoef(Z, rowvar=False)
    rho_s = pd.DataFrame(M, columns=cols).corr(method="spearman").to_numpy()

    # 3. target rank correlations: the original ones, with only the chosen pairs changed
    T = rho_s.copy()
    changes = {}
    for a, b in feature_pairs:
        if a not in cols or b not in cols:
            continue
        i, j = cols.index(a), cols.index(b)
        old = float(rho_s[i, j])
        new = float(np.clip(old * (1.0 + direction * severity), -0.999, 0.999))
        T[i, j] = T[j, i] = new
        changes[f"{a}|{b}"] = {"spearman_before": old, "spearman_target": new}

    # 4/5. calibrate the copula so the REALISED rank correlations hit T.
    E = rng.standard_normal((n, len(cols)))
    srt = [np.sort(M[:, j]) for j in range(len(cols))]

    def draw(Cm):
        L = np.linalg.cholesky(Cm + np.eye(len(cols)) * 1e-10)
        Zn = E @ L.T
        return np.column_stack([
            # ordinal ranks use every original value once, so each marginal is exact
            srt[j][stats.rankdata(Zn[:, j], method="ordinal").astype(int) - 1]
            for j in range(len(cols))
        ])

    G = C0.copy()
    for i, j in [(cols.index(a), cols.index(b)) for a, b in feature_pairs if a in cols and b in cols]:
        g_old, g_new = spearman_to_gaussian(rho_s[i, j]), spearman_to_gaussian(T[i, j])
        G[i, j] = G[j, i] = C0[i, j] * (g_new / g_old) if abs(g_old) > 1e-9 else g_new
    np.fill_diagonal(G, 1.0)
    eig_before = float(np.linalg.eigvalsh((G + G.T) / 2.0).min())

    C = nearest_psd_correlation(G)
    calib_err = []
    for _ in range(12):
        Mn = draw(C)
        R = pd.DataFrame(Mn).corr(method="spearman").to_numpy()
        err = T - R
        np.fill_diagonal(err, 0.0)
        calib_err.append(float(np.abs(err).max()))
        if calib_err[-1] < 0.005:
            break
        G = np.clip(C + err, -0.999, 0.999)
        np.fill_diagonal(G, 1.0)
        C = nearest_psd_correlation(G)
    eig_after = float(np.linalg.eigvalsh(C).min())
    Mn = draw(C)

    out = df.copy().reset_index(drop=True)
    inv = {c: Mn[:, k] for k, c in enumerate(cols)}
    for c in num:
        out[c] = pd.Series(inv[c]).astype(df[c].dtype)  # keeps Int64 / int64 / float
    for c in carry:
        out[c] = pd.Series(np.asarray(code_maps[c], dtype=object)[inv[c].astype(int)]).astype(df[c].dtype)

    # 6. keep the grade letter consistent with the ordinal grade
    if "grade" in out.columns and "grade_ord" in out.columns:
        letters = np.array(list("ABCDEFG"))
        out["grade"] = pd.Series(letters[out["grade_ord"].astype(int).to_numpy() - 1]).astype(df["grade"].dtype)

    realised = pd.DataFrame({c: inv[c] for c in cols}).corr(method="spearman").to_numpy()
    for a, b in feature_pairs:
        if a in cols and b in cols:
            i, j = cols.index(a), cols.index(b)
            changes[f"{a}|{b}"]["spearman_realised"] = float(realised[i, j])
    off = ~np.eye(len(cols), dtype=bool)
    for a, b in feature_pairs:
        if a in cols and b in cols:
            i, j = cols.index(a), cols.index(b)
            off[i, j] = off[j, i] = False
    collateral = np.abs(realised - rho_s)[off]
    target_link = {}
    if target in cols:
        t = cols.index(target)
        target_link = {c: {"before": float(rho_s[t, k]), "after": float(realised[t, k])}
                       for k, c in enumerate(cols) if c != target}

    return out, {
        "condition": "dependency_distortion",
        "target_severity": float(severity),
        "direction": int(direction),
        "pairs": changes,
        "copula_columns": cols,
        "max_collateral_spearman_shift": float(collateral.max()) if collateral.size else 0.0,
        "mean_collateral_spearman_shift": float(collateral.mean()) if collateral.size else 0.0,
        "spearman_with_target": target_link,
        "min_eigenvalue_before_projection": eig_before,
        "min_eigenvalue_after_projection": eig_after,
        "psd_projection_applied": bool(eig_before < 0),
        "calibration_max_abs_error": calib_err,
        "rows_out": int(len(out)),
    }


# dispatch
def apply_artefact(condition: str, df: pd.DataFrame, severity, cfg, seed: int, baseline_rate: float):
    # Route to the right injector using the config block for that condition.
    dcfg, acfg = cfg["data"], cfg["artefacts"]

    if condition == "diversity_loss":
        return inject_diversity_loss(
            df, severity, dcfg["continuous_features"], dcfg["categorical_features"],
            k=acfg["diversity_loss"]["k_prototypes_k"], seed=seed,
            gamma=acfg["diversity_loss"].get("gamma"),
        )
    if condition == "tail_truncation":
        return inject_tail_truncation(df, severity, dcfg["tail_variables"], seed=seed)
    if condition == "tail_overrepresentation":
        return inject_tail_overrepresentation(
            df, severity, dcfg["target"], baseline_rate, seed=seed
        )
    if condition == "dependency_distortion":
        cont = list(dcfg["continuous_features"])
        for extra in ("grade_ord", "term", "emp_length"):
            if extra in df.columns and extra not in cont:
                cont.append(extra)
        if "funded_amnt" in df.columns and "funded_amnt" not in cont:
            cont.append("funded_amnt")  # keeps the EAD alternative tied to loan_amnt
        return inject_dependency_distortion(
            df, severity,
            [tuple(p) for p in acfg["dependency_distortion"]["feature_pairs"]],
            cont, seed=seed,
            direction=acfg["dependency_distortion"].get("direction", -1),
            carry=[c for c in dcfg["categorical_features"] if c != "grade"],
            target=dcfg["target"],
        )
    raise ValueError(f"unknown condition: {condition}")
