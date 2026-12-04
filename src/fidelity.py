# Fidelity metrics: marginal MMD and multivariate Fréchet distance.
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import linalg


# Marginal MMD
def _rbf(a: np.ndarray, b: np.ndarray, gamma: float) -> np.ndarray:
    d2 = (a[:, None] - b[None, :]) ** 2
    return np.exp(-gamma * d2)


def mmd2_unbiased_1d(x: np.ndarray, y: np.ndarray, gamma: float) -> float:
    # Unbiased MMD^2 for one feature with an RBF kernel.
    m, n = len(x), len(y)
    if m < 2 or n < 2:
        return float("nan")
    kxx = _rbf(x, x, gamma)
    kyy = _rbf(y, y, gamma)
    kxy = _rbf(x, y, gamma)
    np.fill_diagonal(kxx, 0.0)
    np.fill_diagonal(kyy, 0.0)
    return float(
        kxx.sum() / (m * (m - 1)) + kyy.sum() / (n * (n - 1)) - 2.0 * kxy.mean()
    )


class MMDScorer:
    # Feature-wise ('marginal') MMD against a fixed real reference.

    def __init__(self, features, subsample=4000, n_draws=5, seed=0):
        self.features = list(features)
        self.subsample = int(subsample)
        self.n_draws = int(n_draws)
        self.seed = int(seed)
        self.mu_: dict[str, float] = {}
        self.sd_: dict[str, float] = {}
        self.gamma_: dict[str, float] = {}
        self._ref: dict[str, np.ndarray] = {}

    def _std(self, s: pd.Series, f: str) -> np.ndarray:
        return ((s.to_numpy(dtype=float) - self.mu_[f]) / self.sd_[f])

    def fit(self, reference: pd.DataFrame) -> "MMDScorer":
        rng = np.random.default_rng(self.seed)
        for f in self.features:
            col = reference[f].to_numpy(dtype=float)
            self.mu_[f] = float(np.mean(col))
            sd = float(np.std(col))
            self.sd_[f] = sd if sd > 1e-12 else 1.0
            z = (col - self.mu_[f]) / self.sd_[f]
            self._ref[f] = z
            # median heuristic on a subsample of the reference, then frozen
            k = min(self.subsample, len(z))
            s = rng.choice(z, size=k, replace=False)
            d = np.abs(s[:, None] - s[None, :])
            med = float(np.median(d[d > 0])) if (d > 0).any() else 1.0
            self.gamma_[f] = 1.0 / (2.0 * med**2 + 1e-12)
        return self

    def score(self, synthetic: pd.DataFrame, seed: int | None = None) -> dict:
        if not self.gamma_:
            raise RuntimeError("call .fit(real_reference) before .score()")
        rng = np.random.default_rng(self.seed if seed is None else seed)
        per: dict[str, float] = {}
        for f in self.features:
            zr = self._ref[f]
            zs = self._std(synthetic[f], f)
            vals = []
            for _ in range(self.n_draws):
                a = rng.choice(zr, size=min(self.subsample, len(zr)), replace=False)
                b = rng.choice(zs, size=min(self.subsample, len(zs)), replace=False)
                vals.append(mmd2_unbiased_1d(a, b, self.gamma_[f]))
            per[f] = float(np.mean(vals))
        arr = np.array(list(per.values()), dtype=float)
        return {
            "per_feature": per,
            "max": float(np.nanmax(arr)),
            "mean": float(np.nanmean(arr)),
        }


# Fréchet Distance
def frechet_distance(mu1, cov1, mu2, cov2, eps: float = 1e-6) -> float:
    # Fréchet (2-Wasserstein) distance between two Gaussians.
    mu1, mu2 = np.atleast_1d(mu1), np.atleast_1d(mu2)
    cov1, cov2 = np.atleast_2d(cov1), np.atleast_2d(cov2)
    diff = mu1 - mu2

    offset = np.eye(cov1.shape[0]) * eps
    prod = (cov1 + offset) @ (cov2 + offset)
    try:  # scipy >= 1.17 dropped `disp`
        covmean = linalg.sqrtm(prod)
    except TypeError:  # pragma: no cover - older scipy
        covmean, _ = linalg.sqrtm(prod, disp=False)
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    if not np.all(np.isfinite(covmean)):  # fall back to an eigen route
        w, V = np.linalg.eigh((prod + prod.T) / 2.0)
        covmean = (V * np.sqrt(np.clip(w, 0.0, None))) @ V.T

    fd2 = float(diff @ diff + np.trace(cov1) + np.trace(cov2) - 2.0 * np.trace(covmean))
    return float(np.sqrt(max(fd2, 0.0)))


class FrechetScorer:
    # Multivariate Fréchet Distance on the joint standardised feature space.

    def __init__(self, features, eps: float = 1e-6):
        self.features = list(features)
        self.eps = float(eps)
        self.mu_: np.ndarray | None = None
        self.sd_: np.ndarray | None = None
        self.ref_mu_: np.ndarray | None = None
        self.ref_cov_: np.ndarray | None = None

    def _matrix(self, df: pd.DataFrame) -> np.ndarray:
        M = df[self.features].to_numpy(dtype=float)
        return (M - self.mu_) / self.sd_

    def fit(self, reference: pd.DataFrame) -> "FrechetScorer":
        M = reference[self.features].to_numpy(dtype=float)
        self.mu_ = M.mean(axis=0)
        sd = M.std(axis=0)
        self.sd_ = np.where(sd > 1e-12, sd, 1.0)
        Z = (M - self.mu_) / self.sd_
        self.ref_mu_ = Z.mean(axis=0)
        self.ref_cov_ = np.cov(Z, rowvar=False)
        return self

    def score(self, synthetic: pd.DataFrame) -> float:
        if self.ref_cov_ is None:
            raise RuntimeError("call .fit(real_reference) before .score()")
        Z = self._matrix(synthetic)
        return frechet_distance(
            self.ref_mu_, self.ref_cov_, Z.mean(axis=0), np.cov(Z, rowvar=False), self.eps
        )


# tail measures
def default_rate_ratio(synthetic: pd.DataFrame, baseline_rate: float, target: str) -> float:
    # Synthetic default-event frequency ÷ frozen baseline rate.
    if baseline_rate <= 0:
        return float("nan")
    return float(synthetic[target].mean() / baseline_rate)


def feature_tail_coverage(
    synthetic: pd.DataFrame,
    reference: pd.DataFrame,
    tail_variables,
    pct: float = 95.0,
) -> dict:
    # Share of synthetic mass above each real-data tail cut, ÷ the expected share.
    expected = 1.0 - pct / 100.0
    per = {}
    for v in tail_variables:
        cut = float(np.percentile(reference[v].to_numpy(dtype=float), pct))
        share = float((synthetic[v].to_numpy(dtype=float) > cut).mean())
        per[v] = float(share / expected) if expected > 0 else float("nan")
    arr = np.array(list(per.values()), dtype=float)
    return {"per_variable": per, "min": float(arr.min()), "max": float(arr.max())}
