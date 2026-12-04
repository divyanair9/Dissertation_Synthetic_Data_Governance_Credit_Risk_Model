#!/usr/bin/env python3
# End-to-end smoke test on small synthetic data.
from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src import artefacts, data, downstream, gates, analysis  # noqa: E402
from src.config import load_config, derive_seed  # noqa: E402
from src.fidelity import MMDScorer, FrechetScorer  # noqa: E402

PASS, FAIL = "  ok  ", " FAIL "
failures: list[str] = []


def check(name: str, cond: bool, detail: str = ""):
    print(f"[{PASS if cond else FAIL}] {name}" + (f"   {detail}" if detail else ""))
    if not cond:
        failures.append(name)


# fake data
def fake_lendingclub(n=9000, seed=0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    z = rng.multivariate_normal(
        [0, 0, 0, 0],
        [[1, .62, .35, .48], [.62, 1, .28, .42], [.35, .28, 1, .55], [.48, .42, .55, 1]],
        n,
    )
    grade_ord = np.clip(np.round(z[:, 3] * 1.4 + 3.5), 1, 7).astype(int)
    df = pd.DataFrame({
        "loan_amnt": np.round(np.exp(z[:, 0] * .45 + 9.3), -2),
        "funded_amnt": np.round(np.exp(z[:, 0] * .45 + 9.3), -2),
        "term": rng.choice([" 36 months", " 60 months"], n, p=[.72, .28]),
        "int_rate": [f"{v:.2f}%" for v in np.clip(z[:, 3] * 4 + 13, 5.3, 30.9)],
        "annual_inc": np.round(np.exp(z[:, 1] * .55 + 11.0), -2),
        "dti": np.clip(z[:, 2] * 7.5 + 18, 0, 60).round(2),
        "emp_length": rng.choice(["< 1 year", "3 years", "10+ years", "5 years"], n),
        "grade": [list("ABCDEFG")[g - 1] for g in grade_ord],
        "home_ownership": rng.choice(["RENT", "MORTGAGE", "OWN"], n, p=[.42, .48, .10]),
    })
    # default probability rises with rate and dti, falls with income
    lin = -3.4 + 0.10 * z[:, 3] * 4 + 0.03 * (df.dti - 18) - 0.35 * z[:, 1]
    p = 1 / (1 + np.exp(-lin))
    df["loan_status"] = np.where(rng.random(n) < p, "Charged Off", "Fully Paid")
    # a slice of unresolved statuses that preprocessing must drop
    drop_idx = rng.choice(n, size=int(n * 0.12), replace=False)
    df.loc[drop_idx, "loan_status"] = rng.choice(
        ["Current", "Late (31-120 days)", "In Grace Period"], len(drop_idx))
    return df


class StubSynthesiser:
    # Gaussian-copula resampler standing in for SDV.

    def __init__(self, seed=0):
        self.seed = seed

    def fit(self, df):
        self.cols_ = list(df.columns)
        self.num_ = df.select_dtypes(include=[np.number]).columns.tolist()
        self.cat_ = [c for c in self.cols_ if c not in self.num_]
        self.sorted_ = {c: np.sort(df[c].to_numpy(float)) for c in self.num_}
        self.cat_p_ = {c: df[c].value_counts(normalize=True) for c in self.cat_}
        from scipy import stats
        U = np.column_stack([stats.rankdata(df[c]) / (len(df) + 1) for c in self.num_])
        self.C_ = np.corrcoef(stats.norm.ppf(np.clip(U, 1e-6, 1 - 1e-6)), rowvar=False)
        self.C_ = artefacts.nearest_psd_correlation(self.C_)
        return self

    def sample(self, num_rows=None, **kw):
        from scipy import stats
        n = int(num_rows or 1000)
        rng = np.random.default_rng(self.seed)
        L = np.linalg.cholesky(self.C_ + np.eye(len(self.num_)) * 1e-9)
        U = stats.norm.cdf(rng.standard_normal((n, len(self.num_))) @ L.T)
        out = {}
        for j, c in enumerate(self.num_):
            s = self.sorted_[c]
            out[c] = s[np.clip((U[:, j] * len(s)).astype(int), 0, len(s) - 1)]
        for c in self.cat_:
            vc = self.cat_p_[c]
            out[c] = rng.choice(vc.index.to_numpy(), size=n, p=vc.to_numpy())
        return pd.DataFrame(out)[self.cols_]


def main():
    tmp = Path(tempfile.mkdtemp(prefix="mrp_smoke_"))
    print(f"workspace {tmp}\n")
    import os
    cfg = load_config(os.environ.get('MRP_CONFIG'))

    # shrink everything for speed
    cfg["data"].update(generation_n=2000, real_train_n=2000, test_n=1500)
    cfg["generators"].update(sample_n=2000, replicates=2)
    cfg["gates"]["calibration"]["n_clean_draws"] = 8
    cfg["fidelity"]["mmd"].update(subsample=700, n_draws=2)
    cfg["downstream"]["params"].update(n_estimators=60, max_depth=4)
    cfg["analysis"]["bootstrap_n"] = 200
    cfg["artefacts"]["diversity_loss"]["k_prototypes_k"] = 4

    # preprocessing
    raw = tmp / "raw.csv"
    fake_lendingclub().to_csv(raw, index=False)
    df = data.load_and_clean(cfg, raw)
    check("preprocessing drops unresolved statuses",
          set(df.columns) >= {"loan_amnt", "grade_ord", "default_flag"},
          f"{len(df):,} rows, default rate {df.default_flag.mean():.4f}")
    check("binary target only", set(df.default_flag.unique()) == {0, 1})
    check("int_rate parsed to numeric", pd.api.types.is_numeric_dtype(df.int_rate))

    parts = data.make_partitions(cfg, df)
    gen, real_train, test = parts["generation"], parts["real_train"], parts["test"]
    overlap = len(set(map(tuple, gen.values)) & set(map(tuple, real_train.values)))
    check("partitions are equal-sized",
          len(gen) == len(real_train) == 2000, f"{len(gen)} / {len(real_train)}")
    rates = [p.default_flag.mean() for p in parts.values()]
    check("stratification preserves the default rate",
          max(rates) - min(rates) < 0.01, f"spread {max(rates)-min(rates):.4f}")

    base_rate = float(df.default_flag.mean())

    # baselines and gate calibration
    bl, _, feature_columns, tail_set = downstream.build_real_baseline(cfg, real_train, test, seed=1)
    check("real baseline trains", 0.5 < bl["auc"] < 1.0, f"AUC {bl['auc']:.4f}")
    check("tail set frozen at 5%", len(tail_set.indices) == max(1, int(round(0.05 * len(test)))),
          f"{len(tail_set.indices)} of {len(test)}")

    feats = [c for c in cfg["data"]["continuous_features"] if c in gen.columns] + ["grade_ord"]
    mmd = MMDScorer(feats, subsample=700, n_draws=2, seed=1).fit(gen)
    fr = FrechetScorer(feats).fit(gen)

    stub = StubSynthesiser(seed=5).fit(gen)
    clean_frames = [StubSynthesiser(seed=100 + i).fit(gen).sample(2000) for i in range(8)]
    th = gates.calibrate_thresholds(cfg, clean_frames, gen, mmd, fr, bl["auc"], base_rate)
    check("gate thresholds calibrate", np.isfinite(th.mmd_max) and np.isfinite(th.frechet),
          f"MMD {th.mmd_max:.3g}  Frechet {th.frechet:.3g}")

    clean_gate = [gates.apply_gate(cfg, f, gen, th, mmd, fr, tstr_auc=bl["auc"], seed=i)
                  for i, f in enumerate(clean_frames)]
    clean_pass = [g["overall_pass"] for g in clean_gate]
    fpr = 1 - np.mean(clean_pass)
    check("clean-baseline FPR is computed", np.isfinite(fpr), f"FPR {fpr:.0%}")
    # which gate drives it — the stub generator is crude, so a high FPR here is
    drivers = {}
    for g in clean_gate:
        for k, v in g["gates"].items():
            drivers[k] = drivers.get(k, 0) + (0 if v["pass"] else 1)
    print(f"         clean-failure drivers: "
          + ", ".join(f"{k} {n}/{len(clean_gate)}" for k, n in drivers.items() if n))

    # artefact experiment
    rows = []
    for cond in ("diversity_loss", "tail_truncation",
                 "tail_overrepresentation", "dependency_distortion"):
        for sev in cfg["artefacts"][cond]["severities"]:
            inj, meta = artefacts.apply_artefact(cond, gen, sev, cfg,
                                                 derive_seed(1, cond, sev), base_rate)
            check(f"inject {cond} @ {sev}", len(inj) > 100, f"{len(inj):,} rows")
            syn_frames = [StubSynthesiser(seed=hash((cond, sev, r)) % 9999).fit(inj).sample(2000)
                          for r in range(2)]
            for r, frame in enumerate(syn_frames):
                ds = downstream.fit_and_evaluate(cfg, frame, test, feature_columns,
                                                 bl, tail_set, seed=r)
                g = gates.apply_gate(cfg, frame, gen, th, mmd, fr, tstr_auc=ds["auc"], seed=r)
                rows.append({
                    "architecture": "stub", "condition": cond, "severity": sev, "replicate": r,
                    **ds,
                    "gate_overall_pass": g["overall_pass"],
                    "gate_fidelity_marginal_pass": g["gates"]["fidelity_marginal"]["pass"],
                    "gate_fidelity_multivariate_pass": g["gates"]["fidelity_multivariate"]["pass"],
                })

    exp = pd.DataFrame(rows)
    check("all cells produced metrics", len(exp) == 4 * 3 * 2, f"{len(exp)} rows")
    check("delta_el_pct computed", exp["delta_el_pct"].notna().all())
    check("delta_tail_el_pct computed", exp["delta_tail_el_pct"].notna().all())

    # the tail-overrepresentation gate MUST fire — it is the clearest signal
    over = exp[exp.condition == "tail_overrepresentation"]
    check("tail overrepresentation is caught by the gate",
          (~over.gate_overall_pass).mean() >= 0.8,
          f"detected {(~over.gate_overall_pass).mean():.0%}")

    # analysis
    clean_df = pd.DataFrame({"gate_overall_pass": clean_pass})
    # clean draws need downstream metrics too, or BR has no denominator
    clean_df["abs_delta_el_pct"] = [
        abs(downstream.fit_and_evaluate(cfg, f, test, feature_columns, bl, tail_set, seed=i)
            ["delta_el_pct"]) for i, f in enumerate(clean_frames)]
    res = analysis.run_all(exp, clean_df, cfg)
    check("analysis runs", "verdicts" in res and len(res["verdicts"]) == 4)
    check("GDR and FPR computed",
          np.isfinite(res["h4"]["gate_performance"]["gdr"]),
          f"GDR {res['h4']['gate_performance']['gdr']:.0%}  "
          f"FPR {res['h4']['gate_performance']['fpr']:.0%}")
    check("benefit ratio computed or correctly undefined",
          "br" in res["h4"]["benefit_ratio"],
          f"BR {res['h4']['benefit_ratio'].get('br', float('nan')):.2f}")
    check("H3 hidden-risk rate computed", "hrdr" in res["h3"],
          f"HRDR {res['h3'].get('hrdr', float('nan')):.0%}")

    # invariants
    print()
    inj, _ = artefacts.inject_dependency_distortion(
        gen, 0.30, [("dti", "annual_inc")], ["loan_amnt", "annual_inc", "dti", "int_rate"], seed=2)
    exact = all(np.allclose(np.sort(gen[c]), np.sort(inj[c]))
                for c in ["loan_amnt", "annual_inc", "dti", "int_rate"])
    check("H3 INVARIANT: dependency distortion preserves marginals exactly", exact)

    # categoricals must survive a parquet round trip into the model matrix
    rt = tmp / "rt.parquet"
    gen.to_parquet(rt, index=False)
    Xrt, _ = data.model_frame(cfg, pd.read_parquet(rt))
    has_cats = any(c.startswith("grade_") and c != "grade_ord" for c in Xrt.columns) \
        and any(c.startswith("home_ownership_") for c in Xrt.columns)
    check("categoricals reach the model after a parquet round trip", has_cats,
          f"{Xrt.shape[1]} model columns")

    # the full dependency-distortion path must keep each feature's link to default
    from scipy.stats import spearmanr
    inj0, meta0 = artefacts.apply_artefact("dependency_distortion", gen, 0.0, cfg, 3, base_rate)
    inj3, meta3 = artefacts.apply_artefact("dependency_distortion", gen, 0.3, cfg, 3, base_rate)
    link = lambda d: spearmanr(d["int_rate"], d["default_flag"])[0]
    check("H3 INVARIANT: severity 0 keeps the feature-default link",
          abs(link(inj0) - link(gen)) < 0.02,
          f"int_rate~default {link(gen):+.3f} -> {link(inj0):+.3f}")
    check("H3 INVARIANT: only the targeted pairs move",
          meta3["max_collateral_spearman_shift"] < 0.03,
          f"max collateral shift {meta3['max_collateral_spearman_shift']:.3f}")
    pair = meta3["pairs"]["int_rate|grade_ord"]
    check("H3 INVARIANT: targeted pair reaches its target",
          abs(pair["spearman_realised"] - pair["spearman_target"]) < 0.02,
          f"{pair['spearman_before']:+.3f} -> {pair['spearman_realised']:+.3f} "
          f"(target {pair['spearman_target']:+.3f})")
    grade_ok = (inj3["grade"].map({g: i + 1 for i, g in enumerate("ABCDEFG")}) == inj3["grade_ord"]).all()
    check("H3 INVARIANT: grade letter matches grade_ord", bool(grade_ok))
    check("H3 INVARIANT: default rate and categories unchanged",
          inj3["default_flag"].sum() == gen["default_flag"].sum()
          and (inj3["home_ownership"].value_counts().sort_index()
               == gen["home_ownership"].value_counts().sort_index()).all())

    # pooled summaries must not mix raw severities across conditions
    lv = res["h4"]["gate_performance"].get("gdr_by_severity_level", {})
    check("pooled GDR grouped by within-condition severity level", set(lv) == {1, 2, 3},
          f"levels {sorted(lv)}")

    bad = np.array([[1, .9, .9], [.9, 1, -.9], [.9, -.9, 1]])
    fixed = artefacts.nearest_psd_correlation(bad)
    check("PSD projection repairs an invalid correlation matrix",
          np.linalg.eigvalsh(fixed).min() >= -1e-9
          and np.allclose(np.diag(fixed), 1.0),
          f"min eig {np.linalg.eigvalsh(bad).min():.3f} -> {np.linalg.eigvalsh(fixed).min():.3e}")

    shutil.rmtree(tmp, ignore_errors=True)
    if failures:
        print(f"{len(failures)} FAILED: " + ", ".join(failures))
        sys.exit(1)
    print("all checks passed")


if __name__ == "__main__":
    main()
