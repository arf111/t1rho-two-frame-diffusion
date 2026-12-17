#!/usr/bin/env python
"""Evaluation of the 0/30 diffusion pilot (folds 4 and 0 held out). Exploratory; five animals do not establish
precise calibration.

Target = the shared-acquisition scanner map (reference): voxel values and slice wall means. The common mask per
slice is wall & valid (reference-dependent) & finite 0/30 fit & finite calibrated fit. Methods: fit and
calibrated fit (unclipped/clipped), training-mean constant, voxel-wise MLP, direct U-Net, fit-correction U-Net
(CV runs, 2 seeds), matched deterministic and heteroscedastic U-Nets (2 seeds) and the diffusion model
(mean / median / single sample of K samples).

Uncertainty (exploratory): diffusion sample SD vs the heteroscedastic U-Net's Laplace scale vs simple heuristics
(prediction level, low 30 ms signal, random) against |error|: Spearman per animal, risk-coverage curves and
interval coverage.

Outputs: outputs/t1p_diffusion/evaluation/d1_{slices,animals,paired,schedule,invalid,visits,visit_variation,
unc_spearman,riskcov,aurc,coverage_voxel,coverage_wallmean,coverage_wallmean_slices,runtime}.csv, d1_summary.md,
d1_riskcov.png, d1_cases.png. Animals (not slices or visits) are the independent unit.
"""

from __future__ import annotations

import zlib
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from cv_common import EV, boot, case, cases, load_base, paired_table, slice_metrics
from cv_lib import RUNS
from pairs_lib import build
from scipy.stats import norm, spearmanr
from t1p_common import OUT

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

FOLDS = (4, 0)
RD = OUT / "runs_d1"
PROBS = (0.5, 0.8, 0.9)  # nominal central coverages
KEY = "0_30"
SEEDS = (0, 1)
MIN_COMMON_VOXELS = 5
RISK_GRID = np.linspace(0.1, 1.0, 10)
UNIT_CEILING_MS = 160.0
DET = "matched det U-Net"
HET_MU = "heteroscedastic U-Net (mu)"
DIFF_MEAN = "diffusion mean"
COMMON_POINT = "matched det U-Net (common predictor)"

# method key -> {seed: {case_id: (T in ms, unclipped T or None)}}
Predictions = dict[str, dict[int, dict[str, tuple[np.ndarray, np.ndarray | None]]]]


@dataclass
class Collected:
    """All predictions and uncertainty sources of the evaluated folds."""

    pred: Predictions = field(default_factory=dict)
    samples: dict[str, np.ndarray] = field(default_factory=dict)  # case -> diffusion samples (K, H, W) in ms
    het_scale: dict[int, dict[str, np.ndarray]] = field(default_factory=dict)  # seed -> case -> b in ms
    missing: list[str] = field(default_factory=list)
    ids: list[str] = field(default_factory=list)  # evaluated cases, in evaluation order

    def sample_ids(self) -> list[str]:
        """Evaluated cases that have diffusion samples."""
        return [c for c in self.ids if c in self.samples]

    def put(self, method: str, seed: int, cid: str, t: np.ndarray, t_unc: np.ndarray | None = None) -> None:
        self.pred.setdefault(method, {}).setdefault(seed, {})[cid] = (t, t_unc)

    def point(self, method: str, cid: str, seeds: tuple[int, ...] = (0,)) -> np.ndarray:
        """Prediction of `method` for `cid`, averaged over the seeds that have it."""
        return np.mean([self.pred[method][s][cid][0] for s in seeds if cid in self.pred[method].get(s, {})], 0)


# --------------------------------------------------------------------------------------------------------------
# Collecting predictions
# --------------------------------------------------------------------------------------------------------------
def _load_runs(col: Collected, path: Path, name: str, seed: int, with_scale: bool = False) -> None:
    if not path.exists():
        col.missing.append(str(path))
        return
    z = np.load(path)
    for i, cid in enumerate(z["case_ids"]):
        col.put(name, seed, str(cid), z["T"][i], z["T_unc"][i])
        if with_scale:
            col.het_scale.setdefault(seed, {})[str(cid)] = z["b_ms"][i]


def collect(folds: tuple[int, ...]) -> Collected:
    """Read baselines, CV runs, matched U-Nets and diffusion samples of `folds`."""
    col = Collected()
    for k in folds:
        base = load_base(k)
        for j, cid in enumerate(str(x) for x in base["case_ids"]):
            for name in ("fit", "calib"):
                t = base[f"{name}_{KEY}"][j]
                col.put(name, 0, cid, t)
                col.put(name + " clipped", 0, cid, np.clip(t, 0, UNIT_CEILING_MS))
            col.put("constant", 0, cid, base[f"const_{KEY}"][j])
        for arm, name in (
            ("mlp", "MLP"),
            ("direct", "direct U-Net"),
            ("fitcorr", "fit-correction U-Net"),
        ):
            for s in SEEDS:
                _load_runs(col, RUNS / f"{KEY}_{arm}_f{k}_s{s}" / "pred.npz", name, s)
        for arm, name in (("det", DET), ("het", HET_MU)):
            for s in SEEDS:
                _load_runs(col, RD / f"{arm}_f{k}_s{s}" / "pred.npz", name, s, with_scale=(arm == "het"))
        path = RD / f"d1_f{k}_s0" / "samples.npz"
        if path.exists():
            z = np.load(path)
            for i, cid in enumerate(z["case_ids"]):
                samples = z["T_ms"][i]
                col.samples[str(cid)] = samples
                col.put(DIFF_MEAN, 0, str(cid), samples.mean(0))
                col.put("diffusion median", 0, str(cid), np.median(samples, 0))
                col.put("diffusion single sample", 0, str(cid), samples[0])
        else:
            col.missing.append(str(path))
    return col


def common_masks(col: Collected, ids: list[str]) -> dict[str, np.ndarray]:
    """Per slice: wall & valid & finite plain fit & finite calibrated fit (identical for every method)."""
    masks = {}
    for cid in ids:
        c = case(cid)
        fit, cal = col.pred["fit"][0][cid][0], col.pred["calib"][0][cid][0]
        masks[cid] = c["wall"] & c["valid"] & np.isfinite(fit) & np.isfinite(cal)
    return masks


# --------------------------------------------------------------------------------------------------------------
# Point-estimate tables
# --------------------------------------------------------------------------------------------------------------
def slice_table(col: Collected, ids: list[str], masks: dict[str, np.ndarray]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per-slice metrics for every method/seed (df) and their seed average (S)."""
    rows = []
    for method, by_seed in col.pred.items():
        for seed, preds in by_seed.items():
            for cid in ids:
                if cid not in preds:
                    continue
                t, t_unc = preds[cid]
                mask = masks[cid]
                if mask.sum() < MIN_COMMON_VOXELS or not np.isfinite(t[mask]).any():
                    continue
                r = slice_metrics(t, t_unc, cid, mask)
                if method.startswith("diffusion"):
                    c = case(cid)
                    wv = c["wall"] & c["valid"] & np.isfinite(t)
                    # diffusion output is bounded by the +-1 clamp (the physical range)
                    r["n_unc_outside"] = int(((t[wv] <= 0.01) | (t[wv] >= 159.99)).sum())
                rows.append(dict(method=method, seed=seed, case_id=cid, **r))
    df = pd.DataFrame(rows).merge(cases[["case_id", "subject", "visit", "fold", "schedule"]], on="case_id")
    df.to_csv(EV / "d1_slices.csv", index=False)
    numeric = [c for c in df.select_dtypes("number").columns if c not in ("seed", "fold")]
    s = df.groupby(["method", "case_id", "subject", "visit", "fold", "schedule"])[numeric].mean().reset_index()
    return df, s


def method_order(col: Collected) -> list[str]:
    order = [
        "fit", "fit clipped", "calib", "calib clipped", "constant", "MLP", "direct U-Net",
        "fit-correction U-Net", DET, HET_MU, DIFF_MEAN, "diffusion median", "diffusion single sample",
    ]  # fmt: skip
    return [m for m in order if m in col.pred]


def point_tables(s: pd.DataFrame, order: list[str]) -> dict[str, pd.DataFrame]:
    """Write and return the invalid-count, animal, schedule, paired, visit and visit-variation tables."""
    inv = (
        s.groupby(["method", "schedule"])[
            ["n_wall_valid", "n_method_nan", "n_unc_outside", "n_excl_common", "n_common"]
        ]
        .sum()
        .reset_index()
    )
    inv.to_csv(EV / "d1_invalid.csv", index=False)

    animals = s.groupby(["method", "schedule", "subject"])[["mae", "bias", "wall_mean_err"]].mean().reset_index()
    animals["abs_wall_mean_err"] = (
        s.assign(a=s.wall_mean_err.abs()).groupby(["method", "schedule", "subject"]).a.mean().values
    )
    animals.to_csv(EV / "d1_animals.csv", index=False)

    rows = []
    for (method, schedule), g in s.groupby(["method", "schedule"]):
        v = g.groupby("subject")[["mae", "bias", "wall_mean_err"]].mean().mean().to_dict()
        v.update(
            method=method,
            schedule=schedule,
            n_animals=g.subject.nunique(),
            n_visits=g.groupby(["subject", "visit"]).ngroups,
            n_slices=g.case_id.nunique(),
        )
        rows.append(v)
    schedule_table = pd.DataFrame(rows)
    schedule_table.to_csv(EV / "d1_schedule.csv", index=False)

    paired = []
    for ref_method in ("fit clipped", DET, "MLP"):
        for schedule in ("4-frame", "3-frame"):
            t = paired_table(s[s.schedule == schedule], schedule, ref_method, "mae")
            t["schedule"] = schedule
            paired.append(t)
    paired = pd.concat(paired)
    paired.to_csv(EV / "d1_paired.csv", index=False)

    visits = (
        s.groupby(["method", "schedule", "subject", "visit"])
        .agg(
            mae=("mae", "mean"),
            mean_T=("mean_T", "mean"),
            mean_ref=("mean_ref", "mean"),
            n=("mae", "size"),
        )
        .reset_index()
    )
    visits.to_csv(EV / "d1_visits.csv", index=False)

    variation = []
    for m in order:
        g = visits[(visits.method == m) & (visits.schedule == "4-frame")]
        if len(g) < 6:
            continue
        within = g.assign(
            dT=g.mean_T - g.groupby("subject").mean_T.transform("mean"),
            dR=g.mean_ref - g.groupby("subject").mean_ref.transform("mean"),
        )
        variation.append(
            dict(
                method=m,
                n_visits=len(g),
                n_animals=g.subject.nunique(),
                between_visit_r=np.corrcoef(g.mean_T, g.mean_ref)[0, 1],
                slope=np.polyfit(g.mean_ref, g.mean_T, 1)[0],
                sd_ratio=g.mean_T.std() / g.mean_ref.std(),
                within_animal_r=np.corrcoef(within.dT, within.dR)[0, 1],
                within_animal_slope=np.polyfit(within.dR, within.dT, 1)[0],
            )
        )
    variation = pd.DataFrame(variation)
    variation.to_csv(EV / "d1_visit_variation.csv", index=False)
    return dict(inv=inv, schedule=schedule_table, paired=paired, variation=variation)


# --------------------------------------------------------------------------------------------------------------
# Uncertainty: Spearman and risk-coverage
# --------------------------------------------------------------------------------------------------------------
UncertaintyFn = Callable[[str, np.ndarray], np.ndarray]


def uncertainty_sources(col: Collected) -> dict[str, UncertaintyFn]:
    """Uncertainty scores per slice, evaluated on the common mask `m`; larger = less certain."""

    def sample_sd(cid: str, m: np.ndarray) -> np.ndarray:
        return col.samples[cid].std(0, ddof=1)[m]

    def het_scale(cid: str, m: np.ndarray) -> np.ndarray:
        return np.mean([col.het_scale[s][cid] for s in col.het_scale if cid in col.het_scale[s]], 0)[m]

    def level(cid: str, m: np.ndarray) -> np.ndarray:
        return col.pred[DET][0][cid][0][m]

    def low_signal(cid: str, m: np.ndarray) -> np.ndarray:
        x, _, _ = build(cid, "0_30")
        return -x[1][m]

    def random_score(cid: str, m: np.ndarray) -> np.ndarray:
        return np.random.RandomState(zlib.crc32(cid.encode()) % 2**31).rand(int(m.sum()))

    return {
        "diffusion sample SD": sample_sd,
        "heteroscedastic U-Net scale": het_scale,
        "prediction level": level,
        "low 30 ms signal": low_signal,
        "random": random_score,
    }


def gather(
    col: Collected,
    sub: pd.DataFrame,
    masks: dict[str, np.ndarray],
    point: str,
    unc_fn: UncertaintyFn,
    schedule: str,
    seeds: tuple[int, ...],
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Per animal: (uncertainty, |error|) voxel arrays for a point predictor and an uncertainty source."""
    out: dict[str, list] = {}
    for cid in col.sample_ids():
        if sub.loc[cid, "schedule"] != schedule and schedule != "all":
            continue
        m = masks[cid]
        t = col.point(point, cid, seeds)
        u = unc_fn(cid, m)
        e = np.abs(t - case(cid)["ref"])[m]
        ok = np.isfinite(t[m]) & np.isfinite(u)
        out.setdefault(sub.loc[cid, "subject"], []).append((u[ok], e[ok]))
    return {a: (np.concatenate([x[0] for x in v]), np.concatenate([x[1] for x in v])) for a, v in out.items()}


def risk_coverage_curve(u: np.ndarray, e: np.ndarray, rs: np.random.RandomState) -> np.ndarray:
    """Rows = coverage grid; columns = MAE of retained voxels (ranked by u), oracle MAE, overall MAE."""
    order = np.lexsort((rs.rand(len(u)), u))
    ranked, oracle, n = e[order], np.sort(e), len(e)
    return np.array(
        [[ranked[: max(1, round(c * n))].mean(), oracle[: max(1, round(c * n))].mean(), e.mean()] for c in RISK_GRID]
    )


def uncertainty_tables(
    col: Collected, sub: pd.DataFrame, masks: dict[str, np.ndarray]
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Spearman(uncertainty, |error|) per animal and risk-coverage curves for each point/uncertainty pair."""
    sources = uncertainty_sources(col)
    points = {
        COMMON_POINT: (DET, (0, 1)),
        "diffusion mean (own)": (DIFF_MEAN, (0,)),
        "heteroscedastic U-Net mu (own)": (HET_MU, (0, 1)),
    }
    own_sources = {
        "diffusion": ("diffusion sample SD", "random", "prediction level", "low 30 ms signal"),
        "hetero": ("heteroscedastic U-Net scale", "random", "prediction level", "low 30 ms signal"),
    }
    rs = np.random.RandomState(0)
    spearman_rows, curve_rows = [], []
    for schedule in ("4-frame", "all"):
        for point_name, (point, seeds) in points.items():
            for source_name, fn in sources.items():
                if "own" in point_name:
                    family = "diffusion" if point_name.startswith("diffusion") else "hetero"
                    if source_name not in own_sources[family]:
                        continue
                g = gather(col, sub, masks, point, fn, schedule, seeds)
                if not g or ("het" in source_name and not col.het_scale):
                    continue
                sp = {a: spearmanr(u, e)[0] for a, (u, e) in g.items()}
                all_u = np.concatenate([v[0] for v in g.values()])
                all_e = np.concatenate([v[1] for v in g.values()])
                lo, hi = boot(list(sp.values()))
                spearman_rows.append(
                    dict(
                        schedule=schedule,
                        point_estimator=point_name,
                        uncertainty=source_name,
                        n_animals=len(g),
                        spearman_animal_mean=np.nanmean(list(sp.values())),
                        spearman_animal_min=np.nanmin(list(sp.values())),
                        spearman_animal_max=np.nanmax(list(sp.values())),
                        boot_lo=lo,
                        boot_hi=hi,
                        spearman_pooled_voxels=spearmanr(all_u, all_e)[0],
                        n_voxels=len(all_e),
                    )
                )
                curve = np.mean([risk_coverage_curve(u, e, rs) for u, e in g.values()], 0)
                for i, coverage in enumerate(RISK_GRID):
                    curve_rows.append(
                        dict(
                            schedule=schedule,
                            point_estimator=point_name,
                            uncertainty=source_name,
                            coverage=coverage,
                            risk=curve[i, 0],
                            oracle=curve[i, 1],
                            random_expected=curve[i, 2],
                        )
                    )
    spearman = pd.DataFrame(spearman_rows)
    spearman.to_csv(EV / "d1_unc_spearman.csv", index=False)
    curves = pd.DataFrame(curve_rows)
    curves.to_csv(EV / "d1_riskcov.csv", index=False)
    aurc = (
        curves.groupby(["schedule", "point_estimator", "uncertainty"])
        .agg(
            aurc=("risk", "mean"),
            aurc_oracle=("oracle", "mean"),
            aurc_random=("random_expected", "mean"),
            risk_at_50=("risk", lambda x: x.iloc[4]),
        )
        .reset_index()
    )
    aurc.to_csv(EV / "d1_aurc.csv", index=False)
    return spearman, curves, aurc


# --------------------------------------------------------------------------------------------------------------
# Interval coverage
# --------------------------------------------------------------------------------------------------------------
def quantile_interval(samples: np.ndarray, p: float) -> tuple[np.ndarray, np.ndarray]:
    """Central empirical interval with nominal probability `p` over axis 0."""
    return np.quantile(samples, (1 - p) / 2, axis=0), np.quantile(samples, (1 + p) / 2, axis=0)


def het_mean(col: Collected, cid: str) -> np.ndarray:
    return np.mean(
        [col.pred[HET_MU][s][cid][0] for s in col.het_scale if cid in col.pred[HET_MU].get(s, {})],
        0,
    )


def voxel_coverage(col: Collected, sub: pd.DataFrame, masks: dict[str, np.ndarray]) -> pd.DataFrame:
    """Empirical voxel coverage of the reference by diffusion quantiles and by the (uncalibrated) Laplace interval."""
    sources = uncertainty_sources(col)
    rows = []
    for p in PROBS:
        per: dict[tuple[str, str, str], list] = {}
        for cid in col.sample_ids():
            m = masks[cid]
            animal, schedule = sub.loc[cid, "subject"], sub.loc[cid, "schedule"]
            ref = case(cid)["ref"][m]
            lo, hi = quantile_interval(col.samples[cid][:, m], p)
            key = (animal, schedule, "diffusion samples (K=16 empirical quantiles)")
            per.setdefault(key, []).append((((ref >= lo) & (ref <= hi)).sum(), len(ref), (hi - lo).sum()))
            if col.het_scale:
                mu = het_mean(col, cid)[m]
                half = sources["heteroscedastic U-Net scale"](cid, m) * np.log(1 / (1 - p))
                key = (animal, schedule, "heteroscedastic U-Net (Laplace, uncalibrated)")
                per.setdefault(key, []).append(
                    (((ref >= mu - half) & (ref <= mu + half)).sum(), len(ref), (2 * half).sum())
                )
        for (animal, schedule, method), v in per.items():
            n = sum(x[1] for x in v)
            rows.append(
                dict(
                    nominal=p,
                    subject=animal,
                    schedule=schedule,
                    method=method,
                    coverage=sum(x[0] for x in v) / n,
                    mean_width_ms=sum(x[2] for x in v) / n,
                    n_voxels=n,
                )
            )
    out = pd.DataFrame(rows)
    out.to_csv(EV / "d1_coverage_voxel.csv", index=False)
    return out


def wall_mean_coverage(
    col: Collected, sub: pd.DataFrame, masks: dict[str, np.ndarray]
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, float]]:
    """Coverage of the slice wall mean from COMPLETE diffusion samples (and the Laplace model under independence)."""
    het_scale = uncertainty_sources(col)["heteroscedastic U-Net scale"]
    rows = []
    for cid in col.sample_ids():
        m = masks[cid]
        ref_mean = float(case(cid)["ref"][m].mean())
        sample_means = col.samples[cid][:, m].mean(1)
        pred_mean = float(sample_means.mean())
        d = dict(
            case_id=cid,
            subject=sub.loc[cid, "subject"],
            schedule=sub.loc[cid, "schedule"],
            ref_wall_mean=ref_mean,
            diff_wall_mean=pred_mean,
            diff_sd=float(sample_means.std(ddof=1)),
            abs_err=abs(pred_mean - ref_mean),
            n_vox=int(m.sum()),
        )
        for p in PROBS:
            lo, hi = quantile_interval(sample_means[:, None], p)
            d[f"cov_{p}"] = bool(lo[0] <= ref_mean <= hi[0])
            d[f"w_{p}"] = float(hi[0] - lo[0])
        if col.het_scale:
            b = het_scale(cid, m)
            mu = het_mean(col, cid)[m]
            sd_mean = np.sqrt((2 * b**2).sum()) / m.sum()  # assumes independent voxels (not valid; labelled so)
            d["het_wall_mean"] = float(mu.mean())
            d["het_sd_indep"] = float(sd_mean)
            for p in PROBS:
                z = norm.ppf((1 + p) / 2)
                d[f"het_cov_{p}"] = bool(abs(mu.mean() - ref_mean) <= z * sd_mean)
                d[f"het_w_{p}"] = float(2 * z * sd_mean)
        rows.append(d)
    slices = pd.DataFrame(rows)
    slices.to_csv(EV / "d1_coverage_wallmean_slices.csv", index=False)

    summary = []
    for schedule in ("4-frame", "3-frame", "all"):
        g = slices if schedule == "all" else slices[slices.schedule == schedule]
        for p in PROBS:
            cols = [f"cov_{p}", f"w_{p}"] + ([f"het_cov_{p}", f"het_w_{p}"] if col.het_scale else [])
            a = g.groupby("subject")[cols].mean()
            summary.append(
                dict(
                    schedule=schedule,
                    nominal=p,
                    n_animals=len(a),
                    n_slices=len(g),
                    diffusion_coverage=a[f"cov_{p}"].mean(),
                    diffusion_cov_ci=boot(a[f"cov_{p}"].values),
                    diffusion_width_ms=a[f"w_{p}"].mean(),
                    het_indep_coverage=a[f"het_cov_{p}"].mean() if col.het_scale else np.nan,
                    het_indep_width_ms=a[f"het_w_{p}"].mean() if col.het_scale else np.nan,
                )
            )
    summary = pd.DataFrame(summary)
    summary.to_csv(EV / "d1_coverage_wallmean.csv", index=False)
    spearman = {
        a: spearmanr(g.diff_sd, g.abs_err)[0]
        for a, g in slices[slices.schedule == "4-frame"].groupby("subject")
        if len(g) > 3
    }
    return slices, summary, spearman


def runtimes() -> pd.DataFrame:
    """Training and sampling times recorded in the run files."""
    rows = []
    for k in FOLDS:
        path = RD / f"d1_f{k}_s0" / "samples.npz"
        if path.exists():
            q = np.load(path)
            rows.append(
                dict(
                    model=f"diffusion fold {k}",
                    iterations=int(q["iters"]),
                    train_sec=float(q["train_sec"]),
                    sample_sec=float(q["sample_sec"]),
                    K=int(q["K"]),
                    n_slices=len(q["case_ids"]),
                )
            )
        for arm in ("det", "het"):
            for s in SEEDS:
                path = RD / f"{arm}_f{k}_s{s}" / "pred.npz"
                if path.exists():
                    q = np.load(path)
                    rows.append(
                        dict(
                            model=f"{arm} U-Net fold {k} seed {s}",
                            iterations=6000,
                            train_sec=float(q["train_sec"]),
                            sample_sec=float(q["infer_sec"]),
                            K=1,
                            n_slices=len(q["case_ids"]),
                        )
                    )
    out = pd.DataFrame(rows)
    out.to_csv(EV / "d1_runtime.csv", index=False)
    return out


# --------------------------------------------------------------------------------------------------------------
# Report and figures
# --------------------------------------------------------------------------------------------------------------
def write_summary(t: dict, order: list[str], col: Collected, parts: dict) -> None:
    """Write d1_summary.md from the result tables (nothing is typed by hand)."""
    sch = t["schedule"]
    with open(EV / "d1_summary.md", "w") as f:
        f.write(
            "# 0/30 diffusion pilot (folds 4 and 0; 5 animals; exploratory; generated by d1_eval.py)\n\n"
            "Missing files: " + (", ".join(col.missing) or "none") + "\n\n"
            "## Animal-level MAE / bias / slice wall-mean error (ms)\n\n"
        )
        for schedule in ("4-frame", "3-frame"):
            g = sch[sch.schedule == schedule].set_index("method").loc[[m for m in order if m in set(sch.method)]]
            cols = ["mae", "bias", "wall_mean_err", "n_animals", "n_visits", "n_slices"]
            f.write(f"### schedule {schedule}\n\n" + g[cols].round(2).to_markdown() + "\n\n")
        paired_cols = [
            "schedule",
            "method",
            "vs",
            "n_animals",
            "mean_diff",
            "ci_lo",
            "ci_hi",
            "median_diff",
            "n_improved",
        ]
        f.write(
            "## Paired animal-level MAE differences (5 animals: ranges, not precise CIs)\n\n"
            + t["paired"][paired_cols].round(2).to_markdown(index=False)
            + "\n\n## Invalid / bounded / excluded before the common mask\n\n"
            + t["inv"].round(1).to_markdown(index=False)
            + "\n\n## Visit-level variation (4-frame)\n\n"
            + t["variation"].round(3).to_markdown(index=False)
            + "\n\n## Uncertainty: Spearman of uncertainty vs |error| (voxels; per animal)\n\n"
            + parts["spearman"].round(3).to_markdown(index=False)
            + "\n\n## Risk-coverage summary (animal-level)\n\n"
            + parts["aurc"].round(3).to_markdown(index=False)
            + "\n\n## Voxel interval coverage by animal (diffusion vs Laplace, uncalibrated)\n\n"
            + parts["voxel_cov"]
            .groupby(["schedule", "method", "nominal"])[["coverage", "mean_width_ms"]]
            .mean()
            .round(3)
            .to_markdown()
            + "\n\n## Wall-mean intervals (per-sample wall means; het = independence assumption, not valid)\n\n"
            + parts["wall_cov"].round(3).to_markdown(index=False)
            + "\n\nDiffusion wall-mean sample SD vs |wall-mean error|, Spearman per animal: "
            + str({a: round(v, 2) for a, v in parts["wall_spearman"].items()})
            + "\n\n## Runtime\n\n"
            + parts["runtime"].round(1).to_markdown(index=False)
            + "\n"
        )


def plot_risk_coverage(curves: pd.DataFrame, voxel_cov: pd.DataFrame) -> None:
    """Risk-coverage curves (left) and voxel interval calibration (right)."""
    fig, (a0, a1) = plt.subplots(1, 2, figsize=(12, 4.5))
    common = curves[(curves.schedule == "4-frame") & (curves.point_estimator == COMMON_POINT)]
    for name in (
        "diffusion sample SD",
        "heteroscedastic U-Net scale",
        "prediction level",
        "low 30 ms signal",
        "random",
    ):
        q = common[common.uncertainty == name]
        if len(q):
            a0.plot(q.coverage, q.risk, marker="o", ms=3, label=name)
    q = common[common.uncertainty == "random"]
    a0.plot(q.coverage, q.oracle, "k--", label="oracle (rank by true |error|)")
    a0.set_xlabel("fraction of wall voxels retained (lowest uncertainty first)")
    a0.set_ylabel("MAE of retained voxels (ms)")
    a0.set_title("Risk-coverage, common predictor = matched det U-Net (animal mean, 4-frame)", fontsize=9)
    a0.legend(fontsize=7)
    for method, g in voxel_cov[voxel_cov.schedule == "4-frame"].groupby("method"):
        t = g.groupby("nominal").coverage.mean()
        a1.plot(t.index, t.values, marker="o", label=method)
    a1.plot([0.4, 1], [0.4, 1], "k:")
    a1.set_xlabel("nominal central coverage")
    a1.set_ylabel("empirical voxel coverage of the scanner map (animal mean)")
    a1.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(EV / "d1_riskcov.png", dpi=110)
    plt.close(fig)


def plot_cases(col: Collected, masks: dict[str, np.ndarray], s: pd.DataFrame) -> None:
    """One representative fold-0 slice at the median 0/30 fit error (4-frame)."""
    fold0 = s[(s.method == "fit clipped") & (s.fold == 0) & (s.schedule == "4-frame")].sort_values("mae")
    selected = [fold0.iloc[len(fold0) // 2].case_id]
    fig, ax = plt.subplots(len(selected), 6, figsize=(17, 3.1 * len(selected)), squeeze=False)
    for r, cid in enumerate(selected):
        if cid not in col.samples:
            continue
        c, m = case(cid), masks[cid]
        ys, xs = np.where(c["wall"])
        box = (
            slice(max(ys.min() - 12, 0), ys.max() + 13),
            slice(max(xs.min() - 12, 0), xs.max() + 13),
        )
        det = col.pred[DET][0][cid][0]
        diff = col.pred[DIFF_MEAN][0][cid][0]
        panels = [
            ("reference", np.where(c["wall"], c["ref"], np.nan), "viridis", (0, 160)),
            (DET, np.where(c["wall"], det, np.nan), "viridis", (0, 160)),
            (DIFF_MEAN, np.where(c["wall"], diff, np.nan), "viridis", (0, 160)),
            (
                "diffusion sample SD",
                np.where(m, col.samples[cid].std(0, ddof=1), np.nan),
                "magma",
                (0, 25),
            ),
            ("diffusion mean - ref", np.where(m, diff - c["ref"], np.nan), "RdBu_r", (-30, 30)),
            ("|error| det U-Net", np.where(m, np.abs(det - c["ref"]), np.nan), "magma", (0, 25)),
        ]
        for j, (title, image, cmap, (vmin, vmax)) in enumerate(panels):
            ax[r, j].imshow(image[box], origin="lower", cmap=cmap, vmin=vmin, vmax=vmax)
            ax[r, j].set_xticks([])
            ax[r, j].set_yticks([])
            ax[r, j].set_title((title + "\n" if r == 0 else "") + (cid if j == 0 else ""), fontsize=8)
    fig.tight_layout()
    fig.savefig(EV / "d1_cases.png", dpi=100)
    plt.close(fig)


def main() -> None:
    EV.mkdir(parents=True, exist_ok=True)
    val = cases[cases.fold.isin(FOLDS)].reset_index(drop=True)
    ids = list(val.case_id)
    sub = val.set_index("case_id")
    col = collect(FOLDS)
    col.ids = ids
    masks = common_masks(col, ids)
    _, s = slice_table(col, ids, masks)
    order = method_order(col)
    tables = point_tables(s, order)
    spearman, curves, aurc = uncertainty_tables(col, sub, masks)
    voxel_cov = voxel_coverage(col, sub, masks)
    _, wall_cov, wall_spearman = wall_mean_coverage(col, sub, masks)
    runtime = runtimes()
    parts = dict(
        spearman=spearman,
        aurc=aurc,
        voxel_cov=voxel_cov,
        wall_cov=wall_cov,
        wall_spearman=wall_spearman,
        runtime=runtime,
    )
    write_summary(tables, order, col, parts)
    plot_risk_coverage(curves, voxel_cov)
    plot_cases(col, masks, s)
    print((EV / "d1_summary.md").read_text()[:1500])


if __name__ == "__main__":
    main()
