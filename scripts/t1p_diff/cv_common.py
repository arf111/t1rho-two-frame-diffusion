"""Shared evaluation machinery for the animal-level CV analyses.

Prediction loading, common masks, per-slice metrics, animal-level aggregation and animal-bootstrap CIs.
Reference = scanner map built from the same acquisition (shared-acquisition reference, not independent accuracy).
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd
from cv_lib import CV
from scipy.ndimage import binary_erosion
from t1p_common import OUT, load_case

EV = OUT / "evaluation"
BINS = [0, 55, 70, 85, 1e9]  # reference-T1rho bins (ms) for the bias/MAE breakdown
MIN_VOXELS = 5  # minimum voxels for a sub-region (central/boundary/bin) metric
T_MAX_MS = 160.0

cases = pd.read_csv(OUT / "cases.csv")
cases["schedule"] = cases.durations.map({"0;30;60": "3-frame", "0;30;60;60": "4-frame"})
_CASE_CACHE: dict[str, dict[str, np.ndarray]] = {}


def case(cid: str) -> dict[str, np.ndarray]:
    """Cached `load_case`."""
    if cid not in _CASE_CACHE:
        _CASE_CACHE[cid] = load_case(cid)
    return _CASE_CACHE[cid]


def load_base(k: int) -> np.lib.npyio.NpzFile:
    """Baseline predictions of fold `k` written by cv_baselines.py."""
    return np.load(CV / f"base_f{k}.npz")


def _mean_abs(e: np.ndarray, m: np.ndarray) -> float:
    return float(np.abs(e[m]).mean()) if m.sum() >= MIN_VOXELS else np.nan


def slice_metrics(t: np.ndarray, t_unc: np.ndarray | None, cid: str, common: np.ndarray) -> dict[str, float]:
    """Per-slice metrics of prediction `t` (ms) over the common mask `common` (wall & valid & finite for all methods).

    Also reports what the method loses before masking (NaN count, unclipped values outside 0-160 ms), the
    central/boundary split of the wall and a breakdown by reference-value bin.
    """
    c = case(cid)
    wall_valid = c["wall"] & c["valid"]
    finite = np.isfinite(t)
    m = common & finite
    ref = c["ref"]
    e = t - ref
    core = binary_erosion(c["wall"], iterations=1)
    central, boundary = m & core, m & ~core
    wv_finite = wall_valid & finite
    n_outside = int(((t_unc[wv_finite] < 0) | (t_unc[wv_finite] > T_MAX_MS)).sum()) if t_unc is not None else 0
    d = dict(
        n_wall_valid=int(wall_valid.sum()),
        n_method_nan=int((wall_valid & ~finite).sum()),
        n_unc_outside=n_outside,
        n_common=int(m.sum()),
        n_excl_common=int((wall_valid & ~common).sum()),
        mae=float(np.abs(e[m]).mean()),
        bias=float(e[m].mean()),
        wall_mean_err=float(t[m].mean() - ref[m].mean()),
        mean_T=float(t[m].mean()),
        mean_ref=float(ref[m].mean()),
        mae_central=_mean_abs(e, central),
        mae_boundary=_mean_abs(e, boundary),
        n_central=int(central.sum()),
        n_boundary=int(boundary.sum()),
    )
    for b in range(len(BINS) - 1):
        in_bin = m & (ref >= BINS[b]) & (ref < BINS[b + 1])
        d[f"n_b{b}"] = int(in_bin.sum())
        d[f"bias_b{b}"] = float(e[in_bin].mean()) if in_bin.sum() >= MIN_VOXELS else np.nan
        d[f"mae_b{b}"] = _mean_abs(e, in_bin)
    return d


def boot(vals: np.ndarray, n: int = 10000, seed: int = 0) -> tuple[float, float]:
    """95% percentile bootstrap interval of the mean over `vals` (one value per animal)."""
    v = np.asarray(vals, float)
    v = v[np.isfinite(v)]
    if len(v) < 2:
        return (np.nan, np.nan)
    rs = np.random.RandomState(seed)
    idx = rs.randint(0, len(v), (n, len(v)))
    means = v[idx].mean(1)
    return (float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5)))


def paired_table(
    s: pd.DataFrame,
    key: str,
    ref_method: str,
    metric: str = "mae",
    subset: Callable[[pd.DataFrame], pd.Series] | None = None,
) -> pd.DataFrame:
    """Paired difference of every method vs `ref_method` over animals, with an animal bootstrap interval.

    `s` is the slice-level table (seed-averaged); animal values are means over the animal's slices.
    """
    d = s if subset is None else s[subset(s)]
    a = d.groupby(["method", "subject"])[metric].mean().unstack("method")
    rows = []
    for m in a.columns:
        if m == ref_method:
            continue
        diff = (a[m] - a[ref_method]).dropna()
        lo, hi = boot(diff.values)
        rows.append(
            dict(
                group=key,
                method=m,
                vs=ref_method,
                n_animals=len(diff),
                mean_diff=diff.mean(),
                ci_lo=lo,
                ci_hi=hi,
                median_diff=diff.median(),
                n_improved=int((diff < 0).sum()),
                method_mean=a[m].dropna().mean(),
                ref_mean=a[ref_method].dropna().mean(),
            )
        )
    return pd.DataFrame(rows)
