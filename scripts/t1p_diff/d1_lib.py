"""Stage-A diffusion pilot (0/30, exploratory): shared data code.

Held-out fold k (animal-grouped), training = all other folds. Per slice (all 192x126, padded to 192x128
inside the networks):

  X       the two measured inputs, normalised as in the CV (0 ms and 30 ms frames, p99 of the 0 ms frame,
          (x-0.5)/0.5)
  anchor  training-only calibrated 0/30 two-point fit (delta estimated on the fold's TRAINING animals,
          cv/calib_by_fold.json), clipped to 0-160 ms, unit scale (ms/80-1); invalid fit -> 160 ms ceiling
          and flag=1. Computed from the two inputs only.
  wall    the supplied LV-wall mask (a manual annotation drawn on the scanner T1rho map series; therefore it
          is NOT derivable from the two inference frames -> 'supplied-mask pilot')
  lossm   wall & valid (valid = 0<reference<409.5 & f0>0 & f60>0: reference-dependent, training loss only)
  y       reference map, clipped to 0-160 ms, unit scale

Network conditioning (5 channels) = [X0, X1, anchor, flag, wall].
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import torch
from cv_baselines import fit_pair
from cv_lib import CV
from pairs_lib import build
from t1p_common import OUT, load_case, pad, to_unit

T_CEILING_MS = 160.0


def delta_fold(k: int) -> float:
    """Training-only 30 ms log-signal offset (delta) of fold `k`, from cv/calib_by_fold.json."""
    with open(CV / "calib_by_fold.json") as f:
        return float(json.load(f)[str(k)]["delta"])


def slice_arrays(cid: str, delta: float) -> dict:
    """Build all per-slice arrays (see module docstring) for case `cid`."""
    c = load_case(cid)
    aux = np.load(OUT / "aux" / f"{cid}.npz")
    x, _, _ = build(cid, "0_30")
    frames = dict(
        f0=c["f0"].astype(np.float64),
        f30=aux["f30"].astype(np.float64),
        f60=c["f60"].astype(np.float64),
    )
    t_cal = fit_pair(frames, "0_30", delta)
    bad = ~np.isfinite(t_cal)
    anchor = to_unit(np.where(bad, T_CEILING_MS, np.clip(t_cal, 0, T_CEILING_MS))).astype(np.float32)
    return dict(
        X=x.astype(np.float32),
        anchor=anchor,
        flag=bad.astype(np.float32),
        wall=c["wall"].astype(np.float32),
        lossm=(c["wall"] & c["valid"]).astype(np.float32),
        y=to_unit(c["ref"]).astype(np.float32),
        c=c,
        T_cal=t_cal,
    )


def load_fold(sub: pd.DataFrame, delta: float) -> dict:
    """Stack all slices of `sub` into padded tensors: cond (N,5,192,128), anchor, wall, lossm, y."""
    arrays = [slice_arrays(r.case_id, delta) for r in sub.itertuples()]

    def stack(key: str, mode: str = "reflect") -> torch.Tensor:
        padded = [pad(a[key][None] if a[key].ndim == 2 else a[key], mode) for a in arrays]
        return torch.tensor(np.stack(padded), dtype=torch.float32)

    cond = torch.cat([stack("X"), stack("anchor"), stack("flag", "constant"), stack("wall", "constant")], 1)
    return dict(
        cond=cond,
        anchor=stack("anchor"),
        wall=stack("wall", "constant"),
        lossm=stack("lossm", "constant"),
        y=stack("y"),
        ids=list(sub.case_id),
        arrays=arrays,
    )
