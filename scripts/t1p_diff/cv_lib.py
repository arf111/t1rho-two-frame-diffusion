"""Shared pieces for the animal-level 5-fold cross-validation.

Held-out fold k, training = all other folds. Not a test set: all folds were inspected during development.
Differences to `pairs_lib.load_set`: no 'fold 3 absent' assertion (the CV deliberately includes fold 3 with
disclosure); everything else (normalisation, fit, masks, network) is imported unchanged from `pairs_lib`.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from pairs_lib import build, fit_inputs
from t1p_common import OUT, crop, pad, to_ms, to_unit

CV = OUT / "cv"
RUNS = OUT / "runs_cv"
BATCH = 16


def split(k: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (training cases, validation cases) for held-out fold `k`; animals never straddle the split."""
    cases = pd.read_csv(OUT / "cases.csv")
    tr, va = cases[cases.fold != k], cases[cases.fold == k]
    assert not set(tr.subject) & set(va.subject) and len(va) > 0
    return tr.reset_index(drop=True), va.reset_index(drop=True)


def _tensor(arrays: list[np.ndarray]) -> torch.Tensor:
    return torch.tensor(np.stack(arrays), dtype=torch.float32)


def load_set_cv(
    sub: pd.DataFrame, pair: str, arm: str
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, list]:
    """Load inputs X, targets Y (unit scale), ROI masks R, optional fit channels FU and per-case metadata."""
    xs, ys, rois, fits, meta = [], [], [], [], []
    for r in sub.itertuples():
        x, t, c = build(r.case_id, pair)
        xs.append(pad(x))
        ys.append(pad(to_unit(c["ref"])[None]))
        rois.append(pad(c["roi"][None].astype(np.float32), "constant"))
        if arm == "fitcorr":
            fit_unit, fit_flag = fit_inputs(t)
            fits.append(np.concatenate([pad(fit_unit[None]), pad(fit_flag[None], "constant")]))
        meta.append((r.case_id, c, t))
    return (
        _tensor(xs),
        _tensor(ys),
        _tensor(rois),
        (_tensor(fits) if arm == "fitcorr" else None),
        meta,
    )


@torch.no_grad()
def predict_unc(
    net: torch.nn.Module,
    arm: str,
    x_all: torch.Tensor,
    fit_all: torch.Tensor | None,
    dev: str = "cuda",
) -> tuple[np.ndarray, np.ndarray]:
    """Return (T clipped to 0-160 ms, T unclipped in ms) at 192x126."""
    net.eval()
    outs = []
    for i in range(0, len(x_all), BATCH):
        x = x_all[i : i + BATCH].to(dev)
        inp = torch.cat([x, fit_all[i : i + BATCH].to(dev)], 1) if arm == "fitcorr" else x
        out = net(inp, torch.ones(len(x), device=dev)).cpu()
        outs.append((fit_all[i : i + BATCH][:, 0:1] + out) if arm == "fitcorr" else out)
    u = crop(torch.cat(outs).numpy())[:, 0]
    return to_ms(u).astype(np.float32), ((u + 1) / 2 * 160.0).astype(np.float32)
