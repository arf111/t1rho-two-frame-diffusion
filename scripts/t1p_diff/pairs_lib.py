"""Input pairs for the direct-map and fit-correction U-Nets.

Pairs (times in ms): 0_60 (primary), 0_30, 30_60.

Normalisation: every frame of a case is divided by s = the 99th percentile of the EARLIER input frame (so that s
uses only images that are inputs), then (x-0.5)/0.5.

Conventional two-point fit: T = dt / ln(S_a/S_b) (dt = 60, 30, 30 ms); invalid (non-positive or non-decaying)
-> flagged, filled with the 160 ms ceiling for the fit-correction input only.
"""

from __future__ import annotations

import numpy as np
from dd_modules.unet import UNet
from nets import build_unet
from t1p_common import OUT, load_case, to_unit

PAIRS: dict[str, tuple[tuple[str, ...], float]] = {
    "0_60": (("f0", "f60"), 60.0),
    "0_30": (("f0", "f30"), 30.0),
    "30_60": (("f30", "f60"), 30.0),
}
T_CEILING_MS = 160.0


def build(case_id: str, pair: str) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """Return X (2,192,126), T (two-point fit in ms, NaN where invalid) and the case arrays."""
    c = load_case(case_id)
    aux = np.load(OUT / "aux" / f"{case_id}.npz")
    frames = dict(f0=c["f0"], f30=aux["f30"], f60=c["f60"])
    names, dt = PAIRS[pair]
    fr = [frames[n].astype(np.float32) for n in names]
    scale = max(float(np.percentile(fr[0][fr[0] > 0], 99)), 1e-6)
    x = np.stack([(f / scale - 0.5) / 0.5 for f in fr])
    sa, sb = fr
    with np.errstate(all="ignore"):
        ok = (sa > 0) & (sb > 0) & (sb < sa)
        t = np.where(ok, dt / np.log(np.where(ok, sa, 1) / np.where(ok, sb, 1)), np.nan)
    return x, t, c


def fit_inputs(t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fit map in unit scale (invalid -> 160 ms ceiling) and the invalid-voxel flag."""
    bad = ~np.isfinite(t)
    filled = np.where(bad, T_CEILING_MS, np.clip(t, 0, T_CEILING_MS))
    return to_unit(filled).astype(np.float32), bad.astype(np.float32)


def make_net(arm: str, pair: str) -> UNet:
    """U-Net for `pair`; the fit-correction arm gets two extra input channels (fit map and flag)."""
    return build_unet(2 + (2 if arm == "fitcorr" else 0), 1)
