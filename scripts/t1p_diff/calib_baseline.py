"""Per-voxel mismatch of the 30 ms log signal relative to a mono-exponential decay.

delta = ln S30 - (ln S0 + ln S60a) / 2, computed from the three acquired motion-corrected frames only (no scanner
map). delta = 0 for a perfect mono-exponential. The calibrated 30 ms log signal is y30c = y30 - delta, which gives

  0/30 fit:  T = 30 / (y0 - y30c) = 30 / (y0 - y30 + delta)

`cv_baselines.py` averages delta over the TRAINING animals of each fold (per-animal median over wall voxels) and
passes it to the two-point fit; validation animals never contribute.
"""

from __future__ import annotations

import numpy as np

FLOOR = 0.05  # minimum normalised signal (by the p99 of the 0 ms frame) for a voxel to be used


def delta_vox(
    c: dict[str, np.ndarray],
    aux: dict[str, np.ndarray],
    floor: float = FLOOR,
    wall: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Return per-voxel delta and r = ln(S0 / S60) for the voxels with all three signals >= `floor`."""
    scale = float(np.percentile(c["f0"][c["f0"] > 0], 99))
    s0, s60, s30 = c["f0"] / scale, c["f60"] / scale, aux["f30"] / scale
    region = c["wall"] if wall else np.ones_like(c["wall"])
    ok = region & (s0 >= floor) & (s30 >= floor) & (s60 >= floor)
    delta = np.log(s30[ok]) - 0.5 * (np.log(s0[ok]) + np.log(s60[ok]))
    r = np.log(s0[ok] / s60[ok])
    return delta, r
