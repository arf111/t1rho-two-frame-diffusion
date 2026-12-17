"""Shared pieces for the few-frame T1rho experiments: paths, data loading, padding and unit scaling.

Everything is in ms unless stated. Slices are 192x126; networks see them padded by one column per side
(192x128, reflect) and the output is cropped back.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/t1p_diffusion"

# Target clipped to [0, T_MAX] ms, then mapped to [-1, 1] (99.9th percentile of wall values is 153.7 ms).
T_MAX = 160.0


def load_case(cid: str) -> dict[str, np.ndarray]:
    """Load the preprocessed arrays of one slice (f0, f60, ref, wall, valid, roi)."""
    z = np.load(OUT / "data" / f"{cid}.npz")
    return {k: z[k] for k in z.files}


def pad(a: np.ndarray, mode: str = "reflect") -> np.ndarray:
    """Pad the last axis by one column on each side."""
    return np.pad(a, ((0, 0),) * (a.ndim - 2) + ((0, 0), (1, 1)), mode=mode)


def crop(a: np.ndarray) -> np.ndarray:
    """Inverse of `pad`."""
    return a[..., 1:-1]


def to_unit(ref_ms: np.ndarray) -> np.ndarray:
    """Map T1rho in ms (clipped to [0, T_MAX]) to [-1, 1]."""
    return np.clip(ref_ms, 0, T_MAX) / T_MAX * 2 - 1


def to_ms(x: np.ndarray) -> np.ndarray:
    """Inverse of `to_unit` (input clipped to [-1, 1])."""
    return (np.clip(x, -1, 1) + 1) / 2 * T_MAX
