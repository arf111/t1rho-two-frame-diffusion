"""Deterministic baselines for the animal-level CV.

No learned parameters except the per-fold calibration delta and the constant, both estimated on the TRAINING
animals of the fold:

  fit       conventional two-point fit of the pair (invalid -> NaN)
  calib     fit with the training-only 30 ms calibration (delta = mean over training animals of the per-animal
            median of ln S30 - (ln S0 + ln S60a) / 2 over wall voxels with S >= 0.05 of the 0 ms p99);
            equals 'fit' for 0_60
  const     training-mean reference over wall&valid voxels (single number per fold)

Outputs: outputs/t1p_diffusion/cv/base_f<k>.npz with keys <method>_<pair> -> (n_val,192,126) float32
(NaN where undefined) plus case_ids; cv/calib_by_fold.json.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from calib_baseline import delta_vox
from cv_lib import CV, split
from t1p_common import OUT, load_case

PAIRS3 = ("0_60", "0_30", "30_60")
MIN_DELTA_VOXELS = 20
N_FOLDS = 5

Frames = dict[str, np.ndarray]
Case = dict[str, np.ndarray]


def frames(cid: str) -> tuple[Case, Frames]:
    """Return the case arrays and the float64 frames f0, f30, f60 of one slice."""
    c = load_case(cid)
    aux = np.load(OUT / "aux" / f"{cid}.npz")
    return c, dict(
        f0=c["f0"].astype(np.float64),
        f30=aux["f30"].astype(np.float64),
        f60=c["f60"].astype(np.float64),
    )


def fit_pair(f: Frames, pair: str, delta: float = 0.0) -> np.ndarray:
    """Two-point fit with the calibrated 30 ms log signal y30c = y30 - delta.

    NaN where a frame is <= 0 or the log-ratio is <= 0.
    """
    with np.errstate(all="ignore"):
        l0, l30, l60 = np.log(f["f0"]), np.log(f["f30"]) - delta, np.log(f["f60"])
        numerator, y = {
            "0_60": (60.0, l0 - l60),
            "0_30": (30.0, l0 - l30),
            "30_60": (30.0, l30 - l60),
        }[pair]
        ok = np.isfinite(y) & (y > 0)
        return np.where(ok, numerator / np.where(ok, y, 1), np.nan)


def delta_for(train: pd.DataFrame) -> tuple[float, dict[str, float]]:
    """Mean over training animals of the per-animal median delta (and the per-animal values)."""
    per_animal: dict[str, list[np.ndarray]] = {}
    for r in train.itertuples():
        c, _ = frames(r.case_id)
        aux = np.load(OUT / "aux" / f"{r.case_id}.npz")
        delta, _ = delta_vox(c, aux)
        if len(delta) >= MIN_DELTA_VOXELS:
            per_animal.setdefault(r.subject, []).append(delta)
    medians = {k: float(np.median(np.concatenate(v))) for k, v in per_animal.items()}
    return float(np.mean(list(medians.values()))), medians


def run_fold(k: int, calibration: dict) -> None:
    """Compute and save all baselines of validation fold `k`."""
    train, val = split(k)
    delta, per_animal = delta_for(train)
    calibration[k] = dict(
        delta=delta,
        per_animal=per_animal,
        n_animals=len(per_animal),
        train_animals=sorted(per_animal),
    )
    train_frames = {r.case_id: frames(r.case_id) for r in train.itertuples()}
    val_frames = [frames(r.case_id)[1] for r in val.itertuples()]
    out: dict[str, np.ndarray] = dict(case_ids=np.array(list(val.case_id)))
    const = float(np.mean(np.concatenate([c["ref"][c["wall"] & c["valid"]] for c, _ in train_frames.values()])))
    for pair in PAIRS3:
        pair_delta = 0.0 if pair == "0_60" else delta
        out[f"fit_{pair}"] = np.stack([fit_pair(f, pair).astype(np.float32) for f in val_frames])
        out[f"calib_{pair}"] = np.stack([fit_pair(f, pair, pair_delta).astype(np.float32) for f in val_frames])
        out[f"const_{pair}"] = np.full(out[f"fit_{pair}"].shape, const, np.float32)
    np.savez_compressed(CV / f"base_f{k}.npz", **out)
    print("fold", k, "delta", round(delta, 4), "const", round(const, 1), flush=True)


def main() -> None:
    CV.mkdir(parents=True, exist_ok=True)
    calibration: dict = {}
    for k in range(N_FOLDS):
        run_fold(k, calibration)
    with open(CV / "calib_by_fold.json", "w") as f:
        json.dump(calibration, f, indent=1)


if __name__ == "__main__":
    main()
