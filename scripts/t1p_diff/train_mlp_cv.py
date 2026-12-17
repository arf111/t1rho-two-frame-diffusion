#!/usr/bin/env python
"""Voxel-wise MLP control (no spatial context) on exactly the measured inputs of the U-Net for one pair.

Per voxel [S_a, S_b], normalised as for the U-Net (p99 of the earliest input frame, then (x-0.5)/0.5).
Same training animals, targets and ROI voxels (the ROI mask is the U-Net's training loss mask), same loss (L1 in
the unit target space), same iteration count and same evaluation. MLP 2-128-128-128-1 (ELU), tanh output;
Adam lr 1e-3; 8192 ROI voxels per batch; final weights.

  python scripts/t1p_diff/train_mlp_cv.py --pair 0_30 --fold 2 --seed 0
  -> runs_cv/<pair>_mlp_f<fold>_s<seed>/pred.npz
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch
from cv_lib import RUNS, load_set_cv, split
from t1p_common import crop, to_ms

VOXELS_PER_BATCH = 8192
HIDDEN = 128
LEARNING_RATE = 1e-3
SMOKE_ITERS = 30
DEVICE = "cuda"


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pair", required=True)
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--iters", type=int, default=6000)
    ap.add_argument("--smoke", action="store_true", help="very short run on a few slices")
    return ap.parse_args()


def build_mlp() -> torch.nn.Sequential:
    """2-128-128-128-1 MLP with ELU activations and a tanh output (unit target scale)."""
    return torch.nn.Sequential(
        torch.nn.Linear(2, HIDDEN),
        torch.nn.ELU(),
        torch.nn.Linear(HIDDEN, HIDDEN),
        torch.nn.ELU(),
        torch.nn.Linear(HIDDEN, HIDDEN),
        torch.nn.ELU(),
        torch.nn.Linear(HIDDEN, 1),
        torch.nn.Tanh(),
    )


def main() -> None:
    a = parse_args()
    tag = f"{a.pair}_mlp_f{a.fold}_s{a.seed}"
    run = RUNS / (("smoke_" if a.smoke else "") + tag)
    run.mkdir(parents=True, exist_ok=True)
    if (run / "pred.npz").exists() and not a.smoke:
        print("exists", tag)
        return
    train, val = split(a.fold)
    if a.smoke:
        a.iters = SMOKE_ITERS
        train, val = train.head(40), val.head(6)
    x_tr, y_tr, roi_tr, _, _ = load_set_cv(train, a.pair, "direct")
    in_roi = roi_tr[:, 0] > 0.5
    x_vox = x_tr.permute(0, 2, 3, 1)[in_roi].to(DEVICE)
    y_vox = y_tr[:, 0][in_roi].to(DEVICE)
    torch.manual_seed(a.seed)
    gen = torch.Generator(device=DEVICE).manual_seed(a.seed)
    net = build_mlp().to(DEVICE)
    opt = torch.optim.Adam(net.parameters(), lr=LEARNING_RATE)
    config = dict(
        vars(a),
        n_train_slices=len(train),
        n_roi_voxels=int(len(y_vox)),
        train_animals=sorted(set(train.subject)),
        val_animals=sorted(set(val.subject)),
        n_params=sum(p.numel() for p in net.parameters()),
    )
    with open(run / "config.json", "w") as f:
        json.dump(config, f)

    t0 = time.time()
    for _ in range(a.iters):
        i = torch.randint(0, len(y_vox), (VOXELS_PER_BATCH,), device=DEVICE, generator=gen)
        loss = (net(x_vox[i])[:, 0] - y_vox[i]).abs().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    train_sec = time.time() - t0

    x_va, _, _, _, meta = load_set_cv(val, a.pair, "direct")
    t1 = time.time()
    with torch.no_grad():
        unit = net(x_va.permute(0, 2, 3, 1).to(DEVICE))[..., 0].cpu().numpy()
    unit = crop(unit)
    np.savez_compressed(
        run / "pred.npz",
        T=to_ms(unit).astype(np.float32),
        T_unc=((unit + 1) / 2 * 160).astype(np.float32),
        case_ids=np.array([m[0] for m in meta]),
        train_sec=train_sec,
        infer_sec=time.time() - t1,
    )
    print(f"DONE {tag} {train_sec:.0f}s", flush=True)


if __name__ == "__main__":
    main()
