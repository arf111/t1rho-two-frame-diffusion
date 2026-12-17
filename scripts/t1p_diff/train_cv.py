#!/usr/bin/env python
"""Animal-level CV run: direct-map or fit-correction U-Net for one input pair and one held-out fold.

Recipe: 6000 iterations, batch 8, lr 1e-4, AdamW (no weight decay), EMA 0.999 (final EMA weights only),
ROI-masked L1 loss, random flips, per-seed RandomState.

  python scripts/t1p_diff/train_cv.py --pair 0_60 --arm direct --fold 3 --seed 0

Outputs: outputs/t1p_diffusion/runs_cv/<pair>_<arm>_f<fold>_s<seed>/
{config.json, log.csv, pred.npz (T clipped, T_unc, case_ids, train_sec, infer_sec)}.
An existing finished run is never overwritten.
"""

from __future__ import annotations

import argparse
import copy
import json
import time

import numpy as np
import pandas as pd
import torch
from cv_lib import RUNS, load_set_cv, predict_unc, split
from nets import GRAD_CLIP, ema_update, random_flip
from pairs_lib import make_net

BATCH_SIZE = 8
LEARNING_RATE = 1e-4
LOG_EVERY = 100
SMOKE_ITERS = 30
DEVICE = "cuda"


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pair", required=True)
    ap.add_argument("--arm", required=True, choices=["direct", "fitcorr"])
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--iters", type=int, default=6000)
    ap.add_argument("--smoke", action="store_true", help="very short run on a few slices")
    return ap.parse_args()


def masked_l1(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """L1 over the mask voxels."""
    return (mask * (pred - target).abs()).sum() / mask.sum().clamp(min=1)


def main() -> None:
    a = parse_args()
    tag = f"{a.pair}_{a.arm}_f{a.fold}_s{a.seed}"
    run = RUNS / (("smoke_" if a.smoke else "") + tag)
    run.mkdir(parents=True, exist_ok=True)
    if (run / "pred.npz").exists() and not a.smoke:
        print("exists", tag)
        return
    train, val = split(a.fold)
    if a.smoke:
        a.iters = SMOKE_ITERS
        train, val = train.head(40), val.head(6)
    x_tr, y_tr, roi_tr, fit_tr, _ = load_set_cv(train, a.pair, a.arm)
    torch.manual_seed(a.seed)
    rs = np.random.RandomState(a.seed)
    net = make_net(a.arm, a.pair).to(DEVICE)
    ema = copy.deepcopy(net).eval().requires_grad_(False)
    opt = torch.optim.AdamW(net.parameters(), lr=LEARNING_RATE, weight_decay=0.0)

    with torch.no_grad():  # the fit-correction head must start at the conventional fit (zero residual)
        probe = torch.cat([x_tr[:4], fit_tr[:4]], 1) if a.arm == "fitcorr" else x_tr[:4]
        init_out = net.eval()(probe.to(DEVICE), torch.ones(4, device=DEVICE)).abs().max().item()
    if a.arm == "fitcorr":
        assert init_out == 0.0, init_out
    config = dict(
        vars(a),
        n_train=len(train),
        n_val=len(val),
        train_animals=sorted(set(train.subject)),
        val_animals=sorted(set(val.subject)),
        init_output_max_abs=init_out,
    )
    with open(run / "config.json", "w") as f:
        json.dump(config, f)

    t0 = time.time()
    log = []
    for it in range(1, a.iters + 1):
        net.train()
        idx = torch.tensor(rs.randint(0, len(x_tr), BATCH_SIZE))
        flips = (rs.rand() < 0.5, rs.rand() < 0.5)
        x, y, mask = (t[idx].to(DEVICE) for t in (x_tr, y_tr, roi_tr))
        fit = fit_tr[idx].to(DEVICE) if a.arm == "fitcorr" else None
        x, y, mask, fit = random_flip(flips, x, y, mask, fit)
        ones = torch.ones(BATCH_SIZE, device=DEVICE)
        if a.arm == "fitcorr":
            out = net(torch.cat([x, fit], 1), ones)
            loss = masked_l1(fit[:, 0:1] + out, y, mask)
        else:
            loss = masked_l1(net(x, ones), y, mask)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), GRAD_CLIP)
        opt.step()
        assert torch.isfinite(loss)
        ema_update(ema, net)
        if it % LOG_EVERY == 0:
            log.append(dict(it=it, loss=float(loss), sec=time.time() - t0))
    train_sec = time.time() - t0
    pd.DataFrame(log).to_csv(run / "log.csv", index=False)

    x_va, _, _, fit_va, meta = load_set_cv(val, a.pair, a.arm)
    t1 = time.time()
    t_ms, t_unc = predict_unc(ema, a.arm, x_va, fit_va, DEVICE)
    np.savez_compressed(
        run / "pred.npz",
        T=t_ms,
        T_unc=t_unc,
        case_ids=np.array([m[0] for m in meta]),
        train_sec=train_sec,
        infer_sec=time.time() - t1,
    )
    print(f"DONE {tag} {train_sec:.0f}s", flush=True)


if __name__ == "__main__":
    main()
