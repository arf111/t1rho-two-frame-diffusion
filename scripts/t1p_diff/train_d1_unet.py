#!/usr/bin/env python
"""Matched deterministic and heteroscedastic U-Nets for the 0/30 pilot.

Same inputs as the diffusion model ([X0, X1, anchor, flag, wall]), same loss mask (wall & valid) and the same
recipe as the CV U-Nets: 6000 iterations, batch 8, lr 1e-4, AdamW, EMA 0.999, flips, final EMA weights.

  --arm det : 1 output (map, unit scale), masked L1.
  --arm het : 2 outputs (map mu, log-scale s), masked Laplace negative log-likelihood |y-mu|/b + log b with
              b = exp(clamp(s, -8, 1)) (unit scale; b_ms = 80 b). Interval for central probability p:
              mu +- b ln(1/(1-p)) (Laplace assumption, uncalibrated).

Outputs: runs_d1/<arm>_f<k>_s<seed>/pred.npz (T clipped ms, T_unc ms, b_ms, case_ids, train_sec, infer_sec).
"""

from __future__ import annotations

import argparse
import copy
import json
import time

import numpy as np
import torch
from cv_lib import split
from d1_lib import delta_fold, load_fold
from nets import GRAD_CLIP, build_unet, ema_update, random_flip
from t1p_common import OUT, crop, to_ms

RD = OUT / "runs_d1"
BATCH_SIZE = 8
LEARNING_RATE = 1e-4
LOG_SCALE_RANGE = (-8.0, 1.0)  # clamp of the Laplace log-scale
MS_PER_UNIT = 80.0  # unit scale is ms / 80 - 1
INFER_BATCH = 16
SMOKE_ITERS = 30
DEVICE = "cuda"


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", required=True, choices=["det", "het"])
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--iters", type=int, default=6000)
    ap.add_argument("--smoke", action="store_true", help="very short run on a few slices")
    return ap.parse_args()


def loss_fn(arm: str, out: torch.Tensor, y: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Masked L1 (det) or masked Laplace negative log-likelihood (het)."""
    denom = mask.sum().clamp(min=1)
    if arm == "det":
        return (mask * (out[:, 0:1] - y).abs()).sum() / denom
    b = torch.exp(out[:, 1:2].clamp(*LOG_SCALE_RANGE))
    return (mask * ((out[:, 0:1] - y).abs() / b + torch.log(b))).sum() / denom


def main() -> None:
    a = parse_args()
    tag = f"{a.arm}_f{a.fold}_s{a.seed}" + ("_smoke" if a.smoke else "")
    run = RD / tag
    run.mkdir(parents=True, exist_ok=True)
    if (run / "pred.npz").exists() and not a.smoke:
        print("exists", tag)
        return
    train, val = split(a.fold)
    delta = delta_fold(a.fold)
    if a.smoke:
        a.iters = SMOKE_ITERS
        train, val = train.head(40), val.head(4)
    d_train, d_val = load_fold(train, delta), load_fold(val, delta)
    torch.manual_seed(a.seed)
    rs = np.random.RandomState(a.seed)
    net = build_unet(in_channel=5, out_channel=2 if a.arm == "het" else 1).to(DEVICE)
    ema = copy.deepcopy(net).eval().requires_grad_(False)
    opt = torch.optim.AdamW(net.parameters(), lr=LEARNING_RATE, weight_decay=0.0)
    config = dict(
        vars(a),
        n_params=sum(p.numel() for p in net.parameters()),
        delta=delta,
        train_animals=sorted(set(train.subject)),
        val_animals=sorted(set(val.subject)),
    )
    with open(run / "config.json", "w") as f:
        json.dump(config, f)

    t0 = time.time()
    ones = torch.ones(BATCH_SIZE, device=DEVICE)
    for _ in range(a.iters):
        net.train()
        idx = torch.tensor(rs.randint(0, len(d_train["y"]), BATCH_SIZE))
        flips = (rs.rand() < 0.5, rs.rand() < 0.5)
        x, y, mask = (d_train[k][idx].to(DEVICE) for k in ("cond", "y", "lossm"))
        x, y, mask = random_flip(flips, x, y, mask)
        loss = loss_fn(a.arm, net(x, ones), y, mask)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), GRAD_CLIP)
        opt.step()
        assert torch.isfinite(loss)
        ema_update(ema, net)
    train_sec = time.time() - t0

    t1 = time.time()
    with torch.no_grad():
        chunks = [d_val["cond"][i : i + INFER_BATCH] for i in range(0, len(d_val["cond"]), INFER_BATCH)]
        out = torch.cat([ema(c.to(DEVICE), torch.ones(len(c), device=DEVICE)).cpu() for c in chunks])
    mu = crop(out[:, 0].numpy())
    result = dict(T=to_ms(mu).astype(np.float32), T_unc=((mu + 1) / 2 * 160).astype(np.float32))
    if a.arm == "het":
        log_scale = np.clip(crop(out[:, 1].numpy()), *LOG_SCALE_RANGE)
        result["b_ms"] = (np.exp(log_scale) * MS_PER_UNIT).astype(np.float32)
    np.savez_compressed(
        run / "pred.npz",
        case_ids=np.array(d_val["ids"]),
        train_sec=train_sec,
        infer_sec=time.time() - t1,
        **result,
    )
    print(f"DONE {tag} {train_sec:.0f}s", flush=True)


if __name__ == "__main__":
    main()
