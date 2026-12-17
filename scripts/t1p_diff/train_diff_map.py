#!/usr/bin/env python
"""Wall-restricted conditional diffusion of the 0/30 scanner map (exploratory, supplied-mask pilot).

Held-out fold --fold, training on the other folds. Seeds and sample counts are recorded.

  python scripts/t1p_diff/train_diff_map.py --fold 4 --seed 0 [--iters 20000 --samples 16]
  --checks runs the verification of the diffusion implementation only.

Design:
  data       z = reference map in unit scale (ms/80-1, clipped 0-160 ms). State space = wall voxels only.
  forward    x_t = wall * (sqrt(abar_t) z + sqrt(1-abar_t) eps) + (1-wall) * anchor
             (outside the wall the state is the noise-free calibrated-fit anchor, in training AND sampling)
  network    MONAI DiffusionModelUNet (2D, channels 32/64/128, attention on the last level, ~4.0M params),
             input = [x_t, X0, X1, anchor, flag, wall] (6 channels), output = v (1 channel).
  scheduler  MONAI DDPMScheduler, 1000 steps, linear beta 1e-4..0.02, v-prediction, clip_sample +-1
             (+-1 unit = the physical 0..160 ms range). v target = sqrt(abar) eps - sqrt(1-abar) z.
  loss       masked MSE on v over wall & valid voxels (valid is reference-dependent: training only).
             20,000 iterations, batch 8, lr 1e-4 AdamW, EMA 0.999, grad clip 1, flips, final EMA, no selection.
  sampling   x_T = wall*N(0,I) + (1-wall)*anchor; 1000 ancestral steps via scheduler.step; after EVERY step the
             state outside the wall is reset to the anchor; K samples per slice; clamped to +-1, converted to ms.
  inference  needs the two frames, the calibrated fit (a function of the two frames and the training-only
             delta) and the WALL MASK (manual annotation -> supplied-mask pilot).

Outputs: outputs/t1p_diffusion/runs_d1/<tag>/{config.json, log.csv, ckpt_final.pt, checks.json,
samples.npz (T_ms (n,K,192,126), case_ids, train_sec, sample_sec, K, seed)}.
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from collections.abc import Callable

import numpy as np
import pandas as pd
import torch
from cv_lib import split
from d1_lib import delta_fold, load_fold
from monai.networks.nets import DiffusionModelUNet
from monai.networks.schedulers import DDPMScheduler
from nets import GRAD_CLIP, ema_update, random_flip
from t1p_common import OUT, crop, to_ms

RD = OUT / "runs_d1"
N_TIMESTEPS = 1000
COND_CHANNELS = 5  # X0, X1, anchor, flag, wall
BATCH_SIZE = 8
LEARNING_RATE = 1e-4
LOG_EVERY = 100
SAMPLE_CHUNK = 8
SMOKE_ITERS, SMOKE_SAMPLES = 40, 2
DEVICE = "cuda"

Batch = dict  # output of d1_lib.load_fold


def make(dev: str) -> tuple[DiffusionModelUNet, DDPMScheduler]:
    """Diffusion U-Net (input x_t + 5 conditioning channels) and its DDPM scheduler."""
    net = DiffusionModelUNet(
        spatial_dims=2,
        in_channels=1 + COND_CHANNELS,
        out_channels=1,
        channels=(32, 64, 128),
        attention_levels=(False, False, True),
        num_res_blocks=2,
        num_head_channels=(0, 0, 32),
        norm_num_groups=32,
    ).to(dev)
    scheduler = DDPMScheduler(
        num_train_timesteps=N_TIMESTEPS,
        schedule="linear_beta",
        prediction_type="v_prediction",
        clip_sample=True,
        clip_sample_min=-1.0,
        clip_sample_max=1.0,
        beta_start=1e-4,
        beta_end=0.02,
    )
    return net, scheduler


def noisy_state(
    sch: DDPMScheduler,
    z: torch.Tensor,
    eps: torch.Tensor,
    t: torch.Tensor,
    wall: torch.Tensor,
    anchor: torch.Tensor,
) -> torch.Tensor:
    """Forward process inside the wall; the noise-free anchor outside."""
    return wall * sch.add_noise(original_samples=z, noise=eps, timesteps=t) + (1 - wall) * anchor


def loss_fn(
    net: torch.nn.Module,
    sch: DDPMScheduler,
    z: torch.Tensor,
    cond: torch.Tensor,
    wall: torch.Tensor,
    anchor: torch.Tensor,
    lossm: torch.Tensor,
    t: torch.Tensor | None = None,
    eps: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Masked MSE on the v-prediction target. Returns (loss, noisy state)."""
    t = torch.randint(0, N_TIMESTEPS, (z.shape[0],), device=z.device).long() if t is None else t
    eps = torch.randn_like(z) if eps is None else eps
    x = noisy_state(sch, z, eps, t, wall, anchor)
    v = net(torch.cat([x, cond], 1), t)
    target = sch.get_velocity(z, eps, t)
    return ((lossm * (target - v) ** 2).sum() / lossm.sum().clamp(min=1)), x


@torch.no_grad()
def sample(
    net: torch.nn.Module,
    sch: DDPMScheduler,
    cond: torch.Tensor,
    wall: torch.Tensor,
    anchor: torch.Tensor,
    k: int,
    dev: str,
    seed: int,
    chunk: int = SAMPLE_CHUNK,
) -> torch.Tensor:
    """Draw `k` samples per slice by ancestral sampling. Returns (N, K, H, W) in unit scale."""
    sch.clip_sample = True
    sch.set_timesteps(N_TIMESTEPS)
    gen = torch.Generator(device=dev).manual_seed(seed)
    out = []
    for i in range(0, len(cond), chunk):
        c = cond[i : i + chunk].to(dev).repeat_interleave(k, 0)
        w = wall[i : i + chunk].to(dev).repeat_interleave(k, 0)
        a = anchor[i : i + chunk].to(dev).repeat_interleave(k, 0)
        x = w * torch.randn(a.shape, device=dev, generator=gen) + (1 - w) * a
        for t in sch.timesteps:
            v = net(torch.cat([x, c], 1), t.expand(len(x)).to(dev))
            x_prev, _ = sch.step(v, int(t), x)
            x = w * x_prev + (1 - w) * a  # re-impose the anchor outside the wall at every step
        out.append(x.clamp(-1, 1).view(-1, k, 1, *x.shape[2:])[:, :, 0].cpu())
    return torch.cat(out)


def checks(d: Batch, dev: str, log: Callable[[str], None] = print) -> dict:
    """Verify the implementation on real slices with a randomly initialised network (no training).

    Checks that: the state outside the wall equals the anchor; the forward formula holds inside the wall;
    v converts back to x0; the loss ignores values outside wall & valid; gradients are finite and non-zero; the
    oracle chain recovers z inside the wall and the anchor outside; sampling is finite and within range.
    """
    net, sch = make(dev)
    net.eval()
    n = min(6, len(d["y"]))
    z, cond, wall, anchor, lossm = (d[k][:n].to(dev) for k in ("y", "cond", "wall", "anchor", "lossm"))
    out: dict = {}
    t = torch.tensor([0, 10, 500, 999, 250, 750], device=dev)[:n]
    eps = torch.randn_like(z)
    x = noisy_state(sch, z, eps, t, wall, anchor)
    out["outside_wall_equals_anchor_max_abs"] = float(((1 - wall) * (x - anchor)).abs().max())
    assert out["outside_wall_equals_anchor_max_abs"] == 0.0
    abar = sch.alphas_cumprod.to(dev)[t].view(-1, 1, 1, 1)
    forward_err = float((wall * (x - abar.sqrt() * z - (1 - abar).sqrt() * eps)).abs().max())
    out["inside_forward_formula_max_err"] = forward_err
    assert forward_err < 1e-5
    # sqrt(abar_999) = 0.0064: inside the wall the state at the last step is almost pure noise
    out["t999_inside_signal_fraction"] = float(abar[3].sqrt())
    v = sch.get_velocity(z, eps, t)
    x0 = abar.sqrt() * (abar.sqrt() * z + (1 - abar).sqrt() * eps) - (1 - abar).sqrt() * v
    out["v_to_x0_max_err"] = float((x0 - z).abs().max())
    assert out["v_to_x0_max_err"] < 1e-5

    # loss invariance: changing z / eps outside wall & valid must not change the loss
    loss1, _ = loss_fn(net, sch, z, cond, wall, anchor, lossm, t, eps)
    z2 = torch.where(lossm > 0, z, torch.full_like(z, 0.9))
    eps2 = torch.where(wall > 0, eps, torch.randn_like(eps))
    loss2, _ = loss_fn(net, sch, z2, cond, wall, anchor, lossm, t, eps2)
    out["loss_invariance"] = [loss1.item(), loss2.item()]
    assert abs(loss1.item() - loss2.item()) < 1e-5 * max(1, abs(loss1.item()))

    net.train()
    loss, _ = loss_fn(net, sch, z, cond, wall, anchor, lossm)
    loss.backward()
    grad_sum = sum(float(p.grad.abs().sum()) for p in net.parameters() if p.grad is not None)
    out["grad_sum"] = grad_sum
    assert np.isfinite(grad_sum) and grad_sum > 0
    net.zero_grad()
    net.eval()

    # oracle chain with the masking: the oracle v for the true z must return z inside the wall, the anchor outside
    sch.set_timesteps(N_TIMESTEPS)
    gen = torch.Generator(device=dev).manual_seed(0)
    xs = wall * torch.randn(z.shape, device=dev, generator=gen) + (1 - wall) * anchor
    for step in sch.timesteps:
        a_bar = sch.alphas_cumprod.to(dev)[step]
        e = (xs - a_bar.sqrt() * z) / (1 - a_bar).sqrt()
        v_oracle = a_bar.sqrt() * e - (1 - a_bar).sqrt() * z
        x_prev, _ = sch.step(v_oracle, int(step), xs)
        xs = wall * x_prev + (1 - wall) * anchor
    out["oracle_chain_inside_max_err"] = float((wall * (xs - z.clamp(-1, 1))).abs().max())
    out["oracle_chain_outside_max_err"] = float(((1 - wall) * (xs - anchor)).abs().max())
    assert out["oracle_chain_inside_max_err"] < 2e-3 and out["oracle_chain_outside_max_err"] == 0.0

    # sampling smoke with the untrained net: shapes, finite, range
    s = sample(net, sch, cond[:2].cpu(), wall[:2].cpu(), anchor[:2].cpu(), 2, dev, 0)
    sch.set_timesteps(N_TIMESTEPS)
    out["sample_shape"] = list(s.shape)
    out["sample_finite"] = bool(torch.isfinite(s).all())
    out["sample_range"] = [float(s.min()), float(s.max())]
    assert out["sample_finite"] and s.min() >= -1 and s.max() <= 1
    out["conditioning_channels"] = int(cond.shape[1])
    out["n_params"] = sum(p.numel() for p in net.parameters())
    log(json.dumps(out))
    return out


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--iters", type=int, default=20000)
    ap.add_argument("--samples", type=int, default=16)
    ap.add_argument("--save_every", type=int, default=0, help="also save an EMA checkpoint every N iterations")
    ap.add_argument("--checks", action="store_true", help="run the implementation checks only")
    ap.add_argument("--smoke", action="store_true", help="very short run on a few slices")
    return ap.parse_args()


def main() -> None:
    a = parse_args()
    tag = f"d1_f{a.fold}_s{a.seed}" + ("_smoke" if a.smoke else "")
    run = RD / tag
    run.mkdir(parents=True, exist_ok=True)
    train, val = split(a.fold)
    delta = delta_fold(a.fold)
    if a.smoke:
        a.iters, a.samples = SMOKE_ITERS, SMOKE_SAMPLES
        train, val = train.head(40), val.head(4)
    d_train = load_fold(train, delta)
    with open(run / "checks.json", "w") as f:
        json.dump(checks(d_train, DEVICE, print), f, indent=1)
    if a.checks:
        return
    if (run / "samples.npz").exists() and not a.smoke:
        print("exists", tag)
        return
    d_val = load_fold(val, delta)
    torch.manual_seed(a.seed)
    rs = np.random.RandomState(a.seed)
    net, sch = make(DEVICE)
    ema = copy.deepcopy(net).eval().requires_grad_(False)
    opt = torch.optim.AdamW(net.parameters(), lr=LEARNING_RATE)
    config = dict(
        vars(a),
        n_params=sum(p.numel() for p in net.parameters()),
        train_animals=sorted(set(train.subject)),
        val_animals=sorted(set(val.subject)),
        n_train=len(train),
        n_val=len(val),
        delta=delta,
        scheduler="DDPMScheduler linear_beta 1e-4..0.02, v_prediction, clip +-1",
        conditioning="[X0,X1,anchor,flag,wall]",
    )
    with open(run / "config.json", "w") as f:
        json.dump(config, f)

    log: list[dict] = []
    running: float | None = None
    t0 = time.time()
    keys = ("y", "cond", "wall", "anchor", "lossm")
    for it in range(1, a.iters + 1):
        net.train()
        idx = torch.tensor(rs.randint(0, len(d_train["y"]), BATCH_SIZE))
        flips = (rs.rand() < 0.5, rs.rand() < 0.5)
        z, cond, wall, anchor, lossm = random_flip(flips, *(d_train[k][idx].to(DEVICE) for k in keys))
        loss, _ = loss_fn(net, sch, z, cond, wall, anchor, lossm)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), GRAD_CLIP)
        opt.step()
        assert torch.isfinite(loss)
        ema_update(ema, net)
        if a.save_every and it % a.save_every == 0 and it < a.iters:
            torch.save(dict(ema=ema.state_dict(), args=vars(a), it=it), run / f"ckpt_it{it}.pt")
        running = float(loss) if running is None else 0.99 * running + 0.01 * float(loss)
        if it % LOG_EVERY == 0 or a.smoke:
            log.append(dict(it=it, loss=float(loss.detach()), running=running, sec=time.time() - t0))
    train_sec = time.time() - t0
    pd.DataFrame(log).to_csv(run / "log.csv", index=False)
    torch.save(dict(ema=ema.state_dict(), args=vars(a)), run / "ckpt_final.pt")
    print(f"trained {train_sec:.0f}s running loss {running:.4f}", flush=True)

    t1 = time.time()
    samples = sample(ema, sch, d_val["cond"], d_val["wall"], d_val["anchor"], a.samples, DEVICE, 1000 + a.seed)
    sample_sec = time.time() - t1
    np.savez_compressed(
        run / "samples.npz",
        T_ms=to_ms(crop(samples.numpy())).astype(np.float32),
        case_ids=np.array(d_val["ids"]),
        train_sec=train_sec,
        sample_sec=sample_sec,
        K=a.samples,
        seed=a.seed,
        iters=a.iters,
    )
    print(
        f"sampled {len(d_val['ids'])} slices x {a.samples} samples x {N_TIMESTEPS} steps in {sample_sec:.0f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
