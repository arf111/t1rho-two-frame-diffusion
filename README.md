# T1ρ maps from two spin-lock weighted images: U-Net vs. conditional diffusion

Exploratory code for estimating a cardiac T1ρ map (ms) inside the left-ventricular wall from two spin-lock weighted
images (0 ms and 30 ms, or 0 ms and 60 ms). It compares:

- the conventional two-point log-linear fit, and a fit with a 30 ms signal calibration (a constant offset in log signal,
  estimated on training animals only);
- a deterministic U-Net and a heteroscedastic (Laplace) U-Net;
- a wall-restricted conditional diffusion model (MONAI `DiffusionModelUNet` + `DDPMScheduler`, v-prediction).

The target is the scanner's own T1ρ map, which is computed from the same acquisition as the inputs, so agreement
with it is not independent accuracy. The wall mask is a manual annotation and is supplied to the models
(a "supplied-mask" setting). Cross-validation is grouped by animal (5 folds); every fold was inspected during
development, so the numbers are internal and exploratory, not a held-out test.

## Status of results (5 held-out animals, 0/30 ms, MAE inside the wall, ms)

| Method | MAE |
|---|---|
| Two-point fit (clipped) | 13.91 |
| Constant | 10.62 |
| Voxel-wise MLP | 10.12 |
| U-Net (5 channels, deterministic) | 7.98 |
| U-Net (5 channels, heteroscedastic) | 7.61 |
| Conditional diffusion | 8.02 |

With five animals these differences are small and uncertain. Extra samples, training seeds, checkpoint length and
sampler variance did not improve diffusion accuracy.

## Layout

```
scripts/
  t1p_diff/
    t1p_common.py             paths, data loading, padding, unit scaling
    pairs_lib.py              input pairs, two-point fit, normalisation, U-Net factory
    nets.py                   U-Net builder, random flips, EMA update
    calib_baseline.py         per-voxel 30 ms log-signal offset (delta)
    cv_baselines.py           fit / calibrated / smoothed / ROI fit / constant baselines, per-fold delta
    cv_lib.py, cv_common.py   fold splitting, batching, per-slice metrics, animal bootstrap
    train_cv.py               direct and fit-correction U-Nets
    train_mlp_cv.py           voxel-wise MLP control
    train_d1_unet.py          deterministic and heteroscedastic (Laplace) U-Nets with the 5 conditioning channels
    train_diff_map.py         wall-restricted conditional diffusion (MONAI) + implementation checks
    d1_lib.py                 conditioning channels (anchor, invalid flag, wall)
    d1_eval.py                tables, uncertainty analysis and figures
    dd_modules/               third-party U-Net blocks (see NOTICE.md)
```

Style: type hints, docstrings, `black` and `ruff` (configured in `pyproject.toml`).

## Data

**The data are not included and cannot be shared.** The scripts expect preprocessed per-slice arrays under
`outputs/t1p_diffusion/`:

- `cases.csv` with columns `case_id`, `subject`, `visit`, `fold`, `durations` (`0;30;60` or `0;30;60;60`)
- `data/<case_id>.npz` with `f0`, `f60`, `ref`, `wall`, `valid`, `roi` (192x126 arrays)
- `aux/<case_id>.npz` with `f30`
- `cv/calib_by_fold.json` (written by `cv_baselines.py`)

The data-preparation step (DICOM/NRRD linking) is lab-specific and is not part of this repository.

## Run order

```bash
pip install -r requirements.txt
python scripts/t1p_diff/cv_baselines.py                    # baselines + per-fold calibration
for f in 4 0; do for s in 0 1; do
  python scripts/t1p_diff/train_cv.py --pair 0_30 --arm direct  --fold $f --seed $s
  python scripts/t1p_diff/train_cv.py --pair 0_30 --arm fitcorr --fold $f --seed $s
  python scripts/t1p_diff/train_mlp_cv.py --pair 0_30 --fold $f --seed $s
  python scripts/t1p_diff/train_d1_unet.py --arm det --fold $f --seed $s
  python scripts/t1p_diff/train_d1_unet.py --arm het --fold $f --seed $s
done; python scripts/t1p_diff/train_diff_map.py --fold $f --seed 0 --iters 20000 --samples 16; done
python scripts/t1p_diff/d1_eval.py                         # tables and figures under outputs/t1p_diffusion/evaluation
```

All training scripts need a CUDA GPU. Each also accepts `--smoke` for a very short run. See the docstring at the top of each script for inputs, outputs and options.

## Third-party code

See `NOTICE.md`.
