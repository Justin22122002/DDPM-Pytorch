# DDPM-Pytorch

Denoising Diffusion Probabilistic Models from scratch in PyTorch — U-Net backbone,
linear noise schedule. Trained on MNIST, with both DDPM and DDIM
samplers.

## DDPM vs. DDIM

Both GIFs show the reverse process of the **same trained model** — only the sampler
differs. Frames are the predicted `x0` at each step, newest noise first.

<table>
  <tr>
    <th width="50%">DDPM — 1000 steps, stochastic</th>
    <th width="50%">DDIM — 50 steps, deterministic</th>
  </tr>
  <tr>
    <td><img src="diffusionddpm.gif" width="100%" alt="DDPM reverse process"></td>
    <td><img src="diffusionddim.gif" width="100%" alt="DDIM reverse process"></td>
  </tr>
</table>

| | DDPM | DDIM |
|---|---|---|
| Steps | 1000 (one per training timestep) | 50 (strided subsequence) |
| Update | Stochastic — noise added each step | Deterministic — `eta = 0` |
| Sampling time | ~20x slower | ~20x faster |
| Trajectory | Noisy, digit identity settles late | Smooth, coarse shape appears early |
| Reproducible | Only with fixed seed | Yes — same latent gives same image |

The visual difference is in *how* the digit forms: DDPM keeps injecting noise, so early
frames flicker between candidate digits and the shape locks in only in the last ~20% of
the trajectory. DDIM walks the same probability flow without added noise, so the stroke
structure is recognisable within a handful of steps and the rest is refinement.

## Setup

```bash
uv sync
uv run python tools/prepare_mnist.py
```

## Training

```bash
uv run python -m tools.train_ddpm --config config/default.yaml
```

Checkpoints and samples land under `default/` (named after the config).

## Sampling

```bash
uv run python -m tools.sample_ddpm --config config/default.yaml
uv run python -m tools.sample_ddim --config config/default.yaml
```

Each writes `x0_*.png` per step to `default/samples_<algorithm>/`.

## Layout

```
config/            YAML configs
tools/             prepare_mnist, train_ddpm, sample_ddpm, sample_ddim, generate_video
models/            U-Net
scheduler/         LinearNoiseScheduler
default/           checkpoints + per-step samples
```

## Requirements

Python >= 3.14, PyTorch, OpenCV, Pillow, tqdm.