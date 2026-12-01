# Score-based SDE diffusion for financial time series: a Monte Carlo view and an STFT frequency-domain loss

*Génération de séries temporelles financières par modèles de diffusion à base de score (SDE) — lecture Monte Carlo et perte STFT*

Code, results and LaTeX source for a course mini-paper (Méthodes de Monte Carlo). The paper itself is written in French: see [`paper/main.pdf`](paper/main.pdf).

## Overview

The paper is built around two experiments.

**Experiment A: 1D VP-SDE model (`model_1d/`).** A scalar score network is trained on synthetic Student-t(4) daily returns and sampled with an Euler–Maruyama discretisation of the reverse SDE. It is compared with Gaussian Monte Carlo and Student-t Monte Carlo (the "oracle") on distributional fit (W1, KS), VaR/ES, sensitivity to the number of sampling steps K, and the Monte Carlo error of the ES estimate as a function of sample size.

| | W1 | ES 1% |
|---|---|---|
| Diffusion model | 1.1e-4 | 5.11% |
| Gaussian MC | 1.9e-3 | — |
| Theoretical t(4) | — | 5.19% |

Among the conclusions: a scalar model sampled day by day produces no temporal dependence at all, and kurtosis-based early stopping is unreliable because the fourth moment of t(4) is infinite.

**Experiment B: sequence-level diffusion + multi-resolution STFT loss (`experiments/expB.py`).** A convolutional score network is trained on 128-day windows from a GARCH(1,1)-t process, comparing plain DSM with DSM + λ·STFT, where the STFT loss is applied to the Tweedie denoised estimate x̂₀.

| Model | Return std | ACF of \|r\| at lag 1 | 20-day ES 1% |
|---|---|---|---|
| Data (GARCH) | 0.01007 | 0.108 | 0.158 |
| i.i.d. (exact marginal) | 0.01011 | −0.009 | 0.136 |
| DSM (λ=0) | 0.00988 | 0.109 | 0.167 |
| DSM + STFT (λ=0.2) | 0.01217 | 0.098 | 0.206 |
| DSM + STFT (λ=1) | 0.01473 | 0.065 | 0.215 |
| DSM + STFT (λ=1, σ≤0.2 only) | 0.00973 | 0.107 | 0.163 |

Main finding: applying the STFT loss at every noise level inflates the variance of generated series (std +21% / +46%). Since x̂₀ = E[x₀|xₜ] is a conditional expectation, it necessarily has less spectral energy than the data, so forcing the spectrograms to match biases the score. Restricted to low noise levels (σ≤0.2), the loss is roughly neutral. `shrink.py` measures this shrinkage directly.

## Repository layout

```
.
├── model_1d/                  # Experiment A: original 1D VP-SDE model
│   ├── main.py                #   training + early stopping + path generation + comparison dashboard
│   ├── sde.py                 #   VP-SDE (beta_min=0.1, beta_max=20)
│   ├── models.py              #   ScoreNet (MLP + sinusoidal time embedding)
│   ├── samplers.py            #   Euler–Maruyama reverse-SDE samplers
│   ├── utils.py               #   Student-t dataset, DSM loss, EMA
│   └── best_sde_ema_weights.pth  # trained weights used in the paper
├── experiments/               # evaluation and additional experiments from the paper
│   ├── expA.py                #   re-evaluates the Experiment A checkpoint
│   ├── expB.py                #   sequence diffusion training + sampling (optional STFT loss)
│   ├── evalB.py               #   Experiment B evaluation and figures
│   ├── shrink.py              #   measures energy shrinkage of x̂₀ across noise levels
│   └── figshrink.py           #   plots the shrinkage figure
├── results/                   # numerical results cited in the paper (JSON)
├── figures/                   # all figures in the paper
├── paper/                     # LaTeX source and compiled PDF (French)
├── run_all.sh                 # reproduces every result in one go
└── requirements.txt
```

## Installation

Python ≥ 3.9. Everything runs on CPU.

```bash
pip install -r requirements.txt
```

## Usage

Run every script from the repository root; paths are resolved relative to the repository automatically.

### Reproduce everything

```bash
bash run_all.sh                 # default: 6000 iterations, 4 threads
THREADS=8 bash run_all.sh       # change the number of threads
```

A full run takes about 4–5 hours on CPU (each Experiment B configuration takes about 70 minutes).

### Script by script

| Script | Command | Output | Time (CPU) |
|---|---|---|---|
| `model_1d/main.py` | `cd model_1d && python main.py` | retrains and overwrites `best_sde_ema_weights.pth`, shows Figure 1 | a few minutes |
| `experiments/expA.py` | `python experiments/expA.py` | `results/expA.json`, `figures/expA_density.pdf`, `figures/expA_steps.pdf` | ~1 min |
| `experiments/expB.py` | `python experiments/expB.py <lambda> <seed> <iters> <tag> [threads]` | `outputs/ckpt_<tag>.pt`, `outputs/gen_<tag>.npy`, `outputs/log_<tag>.json` | ~70 min per config |
| `experiments/evalB.py` | `python experiments/evalB.py dsm stft02 stft1 stft1low` | `results/evalB.json`, `figures/expB_acf.pdf`, `figures/expB_stft.pdf`, `figures/expB_samples.pdf` | ~1 min |
| `experiments/shrink.py` | `python experiments/shrink.py` | `results/shrink.json` | <1 min |
| `experiments/figshrink.py` | `python experiments/figshrink.py` | `figures/expB_shrink.pdf` | seconds |

The four Experiment B configurations used in the paper:

```bash
python experiments/expB.py 0   0 6000 dsm      4   # DSM only
python experiments/expB.py 0.2 0 6000 stft02   4   # DSM + 0.2·STFT
python experiments/expB.py 1   0 6000 stft1    4   # DSM + 1·STFT
SIGMAX=0.2 python experiments/expB.py 1 0 6000 stft1low 4   # STFT active only when sigma(t) <= 0.2
```

`evalB.py` and `shrink.py` read the files that `expB.py` writes to `outputs/`, so run `expB.py` first.

Optional environment variables for `expB.py`: `SIGMAX` (maximum noise level at which the STFT loss is active; default 2.0, i.e. always), `NGEN` (number of generated windows, default 3000), `KSTEPS` (reverse-SDE steps, default 500). For a quick smoke test: `NGEN=600 KSTEPS=50 python experiments/expB.py 0 0 30 dsm`.

### Figures and the scripts that produce them

| Figure in the paper | File | Script |
|---|---|---|
| Fig. 1: 252-day paths and return distributions for the three methods | `figures/figure1_dashboard.png` | `model_1d/main.py` |
| Densities and tails | `figures/expA_density.pdf` | `experiments/expA.py` |
| Effect of the number of sampling steps K | `figures/expA_steps.pdf` | `experiments/expA.py` |
| ACF of returns and absolute returns | `figures/expB_acf.pdf` | `experiments/evalB.py` |
| Mean STFT spectrum and frame-energy dispersion | `figures/expB_stft.pdf` | `experiments/evalB.py` |
| Energy shrinkage of x̂₀ | `figures/expB_shrink.pdf` | `experiments/figshrink.py` |
| Sample windows | `figures/expB_samples.pdf` | `experiments/evalB.py` |

Figure labels are in French to match the paper.

## Method in brief

- **Forward process**: VP-SDE, dx = −½β(t)x dt + √β(t) dw, with β(t) increasing linearly from 0.1 to 20.
- **Training objective**: denoising score matching (DSM); the network predicts the noise z and the score is −ẑ/σ(t).
- **STFT loss**: computed on the Tweedie estimate x̂₀ = (xₜ − σ(t)ẑ)/α(t) at three resolutions (window 16/32/64, hop 4/8/16), spectral convergence + log-magnitude terms, weighted by α(t)².
- **Sampling**: Euler–Maruyama discretisation of the reverse SDE.
- **Common random numbers**: the four Experiment B configurations share the same seed, so the same mini-batches, times t and noises z; only the loss differs.

## Limitations

The data are synthetic (Student-t and GARCH), and each Experiment B configuration was trained only once (single seed, 6000 iterations, CPU). See Section 7 (Discussion) of the paper.

## References

- Y. Song et al. *Score-Based Generative Modeling through Stochastic Differential Equations.* ICLR 2021.
- J. Ho, A. Jain, P. Abbeel. *Denoising Diffusion Probabilistic Models.* NeurIPS 2020.
- R. Yamamoto, E. Song, J.-M. Kim. *Parallel WaveGAN* (multi-resolution STFT loss). ICASSP 2020.
- P. Vincent. *A connection between score matching and denoising autoencoders.* Neural Computation, 2011.

## License

[MIT](LICENSE)
