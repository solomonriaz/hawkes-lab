# hawkes-lab

**Models events that trigger more events, like trades or aftershocks, and shows when those models mislead.**

A Hawkes process estimates how much each event raises the chance of the next one. This project builds several versions from scratch and tests them on four kinds of simulated data. The main warning is about daily rhythms. If events cluster in the daytime, the model can report links that don't exist and still pass the usual goodness-of-fit test.

![Branching recovery vs seasonal confounding trap](assets/intensity_and_graph.png)

## Why This Exists

Fitting a self-exciting Hawkes process is easy to get subtly wrong in quantitative finance, incident response, seismology, and neuroscience:

1. **Unmodeled seasonality creates fake Granger causality.** Clustered daytime arrivals mimic cascades; a stationary Hawkes MLE hallucinates dense excitation matrices even while **passing** the time-rescaling KS test.
2. **Single-exponential kernels underestimate heavy-tailed bursts.** Power-law (Omori/ETAS) aftershocks decay too slowly for one timescale.
3. **Linear excitatory Hawkes cannot represent inhibition.** Because $\alpha_{ij} \ge 0$, refractory or mutually suppressing processes collapse to homogeneous Poisson.

`hawkes-lab` verifies every estimator and simulator mathematically, then runs all five models head-to-head on held-out temporal windows (first 70% train, final 30% test).

![Held-out NLL and time-rescaling QQ plots across 4 regimes](assets/qq_and_regimes.png)

## Mathematical Verification

Before benchmarking, `hawkes-lab` checks its recursive $O(N M^2)$ exponential Hawkes likelihood, analytical gradient (including $\partial R_{ij}/\partial \beta_{ij}$ recursion and exact compensator derivatives), and Ogata thinning simulator:

| Check | Measured Error |
| :--- | :---: |
| $\| \ell_{\text{recursive}} - \ell_{\text{naive } O(N^2)} \|$ | `2.84e-14` |
| Relative gradient error vs. finite differences ($\mu, \alpha, \log \beta_{\text{src}}$) | `3.94e-07` |
| Max relative error of Ogata empirical rates vs. $(I - G)^{-1}\mu$ ($T=2500$) | `5.68%` |
| Exact exponential Hawkes time-rescaling KS (`tests/test_hawkes.py`) | `p > 0.05`, `D < 0.04` |

Under box constraints $\alpha_{ij} \ge 0$, the branching-ratio $\ell_1$ penalty $-\lambda_1 \sum_{i,j} (\alpha_{ij}/\beta_{ij})$ is exact and smooth, allowing direct `L-BFGS-B` optimization. The multi-scale model fixes log-spaced decays $\beta \in \{0.12, 0.5, 2.0, 8.0\}$, making the entire objective convex.

## Benchmark Results (Held-Out Final 30%)

All numbers come directly from [results/benchmark.json](results/benchmark.json) (seed `42`). Lower NLL/event and lower KS statistic are better.

### 1. `cascade_4d` — Sparse 4-Node Asymmetric Cascade (`train=1763`, `test=674`, IEI CV=`1.286`, true `ρ=0.575`)

| Model | Test NLL/evt | KS Stat | KS p-value | Branching MAE | Edge F1 (`≥0.08`) | FP | $\hat{\rho}(G)$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Homogeneous Poisson | `1.4751` | `0.065` | `6.34e-03` | — | — | — | — |
| Diurnal Poisson (FFT) | `1.5082` | `0.075` | `1.04e-03` | — | — | — | — |
| **Exp Hawkes (MLE + L1)** | **`1.3018`** | **`0.028`** | **`6.69e-01`** | **`0.016`** | **`1.000`** | **`0`** | **`0.601`** |
| Multi-Scale Hawkes | `1.3064` | `0.032` | `4.88e-01` | `0.029` | `0.941` | `1` | `0.655` |
| Neural Hawkes | `1.3316` | `0.029` | `6.24e-01` | — | — | — | — |

### 2. `power_law` — 1D Omori Heavy-Tailed Kernel (`train=846`, `test=455`, IEI CV=`1.885`, true `n=0.72`)

| Model | Test NLL/evt | KS Stat | KS p-value | $\hat{\rho}(G)$ |
| :--- | :---: | :---: | :---: | :---: |
| Homogeneous Poisson | `0.7897` | `0.319` | `1.46e-41` | — |
| Diurnal Poisson (FFT) | `0.8970` | `0.355` | `1.14e-51` | — |
| Exp Hawkes (single scale) | `0.3900` | `0.063` | `5.33e-02` | `0.580` |
| **Multi-Scale Hawkes (4-exp bank)** | **`0.3697`** | **`0.045`** | **`3.08e-01`** | **`0.746`** |
| Neural Hawkes | `0.3839` | `0.096` | `4.16e-04` | — |

### 3. `inhibitory_2d` — Mutually Inhibitory Signed Process (`train=812`, `test=361`, IEI CV=`0.761 < 1`)

| Model | Test NLL/evt | KS Stat | KS p-value | $\hat{\rho}(G)$ |
| :--- | :---: | :---: | :---: | :---: |
| Homogeneous Poisson | `0.9969` | `0.167` | `3.16e-09` | — |
| Diurnal Poisson (FFT) | `1.0010` | `0.167` | `2.62e-09` | — |
| Exp Hawkes | `0.9969` | `0.167` | `3.16e-09` | `0.000` |
| Multi-Scale Hawkes | `0.9969` | `0.167` | `3.16e-09` | `0.000` |
| **Neural Hawkes (signed softplus)** | **`0.7344`** | **`0.085`** | **`9.90e-03`** | — |

### 4. `diurnal_poisson` — Seasonal Confounding Trap (`train=636`, `test=278`, IEI CV=`1.389`, true `ρ=0.000`, FFT $\hat{P}=20.00$)

| Model | Test NLL/evt | KS Stat | KS p-value | Branching MAE | Edge F1 | FP | $\hat{\rho}(G)$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Homogeneous Poisson | `1.2533` | `0.113` | `1.42e-03` | — | — | — | — |
| **Diurnal Poisson (FFT)** | **`1.0283`** | **`0.056`** | **`3.45e-01`** | — | — | — | — |
| Exp Hawkes | `1.1598` | `0.068` | `1.45e-01` | `0.312` | `0.000` | `4/4` | **`0.595`** |
| Multi-Scale Hawkes | `1.1617` | `0.077` | `7.30e-02` | `0.317` | `0.000` | `4/4` | **`0.575`** |
| Neural Hawkes | `1.1494` | `0.102` | `5.75e-03` | — | — | — | — |

## Honest Findings & Limitations

- **Goodness-of-fit ≠ causal validity:** On `diurnal_poisson`, `exp_hawkes` clears the time-rescaling KS test (`p=0.145`) while inventing all 4 possible directed edges (`ρ̂=0.595`, true `0.000`). Always test against a non-homogeneous seasonal baseline before interpreting Hawkes matrices causally.
- **Neural Hawkes calibration lag:** Although `NeuralHawkes` slashes NLL by `0.2625` nats/event on `inhibitory_2d` where linear Hawkes collapses to Poisson, its held-out KS p-values remain rejected on both `power_law` (`p=4.16e-4`) and `inhibitory_2d` (`p=9.90e-3`)—compact window-chunked training (`H=32`, 90 epochs, 8-point midpoint quadrature) trades exact tail calibration for speed.
- **Single-seed synthetic benchmark:** Results report one controlled seed (`42`) across four clean synthetic mechanisms rather than multi-seed real order-book or seismic feeds; adding a joint seasonal + Hawkes model and multi-seed confidence intervals is natural next work.
- **FFT overfitting on non-periodic data:** Without a spectral SNR gate, `diurnal_poisson` detects a spurious low-frequency period (`90.0` on `cascade_4d`, `140.0` on `power_law`), slightly hurting NLL relative to homogeneous Poisson.

## Live Ogata Thinning Cascade

![Ogata thinning live 4-node Hawkes cascade](assets/hawkes_demo.gif)

## Quickstart

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[dev]"

.venv/bin/ruff check src tests
.venv/bin/pytest -v
.venv/bin/hawkes-lab benchmark --out-json results/benchmark.json
.venv/bin/hawkes-lab plot --report-json results/benchmark.json --assets-dir assets
```

## References

- Hawkes, A. G. (1971). *Spectra of some self-exciting and mutually exciting point processes.* Biometrika.
- Ogata, Y. (1981). *On Lewis' simulation method for point processes.* IEEE Trans. Info. Theory.
- Brown, E. N., Barbieri, R., Ventura, V., Kass, R. E., & Frank, L. M. (2002). *The time-rescaling theorem and its application to neural spike train data analysis.* Neural Computation.
- Mei, H., & Eisner, J. M. (2017). *The Neural Hawkes Process: A Neurally Self-Modulating Multivariate Point Process.* NeurIPS.

## License

[MIT](LICENSE)
