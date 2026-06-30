# Bayesian Skill Estimation for Professional StarCraft Matches

A CS 179 (Probabilistic Graphical Models) project by Dustin Pham and Eric Cao.

We fit a Bradley-Terry latent skill model to historical professional StarCraft 1v1 match results and compare two inference methods — Stochastic Variational Inference (SVI) and Markov Chain Monte Carlo via the No U-Turn Sampler (NUTS) — on predictive accuracy, posterior uncertainty, and runtime.

## Model

Each player $i$ has a latent skill $s_i \sim \mathcal{N}(0, 1)$. The probability that player $a$ beats player $b$ is $\sigma(s_a - s_b)$, giving:

$$w_{ab} \sim \text{Binomial}(n_{ab},\ \sigma(s_a - s_b))$$

**SVI** (Pyro) approximates the posterior with a mean-field Gaussian $q(s_i) = \mathcal{N}(\bar{s}_i, \sigma_i^2)$ and optimizes the ELBO with Adam.

**MCMC** (NumPyro) runs NUTS with 1, 2, and 4 parallel chains, using R-hat and ESS to assess convergence.

## Results

| Method | Validation Accuracy | Runtime |
|---|---|---|
| SVI | 61.0% | 21.2s |
| MCMC (NUTS, 4 chains) | 61.3% | 21.1s |

Both methods converge to nearly identical posterior skill estimates and player rankings. The key finding from our ablations is that **match graph connectivity matters more than inference method**: accuracy rises from 56% to 65% as the maximum opponents per player (nEdge) increases from 1 to 8, while varying the training data fraction has little effect.

For MCMC, running 4 parallel chains is preferable to fewer — it improves ESS and convergence diagnostics at no additional runtime cost due to NumPyro's parallelization.

See [`report.pdf`](report.pdf) for full results and figures.

## Setup

```bash
pip install torch pyro-ppl numpyro jax
```

Place `train.csv` and `valid.csv` in a `data/` directory, then open `main.ipynb`.

## Repository Structure

```
├── main.ipynb      # Model implementation and all experiments
├── report.pdf      # Full writeup with figures
└── data/
    ├── train.csv
    └── valid.csv
```
