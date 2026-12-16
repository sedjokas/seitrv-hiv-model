# SEITRV model of HIV/AIDS with viral-load-driven incidence and treatment

Code and result figures for the paper:

> **A viral-load-driven HIV/AIDS model with treatment: threshold dynamics and
> AI-assisted parameter estimation.**
> Submitted to the International Workshop on Applied AI & Mathematical Methods for
> Real-world Applications (A2MRA 2027), April 13-15, 2027, Delft, The Netherlands
> (Procedia Computer Science).

Python code and result figures for a six-compartment HIV/AIDS model
(S, E, I, T, R and an aggregate viral load V) with saturated incidence
f(V) = βV / (1 + kV) and antiretroviral treatment (initiation, suppression,
failure and treatment-induced viral clearance).

The code computes the basic reproduction number and the endemic equilibrium in
closed form, runs the numerical simulations and sensitivity analyses, compares an
illustrative and a literature-based parameter set, and benchmarks four
parameter-estimation methods on synthetic data: nonlinear least squares,
differential evolution, Bayesian MCMC (adaptive Metropolis) and a neural amortized
estimator with conformal intervals.

## Files

| File | Content |
|---|---|
| `core.py` | Model equations, baseline parameters, R0, endemic equilibrium, Jacobian, ODE solver (LSODA) |
| `run_all.py` | Simulations, bifurcation, effect of k and τ, sensitivity indices and PRCC; writes `results.json` and figures |
| `estimation_benchmark.py` | Benchmark of the four estimators on synthetic datasets; writes `estimation_results.json` |
| `make_estimation_figures.py` | Figures and summary of the benchmark (reads `estimation_results.json`) |
| `literature_comparison.py` | Literature-based parameter set with treatment attrition versus the baseline; writes `literature_results.json` |
| `make_paper_figures.py` | Compact 2×2 simulation figure and 3-panel estimation figure |
| `make_fig_sim_row.py` | One-row (1×4) version of the simulation figure |
| `literature_results.json` | Output of `literature_comparison.py` |
| `figures/` | Result figures (PDF, with PNG copies shown below) |

## Requirements

Python 3 with NumPy, SciPy, Matplotlib and scikit-learn. The figures in this
repository were produced with NumPy 2.3, SciPy 1.16, Matplotlib 3.10 and
scikit-learn 1.7.

## Usage

Run the scripts from this folder:

```bash
python run_all.py                    # simulations and sensitivity (add "fr" for French labels)
python estimation_benchmark.py 20    # benchmark on 20 synthetic datasets
python make_estimation_figures.py    # benchmark figures (needs estimation_results.json)
python literature_comparison.py      # literature-based parameter set
python make_paper_figures.py         # needs estimation_results.json for the estimation figure
python make_fig_sim_row.py . figures/fig_sim_row.pdf
```

`estimation_results.json` is not included in the repository. Run
`estimation_benchmark.py` to generate it before the scripts that read it.

## Results

Some figures carry French axis labels: they were produced with `python run_all.py fr`
and `python make_estimation_figures.py fr`. Each figure is also available as a PDF in
`figures/`.

### Threshold dynamics and treatment

**Forward bifurcation, effect of behavior and of treatment** (`make_fig_sim_row.py`).
(a) Endemic viral load given by the closed-form formula and by long simulations as
R0 varies. (b) Endemic viral load versus the saturation constant k at R0 = 1.5.
(c) R0 versus the ART initiation rate τ for several values of p_T/p.
(d) Endemic viral load and prevalence versus τ.

![Simulation results](figures/fig_sim_row.png)

**Time series** (`run_all.py`). Infected classes for R0 = 0.80 and R0 = 1.50, and the
susceptible and suppressed classes for R0 = 1.50.

![Time series](figures/fig_timeseries.png)

**Convergence to the endemic equilibrium** (`run_all.py`). Trajectories in the (I, V)
plane from different initial states, R0 = 1.50.

![Phase portrait](figures/fig_phase.png)

**Forward bifurcation at R0 = 1** (`run_all.py`).

![Bifurcation](figures/fig_bifurcation.png)

**Effect of the behavioral saturation k** (`run_all.py`). (a) Infectious individuals over
time for several k at R0 = 1.50. (b) Endemic viral load versus k.

![Effect of k](figures/fig_k_effect.png)

**Effect of treatment** (`run_all.py`). (a) R0 versus τ for several p_T/p.
(b) Endemic viral load and prevalence versus τ, up to the elimination threshold τ_c.

![Effect of treatment](figures/fig_treatment.png)

**Sensitivity analysis** (`run_all.py`). (a) Normalized sensitivity indices of R0.
(b) Partial rank correlation coefficients (PRCC) with the endemic viral load.

![Sensitivity](figures/fig_sensitivity.png)

**Bifurcation and treatment (two-panel version).** No script in this repository
generates this figure.

![Bifurcation and treatment](figures/fig_sim_two.png)

### Parameter estimation

**Benchmark summary** (`make_paper_figures.py`). (a) Relative errors of the four
estimators on 20 synthetic datasets. (b) Fits and forecast for one dataset.
(c) MCMC posterior sample of (τ, α).

![Estimation results](figures/fig_est_main.png)

**Relative errors of the estimates** (`make_estimation_figures.py`).

![Estimation errors](figures/fig_est_errors.png)

**Example fit and MCMC posterior** (`make_estimation_figures.py`).

![Example fit](figures/fig_est_example.png)

**Estimated versus true R0** (`make_estimation_figures.py`).

![R0 estimates](figures/fig_est_R0.png)

**Profile likelihood of the suppression rate α**, with the 95% χ²₁ threshold. No
script in this repository generates this figure.

![Profile likelihood of alpha](figures/fig_profile_alpha.png)

### Literature-based parameter set

**Baseline versus literature-based parameters** (`literature_comparison.py`).
(a) Prevalence and (b) incidence, with the CODPHIA 2024 values. (c), (d) Annual flows
for the two parameter sets.

![Literature comparison](figures/fig_lit_compare.png)

## License

This code is released under the MIT License (see `LICENSE`).
