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
| `figures/` | Result figures (PDF) |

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
