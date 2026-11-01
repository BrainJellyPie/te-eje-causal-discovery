# TE-EJE: target-embedded estimator of Jacobian energy

Code for the numerical experiments of the manuscript *Causal discovery in partially observed chaotic systems with a target-embedded estimator of Jacobian energy*.
The repository contains the estimator, the twelve comparison methods with continuous scores, and the scripts that compute every reported metric. It contains no data and no results.

## Requirements

Python 3.10 or later on CPU.

```bash
pip install -r requirements.txt
```

## Data

The experiments use the public CausalDynamics benchmark. The script below downloads the Simple and Climate tiers, the official outputs of the benchmark methods, and the Coupled-tier configurations used in the paper into `./data`.

```bash
bash download_data.sh
```

A different data location can be set with `CD_DATA=/path/to/data`.

## Reproducing the experiments

All outputs are written to `./results` (or to `RESULTS_DIR`). `NP` sets the number of worker processes (default 2).

```bash
python make_corrected_labels.py          # corrected Simple-tier labels from the true vector fields
python cancellation.py                   # cancellation index of every Jacobian entry
python run_experiments.py test 2         # edge scores of TE-EJE, its variants and all methods (resumable)
python aggregate.py                      # joint AUROC, secondary metrics, ranks and paired tests
python analysis.py                       # sign-cancellation analysis
python direction_test.py                 # direction test with bootstrap intervals
python regret_summary.py                 # regret and lowest-tier scores
python run_sensitivity.py sens           # delays, number of delays and random features (validation split)
python run_sensitivity.py length         # record length
python runtime.py                        # computation time per trajectory
```

The second argument of `run_experiments.py` keeps every second dataset of the Coupled-tier design factors.
The validation split is processed in a separate output directory, and `aggregate.py` then reports the fusion weights `w=0.5, ..., 6`:

```bash
RESULTS_DIR=results_val python run_experiments.py val 2
RESULTS_DIR=results_val python aggregate.py
```

## Files

| File | Content |
|---|---|
| `lib.py` | delay designs, random-feature ridge regression with blocked cross-validation, Jacobian energy, Granger F statistic, S-map |
| `method.py` | TE-EJE: nonlinear and linear components, per-target shares and rank fusion |
| `baselines.py` | comparison methods with continuous scores |
| `data.py` | data loading, conditions and splits |
| `run_experiments.py` | edge scores for every dataset |
| `aggregate.py`, `analysis.py`, `direction_test.py`, `regret_summary.py` | metrics and analyses |
| `run_sensitivity.py`, `runtime.py` | sensitivity, record length and computation time |
| `make_corrected_labels.py`, `cancellation.py` | corrected labels and cancellation index from the true vector fields |
