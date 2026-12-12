# TE-EJE: target-embedded estimator of Jacobian energy

Code for the numerical experiments of the article *Causal discovery in partially observed chaotic systems with a target-embedded estimator of Jacobian energy* (Chaos: An Interdisciplinary Journal of Nonlinear Science).

TE-EJE scores a candidate coupling $j \to i$ by the root-mean-square sensitivity (Jacobian energy) of a random-feature ridge regression that predicts the increment of $x_i$ from the present values of all measured variables and two delayed values of $x_i$, and combines this nonlinear score by rank with a linear Granger statistic. The repository contains the estimator, the twelve comparison methods with continuous scores, and the scripts that compute every metric, table entry and figure value of the article and its Supplementary Material. It contains no data and no results.

## Requirements

Python 3.10 or later.

```bash
pip install -r requirements.txt
```

## Data

The experiments use the public CausalDynamics benchmark. The script below downloads the Simple and Climate tiers, the binary outputs of the benchmark methods, and the Coupled-tier configurations used in the article into `./data`.

```bash
bash download_data.sh
```

A different data location can be set with `CD_DATA=/path/to/data`.

## Main results

All outputs are written to `./results` (or to `RESULTS_DIR`). `NP` sets the number of worker processes (default: all available cores).

```bash
python make_corrected_labels.py      # corrected Simple-tier labels from the true vector fields (Table S19)
python cancellation.py               # cancellation index of every Jacobian entry
python run_experiments.py test       # edge scores of TE-EJE, its modified versions and all methods (resumable)
python aggregate.py                  # joint AUROC, secondary metrics, ranks and paired tests
python analysis.py                   # sign cancellation by cancellation index
python direction_test.py             # direction test with bootstrap intervals
python regret_summary.py             # regret and lowest tier score
python run_sensitivity.py sens       # delays, number of delays and random features on the validation split
python run_sensitivity.py length     # record length
python runtime.py                    # computation time per trajectory
```

`run_experiments.py` keeps every fourth dataset of the Coupled-tier design factors, as in the article.
The validation split is processed in a separate output directory, and `aggregate.py` then reports the fusion weights `w = 0.5, ..., 6`:

```bash
RESULTS_DIR=results_val python run_experiments.py val
RESULTS_DIR=results_val python aggregate.py
```

## Supplementary analyses

These scripts read the edge scores of `run_experiments.py` and write to the same results directory.

```bash
python supplementary/comparisons.py              # Tables III, IV, S11 and S14: ranks, regret, fusion with other nonlinear scores
python supplementary/hierarchical_bootstrap.py   # Table S12: resampling of whole systems (after comparisons.py)
python supplementary/label_comparison.py         # Sec. S6: official and corrected labels on the same datasets
python supplementary/direction_linear.py         # Table S16: linear regressions in the direction test
python supplementary/te_settings.py Coupled tau8_m1_s0,tau8_m3_s0,tau8_m4_s0,tau8_m6_s0,tau1_m2_s0,tau2_m2_s0,tau4_m2_s0,tau16_m2_s0
python supplementary/te_settings.py Climate tau8_m1_s0,tau8_m3_s0,tau2_m2_s0,tau4_m2_s0,tau16_m2_s0
python supplementary/te_settings.py all tau8_m2_s1,tau8_m2_s2
python supplementary/mechanisms_extended.py      # Tables S7, S15, S17 and S18
python supplementary/lemma1_attractors.py        # Lemma 1 on the attractors of the noise-free flows (Sec. III B)
python supplementary/label_summaries.py          # corrected labels from three summaries of the Jacobian (Sec. S6)
```

A setting of `te_settings.py` is written `tau<spacing>_m<number of delays>_s<random-feature seed>`; `tau8_m2_s0` is the setting of TE-EJE.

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
| `supplementary/` | analyses of the Supplementary Material |
