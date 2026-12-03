# EntropyCharacterization

Code and result tables of the paper

> M. Piangerelli, *Beyond Single Measures: A Comparative, Model-Agnostic
> Evaluation of 23 Entropy and Complexity Descriptors*.

The pipeline computes 23 entropy and complexity descriptors on two synthetic
benchmarks and three physiological datasets, and evaluates them with mutual
information, Kruskal-Wallis effect sizes, redundancy measures, low-dimensional
projections and a hierarchy of validation protocols.

## Contents

| Path | Content |
|---|---|
| `entropy_metrics.py` | the 23 descriptors |
| `generate_dataset.py` | synthetic series (easy and hard benchmark) |
| `raw_data.py`, `eeg_analysis.py`, `hrv_analysis.py`, `gait_analysis.py` | readers of the datasets |
| `compute_features.py` | descriptors of every series, written to `results/features` |
| `validation_protocol.py`, `validation_helpers.py`, `summarise_validation.py` | classification under the validation hierarchy |
| `param_sensitivity.py`, `tau_experiment.py` | sensitivity to the parameters and to the embedding delay |
| `cecp_planes.py` | entropy-complexity plane against all pairs of descriptors |
| `extra_checks.py`, `family_subsets.py` | subsets of descriptors, subject-level tests, redundancy, rankings |
| `explainability.py` | permutation importance on held-out data |
| `subclusters.py`, `noise_robustness_signal.py`, `timing.py` | sub-clusters, noise test, computation time |
| `manuscript_stats.py`, `make_figures.py` | statistics and figures of the paper |
| `configuration.json` | parameters of the descriptors |
| `data/` | synthetic series |
| `results/features` | descriptors of every series of the five datasets |
| `results/csv`, `results/tau` | result tables, including the prediction for every subject |

## Installation

Python 3.9.

```
pip install -r requirements.txt
```

## Data

The synthetic series are in `data/`. They are reproduced by

```
python3 generate_dataset.py
python3 -c "import generate_dataset as g; g.generate_all_hard()"
```

(two separate processes, because the generators share one random stream).

The physiological datasets are public and are not redistributed here.

| Dataset | Source | Expected location |
|---|---|---|
| Bonn EEG | University of Bonn, Department of Epileptology (Andrzejak et al., 2001) | `data/eeg_bonn/{Z,O,N,F,S}/` |
| MIT-BIH Normal Sinus Rhythm, BIDMC Congestive Heart Failure | PhysioNet (`nsrdb`, `chfdb`) | `data/hrv/` |
| Gait in Neurodegenerative Disease | PhysioNet (`gaitndd`) | `data/gait/` |

## Usage

The tables in `results/` are those of the paper. `manuscript_stats.py`,
`extra_checks.py`, `family_subsets.py` and `explainability.py` run from them
without the raw data.

To recompute everything from the raw data, move the `results/` folder away
and run

```
sh run_all.sh
```

The random seeds are fixed in the code (42 plus the index of the repetition). `compute_features.py`, `param_sensitivity.py` and
`cecp_planes.py` have a `--smoke` option for a quick check.

## License

MIT, see `LICENSE`.
