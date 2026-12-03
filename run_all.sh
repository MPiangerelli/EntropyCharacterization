#!/bin/sh
# Full pipeline. Expects the raw data in data/ and no existing results/ folder.
set -e
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python3 compute_features.py --data-root data --output results
mkdir -p results/csv results/figures
python3 validation_protocol.py --jobs 6
python3 summarise_validation.py
python3 param_sensitivity.py --jobs 6
python3 tau_experiment.py
python3 extra_checks.py
python3 family_subsets.py
python3 explainability.py
python3 subclusters.py
python3 noise_robustness_signal.py
python3 cecp_planes.py
python3 timing.py
python3 manuscript_stats.py
python3 make_figures.py
