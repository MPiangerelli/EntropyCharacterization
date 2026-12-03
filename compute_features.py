"""Computes the 23 descriptors on every dataset; never overwrites an existing output.
"""
import argparse
import importlib.metadata
import json
import platform
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

import entropy_metrics as em
import raw_data

CONFIG = {
    name: {'mse_scales': 4 if name == 'gait' else 10,
           'ordinal_order': 3 if name == 'gait' else 5,
           'dispersion_order': 2 if name == 'gait' else 3,
           'wavelet_level': 4 if name == 'gait' else 6,
           'wavelet_mode': 'symmetric'}
    for name in raw_data.DATASETS
}


def compute_dataset(name, signals, metadata):
    """Descriptors of every series, with the MSE scales that are defined."""
    if len(signals) != len(metadata):
        raise ValueError('Signals and metadata must have identical row counts')
    rows, details = [], []
    configuration = CONFIG[name]
    for index, (signal, (_, origin)) in enumerate(zip(signals, metadata.iterrows())):
        with warnings.catch_warnings(record=True) as captured:
            warnings.simplefilter('always')
            features = em.compute_all_features(signal, **configuration)
        row = dict(features)
        row['label' if name in ('easy', 'hard') else 'cls'] = origin.label_value
        if name in ('hrv', 'gait'):
            row['subject'] = origin.subject
        rows.append(row)
        tolerance = 0.15 * np.std(signal)
        scales = []
        for scale in range(1, configuration['mse_scales'] + 1):
            coarse = em._coarse_grain(signal, scale)
            denominator, numerator = em.sample_entropy_counts(coarse, r=tolerance) if len(coarse) >= 30 else (None, None)
            state = ('unsupported' if denominator is None else 'B_zero' if denominator == 0
                     else 'A_zero' if numerator == 0 else 'finite')
            scales.append({'scale': scale, 'B': denominator, 'A': numerator, 'state': state})
        fast = signal if len(signal) <= 300 else signal[::max(1, len(signal) // 300)][:300]
        denominator, numerator = em.sample_entropy_counts(fast)
        details.append({**origin.to_dict(), 'feature_sha256': raw_data.signal_hash(list(features.values())),
                        'sampen_B': denominator, 'sampen_A': numerator,
                        'mse_scales': json.dumps(scales),
                        'mse_finite_count': sum(item['state'] == 'finite' for item in scales),
                        'nonfinite_features': json.dumps([key for key, value in features.items() if not np.isfinite(value)]),
                        'warnings': json.dumps([str(item.message) for item in captured])})
        if (index + 1) % 25 == 0 or index + 1 == len(signals):
            print(f'{name}: {index + 1}/{len(signals)} windows', flush=True)
    return pd.DataFrame(rows), pd.DataFrame(details)


def build(data_root, output, datasets=raw_data.DATASETS, limit=None):
    output = Path(output).resolve()
    source_dir = Path(__file__).resolve().parent
    input_root = Path(data_root).resolve()
    if output == input_root or input_root in output.parents:
        raise ValueError('Output must be separate from the raw data directory')
    if limit is not None and limit < 1:
        raise ValueError('Smoke limit must be positive')
    output.mkdir(parents=True, exist_ok=False)
    manifest = {
        'status': 'running', 'scope': 'smoke' if limit is not None else 'feature_extraction_only',
        'data_root': str(data_root), 'datasets': list(datasets), 'configuration': CONFIG,
        'configuration_version': '2026-12-03',
        'python': sys.version, 'platform': platform.platform(),
        'source_hashes': {path.name: raw_data.file_hash(path) for path in source_dir.glob('*.py')},
        'packages': {}, 'outputs': {},
    }
    for package in ('numpy', 'scipy', 'pandas', 'scikit-learn', 'ripser', 'PyWavelets'):
        manifest['packages'][package] = importlib.metadata.version(package)
    manifest_path = output / 'manifest.json'
    manifest_path.write_text(json.dumps(manifest, indent=2) + '\n')
    try:
        feature_dir = output / 'features'
        feature_dir.mkdir()
        for name in datasets:
            signals, metadata, exclusions = raw_data.load_raw(name, input_root)
            if limit is not None:
                signals, metadata = signals[:limit], metadata.iloc[:limit].copy()
            frame, details = compute_dataset(name, signals, metadata)
            for kind, table in (('features', frame), ('metadata', details), ('exclusions', exclusions)):
                path = feature_dir / f'{kind}_{name}.csv'
                table.to_csv(path, index=False)
                manifest['outputs'][str(path.relative_to(output))] = raw_data.file_hash(path)
            print(f'{name}: {len(frame)} rows, 23 descriptors computed', flush=True)
        manifest['status'] = 'complete'
    except Exception as error:
        manifest['status'] = 'failed'
        manifest['error'] = f'{type(error).__name__}: {error}'
        raise
    finally:
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n')
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--datasets', nargs='+', choices=raw_data.DATASETS, default=list(raw_data.DATASETS))
    parser.add_argument('--smoke', action='store_true')
    arguments = parser.parse_args()
    build(arguments.data_root, arguments.output, arguments.datasets, limit=3 if arguments.smoke else None)


if __name__ == '__main__':
    main()
