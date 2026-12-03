"""Local raw inputs and immutable window provenance, independent of caches."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

META = {'label', 'cls', 'cls_name', 'subject'}
SYN_CLASSES = ('deterministic', 'chaotic', 'random')
DATASETS = ('easy', 'hard', 'eeg', 'hrv', 'gait')


def feature_names(frame):
    return [column for column in frame if column not in META]


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def signal_hash(signal):
    values = np.asarray(signal, dtype='<f8').copy()
    values[np.isnan(values)] = np.nan
    return hashlib.sha256(values.tobytes()).hexdigest()


def load_raw(name, data_root='data'):
    """Return signals, row metadata and exclusions; never download or read caches."""
    if name not in DATASETS:
        raise ValueError(name)
    root = Path(data_root).resolve()
    signals, rows, exclusions = [], [], []
    checksums = {}

    def add(signal, source, record, window, label, subject=None, **details):
        signal = np.asarray(signal, dtype=float)
        if signal.ndim != 1 or not len(signal) or not np.isfinite(signal).all():
            raise ValueError(f'Invalid signal: {source}, window {window}')
        if source not in checksums:
            checksums[source] = file_hash(source)
        rows.append({
            'row_id': f'{name}:{record}:{window}', 'dataset': name, 'record': record,
            'window': window, 'label_value': label, 'subject': subject,
            'source_file': str(source.relative_to(root)), 'source_sha256': checksums[source],
            'signal_sha256': signal_hash(signal), 'length': len(signal), **details,
        })
        signals.append(signal)

    if name in ('easy', 'hard'):
        for label, kind in enumerate(SYN_CLASSES):
            source = root / (f'{kind}.npy' if name == 'easy' else f'synthetic_hard/{kind}_hard.npy')
            array = np.load(source, allow_pickle=False)
            if array.ndim != 2:
                raise ValueError(f'Expected a two-dimensional array: {source}')
            for window, signal in enumerate(array):
                add(signal, source, kind, window, label)

    elif name == 'eeg':
        import eeg_analysis as eeg

        for label in eeg.EEG_CLASSES:
            directory = root / 'eeg_bonn' / label
            if not directory.is_dir():
                raise FileNotFoundError(directory)
            files = sorted(path for path in directory.iterdir() if path.suffix.lower() == '.txt')
            if not files:
                nested = [path for path in directory.rglob('*') if path.suffix.lower() == '.txt']
                if len({path.parent for path in nested}) != 1:
                    raise ValueError(f'Missing or ambiguous EEG layout: {directory}')
                files = sorted(nested)
            if len(files) != 100:
                raise ValueError(f'Expected 100 EEG segments in {directory}, got {len(files)}')
            for source in files:
                raw = eeg._parse_segment(str(source))
                if len(raw) < 1000 or not np.isfinite(raw).all():
                    raise ValueError(f'Incomplete or nonfinite EEG segment: {source}')
                standardized = (raw - raw.mean()) / (raw.std() + 1e-12)
                add(standardized[:1000], source, f'{label}/{source.name}', 0, label,
                    raw_length=len(raw), normalization='whole_segment_before_prefix')

    elif name == 'hrv':
        import hrv_analysis as hrv

        for label, database, records in (('NSR', hrv.NSR_DB, hrv.NSR_RECS),
                                          ('CHF', hrv.CHF_DB, hrv.CHF_RECS)):
            for record in records:
                directory = root / 'hrv' / database.split('/')[0] / record
                header = directory / f'{record}.hea'
                frequency = hrv._read_fs(str(header))
                candidates = [directory / f'{record}{suffix}' for suffix in ('.atr', '.ecg')]
                source = next((path for path in candidates if path.is_file()), None)
                if source is None:
                    raise FileNotFoundError(f'No annotations for {record}: {directory}')
                intervals, indices, samples = hrv._read_rr_details(str(source), frequency)
                if len(intervals) // 1000 < 2:
                    exclusions.append({'dataset': name, 'record': record, 'reason': 'fewer_than_two_RR_windows'})
                    continue
                for window in range(2):
                    start = window * 1000
                    selected = indices[start:start + 1000]
                    add(intervals[start:start + 1000], source, record, window, label, record,
                        header_file=str(header.relative_to(root)), header_sha256=file_hash(header),
                        sampling_frequency=frequency, rr_policy='all_selected_beats_not_NN',
                        filtered_start=start, original_indices=json.dumps(selected.tolist()),
                        gap_count=int(np.count_nonzero(np.diff(selected) != 1)),
                        first_beat_sample=int(samples[selected[0]]),
                        last_beat_sample=int(samples[selected[-1] + 1]))

    else:
        import gait_analysis as gait

        for record in gait.ALL_RECORDS:
            source = root / 'gait' / f'{record}.ts'
            raw = np.loadtxt(source)
            if raw.ndim != 2 or raw.shape[1] != 13:
                raise ValueError(f'Expected 13-column gait input: {source}')
            strides = raw[:, 1]
            indices = np.flatnonzero(np.isfinite(strides) & (strides >= 0.3) & (strides <= 3.0))
            filtered = strides[indices]
            count = min(len(filtered) // 128, 3)
            if not count:
                exclusions.append({'dataset': name, 'record': record, 'reason': 'no_complete_stride_window'})
            for window in range(count):
                start = window * 128
                selected = indices[start:start + 128]
                add(filtered[start:start + 128], source, record, window, gait._record_class(record), record,
                    filtered_start=start, original_indices=json.dumps(selected.tolist()),
                    gap_count=int(np.count_nonzero(np.diff(selected) != 1)))

    metadata = pd.DataFrame(rows)
    if metadata.empty or metadata.row_id.duplicated().any():
        raise ValueError(f'No rows or duplicate window identifiers for {name}')
    return signals, metadata, pd.DataFrame(exclusions, columns=['dataset', 'record', 'reason'])


def load(name, data_root='data', feature_dir='results/features'):
    """Compatibility interface, with mandatory provenance and row-order checks."""
    signals, metadata, _ = load_raw(name, data_root)
    directory = Path(feature_dir)
    frame = pd.read_csv(directory / f'features_{name}.csv', float_precision='round_trip')
    saved = pd.read_csv(directory / f'metadata_{name}.csv')
    for column in ('row_id', 'source_sha256', 'signal_sha256'):
        if saved[column].tolist() != metadata[column].tolist():
            raise ValueError(f'{name}: cached {column} does not match raw row order')
    row_hashes = [signal_hash(row) for row in frame[feature_names(frame)].to_numpy(dtype=float)]
    if row_hashes != saved.feature_sha256.tolist():
        raise ValueError(f'{name}: feature values or their row order changed')
    label_column = 'label' if name in ('easy', 'hard') else 'cls'
    labels = metadata.label_value.to_numpy()
    if len(frame) != len(metadata) or frame[label_column].astype(str).tolist() != metadata.label_value.astype(str).tolist():
        raise ValueError(f'{name}: cached labels or row count do not match raw inputs')
    groups = metadata.subject.to_numpy() if name in ('hrv', 'gait') else None
    if groups is not None and frame.subject.astype(str).tolist() != metadata.subject.astype(str).tolist():
        raise ValueError(f'{name}: cached subjects do not match raw inputs')
    return signals, labels, groups, frame
