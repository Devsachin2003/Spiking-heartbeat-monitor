"""Verify published baseline evidence without training or changing any result.

Run after `python data.py --download --prepare`. Replays the frozen checkpoint
on each saved split and compares every prediction; this is an integrity check,
not another model selection or a new official test evaluation.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from baseline import BaselineMLP, cost_per_heartbeat, count_trainable_parameters
from data import get_loaders


def read_json(path):
    return json.loads(Path(path).read_text())


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def matches_hash(path, expected):
    """Accept exact bytes or CRLF-to-LF equivalence for known text formats."""
    path = Path(path)
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() == expected:
        return True
    return (path.suffix.lower() in {'.py', '.json', '.csv', '.log'}
            and hashlib.sha256(content.replace(b'\r\n', b'\n')).hexdigest() == expected)


def verify(handoff, data_dir):
    handoff = Path(handoff)
    manifest = read_json(handoff / 'artifact_sha256.json')
    missing_logs = []
    # These historical logs are not required for numerical replay. Report their
    # absence explicitly; every other manifest entry remains mandatory.
    optional_logs = {'trials/seed42_lr0003/training.log',
                     'trials/seed42_lr001/training.log'}
    for name, expected in manifest.items():
        if name in optional_logs and not (handoff / name).exists():
            missing_logs.append(name)
            print(f'WARNING: historical training log missing: {name}', file=sys.stderr)
            continue
        if not matches_hash(handoff / name, expected):
            raise ValueError(f'Changed handoff artifact: {name}')
    experiment = read_json(handoff / 'experiment.json')
    for name in ['baseline.py', 'baseline_train.py', 'data.py', 'train_eval.py']:
        if not matches_hash(ROOT / name, experiment['source_sha256'][name]):
            raise ValueError(f'Training source changed: {name}')
    if sha256(handoff / 'best.pt') != experiment['checkpoint_sha256']:
        raise ValueError('Selected checkpoint hash mismatch')
    checkpoint = torch.load(handoff / 'best.pt', map_location='cpu', weights_only=True)
    if checkpoint['epoch'] != experiment['selected_epoch']:
        raise ValueError('Selected checkpoint epoch mismatch')
    model = BaselineMLP()
    model.load_state_dict(checkpoint['model_state'])
    model.eval()
    torch.set_num_threads(1)
    config = {**experiment['loader_config'], 'data_dir': str(Path(data_dir).resolve())}
    _, val, test = get_loaders(config)
    norm = read_json(Path(config['data_dir']) / 'processed/v1_full/normalization.json')
    np.testing.assert_allclose([norm['mean'], norm['std']],
                               [experiment['normalization']['mean'], experiment['normalization']['std']],
                               rtol=1e-10, atol=1e-12)
    report = {'scope': 'Saved evidence verification only; no training or model selection', 'splits': {}}
    for split, loader in [('val', val), ('test', test)]:
        with (handoff / split / 'predictions.csv').open(newline='') as handle:
            rows = list(csv.DictReader(handle))
        if len(rows) != len(loader.dataset):
            raise ValueError(f'{split} row count does not match data')
        confusion = np.zeros((2, 2), dtype=np.int64)
        stat_totals = {}
        offset = 0
        max_probability_error = 0.0
        with torch.no_grad():
            for batch in loader:
                output = model(batch['x'], collect_stats=True)
                predicted = output['logits'].argmax(1).numpy()
                probabilities = output['logits'].softmax(1)[:, 1].numpy()
                part = rows[offset:offset + len(predicted)]
                identities = [(row['beat_id'], row['record_id'], int(row['sample_index']), int(row['y_true'])) for row in part]
                actual = list(zip(batch['beat_id'], batch['record_id'], batch['sample_index'].tolist(), batch['y'].tolist()))
                if identities != actual:
                    raise ValueError(f'{split} prediction identities/labels do not match the manifest')
                np.testing.assert_array_equal(predicted, [int(row['y_pred']) for row in part])
                saved_probabilities = np.asarray([float(row['p_abnormal']) for row in part])
                # Permit observed float32 CPU/platform rounding. Class predictions
                # above still must match exactly, along with labels and IDs.
                np.testing.assert_allclose(probabilities, saved_probabilities, rtol=1e-6, atol=1e-6)
                max_probability_error = max(max_probability_error, float(np.abs(probabilities - saved_probabilities).max()))
                np.add.at(confusion, (batch['y'].numpy(), predicted), 1)
                for name, value in output['stats'].items():
                    stat_totals[name] = stat_totals.get(name, 0) + int(value.sum())
                offset += len(predicted)
        tn, fp, fn, tp = map(int, confusion.ravel())
        derived = {
            'balanced_accuracy': ((tn / (tn + fp)) + (tp / (tp + fn))) / 2,
            'abnormal_recall': tp / (tp + fn),
            'abnormal_precision': tp / (tp + fp) if tp + fp else 0.,
            'abnormal_f1': 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.,
            'accuracy': (tn + tp) / len(rows),
        }
        metrics = read_json(handoff / split / 'metrics.json')
        np.testing.assert_array_equal(confusion, metrics['confusion_matrix'])
        for name, value in derived.items():
            np.testing.assert_allclose(value, metrics[name], rtol=0, atol=1e-12)
        cost = read_json(handoff / split / 'cost.json')
        if cost['trainable_parameters'] != count_trainable_parameters(model):
            raise ValueError('Parameter count mismatch')
        if cost['additional_overhead_per_beat']['relu_activations'] != cost_per_heartbeat()['relu_activations']:
            raise ValueError('ReLU overhead mismatch')
        for name, total in stat_totals.items():
            np.testing.assert_allclose(total, cost['totals'][name], rtol=0, atol=0)
            np.testing.assert_allclose(total / len(rows), cost['mean_per_beat'][name], rtol=0, atol=1e-12)
        report['splits'][split] = {'predictions_verified': len(rows), 'max_probability_error': max_probability_error,
                                  'metrics_verified': True, 'costs_verified': True, 'identities_and_labels_verified': True}
    report['checkpoint_sha256'] = experiment['checkpoint_sha256']
    report['probability_tolerance'] = {'rtol': 1e-6, 'atol': 1e-6}
    report['numerical_replay_passed'] = True
    report['missing_historical_logs'] = missing_logs
    report['artifact_integrity_passed'] = not missing_logs
    report['verification_status'] = 'passed_with_warnings' if missing_logs else 'passed'
    report['all_passed'] = not missing_logs
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--handoff', type=Path, default=ROOT / 'results/role3')
    parser.add_argument('--data-dir', type=Path, default=ROOT / 'data')
    args = parser.parse_args()
    print(json.dumps(verify(args.handoff, args.data_dir), indent=2))
