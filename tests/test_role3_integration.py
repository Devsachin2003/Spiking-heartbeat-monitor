"""Synthetic SOFTWARE checks only: these are not ECG training/results."""
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch.utils.data import DataLoader

import baseline
import baseline_train as integration

RECORDS = {'train': {'101'}, 'val': {'105'}, 'test': {'100'}}
NORMALIZATION = {'mean': 0.0, 'std': 1.0, 'fit_split': 'train', 'ddof': 0}


def fixtures(records=None):
    records = records or ['101', '105', '100']
    generator = torch.Generator().manual_seed(123)
    loaders = []
    for index, record in enumerate(records):
        x = torch.randn(8, 1, 256, generator=generator)
        x = (x - x.mean()) / x.std(correction=0)
        rows = [dict(x=x[i], y=torch.tensor(i % 2), record_id=record,
                     beat_id=f'{index}:{i}') for i in range(8)]
        loaders.append(DataLoader(rows, batch_size=3, shuffle=index == 0,
                                  generator=torch.Generator().manual_seed(42)))
    return loaders


def audit(loaders, counts=(4, 4), normalization=None, records=None):
    return integration.audit_loaders(loaders, counts, normalization or NORMALIZATION,
                                     expected_records=records or RECORDS)


def test_full_counts_and_rng_preserved():
    loaders = fixtures()
    torch_state = torch.get_rng_state().clone()
    generator_states = [loader.generator.get_state().clone() for loader in loaders]
    report, fixed = audit(loaders)
    assert report['train']['class_counts'] == [4, 4]
    assert report['train']['beats'] == 8
    assert fixed.shape == (3, 1, 256)
    assert torch.equal(torch_state, torch.get_rng_state())
    assert all(torch.equal(state, loader.generator.get_state())
               for state, loader in zip(generator_states, loaders))


@pytest.mark.parametrize('counts', [(2, 1), (8, 0), (-1, 9), (4.5, 3.5)])
def test_reject_wrong_or_invalid_counts(counts):
    with pytest.raises(ValueError):
        audit(fixtures(), counts=counts)


@pytest.mark.parametrize('field,value', [
    ('x', torch.zeros(1, 128)),
    ('x', torch.full((1, 256), float('nan'))),
    ('y', torch.tensor(2)),
    ('y', torch.tensor(1.0)),
])
def test_reject_bad_batch_contract(field, value):
    loaders = fixtures()
    loaders[0].dataset[0][field] = value
    with pytest.raises((ValueError, RuntimeError)):
        audit(loaders)


def test_reject_shuffled_evaluation():
    loaders = fixtures()
    loaders[1] = DataLoader(loaders[1].dataset, batch_size=3, shuffle=True)
    with pytest.raises(ValueError, match='must not be shuffled'):
        audit(loaders)


def test_reject_duplicate_beats():
    loaders = fixtures()
    loaders[0].dataset[1]['beat_id'] = '0:0'
    with pytest.raises(ValueError, match='Duplicate'):
        audit(loaders)


def test_reject_shared_patient_across_different_records():
    loaders = fixtures(['201', '202', '100'])
    with pytest.raises(ValueError, match='Patient overlap'):
        audit(loaders, records={'train': {'201'}, 'val': {'202'}, 'test': {'100'}})


def test_reject_non_training_normalizer():
    with pytest.raises(ValueError, match='fit_split=train'):
        audit(fixtures(), normalization={**NORMALIZATION, 'fit_split': 'all'})


def test_exact_shared_import_ignores_shadow_module(monkeypatch):
    monkeypatch.setitem(sys.modules, 'train_eval', SimpleNamespace(fit=None))
    fit = integration.shared_fit()
    assert Path(fit.__code__.co_filename).resolve() == integration.ROOT / 'train_eval.py'


def test_shared_fit_checkpoint_and_gradients(tmp_path):
    baseline.seed_everything(42)
    loaders = fixtures()
    _, fixed = audit(loaders)
    model = baseline.BaselineMLP()
    evidence = integration.verified_fit(model, loaders[0], [4, 4], torch.device('cpu'),
                                      tmp_path / 'synthetic_only', fixed)
    assert evidence['trainable_parameters'] == 8808
    assert evidence['reload_logits_match']
    assert all(evidence['finite_gradient_calls'].values())
    assert evidence['parameter_tensors_changed']
    assert len(evidence['printed_training_losses']) == 1
    assert not evidence['test_evaluated']
    assert evidence['analytical_cost_per_heartbeat']['dense_macs'] == 8772
    assert evidence['fit_sha256'] == integration.digest(integration.ROOT / 'train_eval.py')
    with pytest.raises(FileExistsError):
        integration.verified_fit(model, loaders[0], [4, 4], torch.device('cpu'),
                                 tmp_path / 'synthetic_only', fixed)
