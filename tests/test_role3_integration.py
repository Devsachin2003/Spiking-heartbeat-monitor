"""Synthetic SOFTWARE checks only: these are not ECG training/results."""
import sys
import csv
import json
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
        rows = [dict(x=x[i], y=torch.tensor(i % 2), record_id=record, sample_index=torch.tensor(i),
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


def test_validation_reloads_earlier_best_not_last_weights(tmp_path, monkeypatch):
    loaders = fixtures()
    _, fixed = audit(loaders)
    model = baseline.BaselineMLP()
    run_dir = tmp_path / 'selected'

    def fake_fit(model, train_loader, counts, device, *, checkpoint_path, epochs, lr, val_loader):
        assert val_loader is loaders[1]
        # Exercise hooks and produce genuinely different best/final weights.
        batch = next(iter(train_loader))
        model(batch['x'])['logits'].sum().backward()
        with torch.no_grad():
            for p in model.parameters():
                p.add_(.01)
        torch.save({'model_state': model.state_dict(), 'epoch': 1,
                    'val_balanced_accuracy': .75}, checkpoint_path)
        with torch.no_grad():
            for p in model.parameters():
                p.add_(10)
        with (Path(checkpoint_path).parent / 'history.csv').open('w', newline='') as handle:
            writer = csv.writer(handle)
            writer.writerow(['epoch', 'train_weighted_loss', 'val_balanced_accuracy', 'saved_checkpoint'])
            writer.writerows([(1, .7, .75, True), (2, .5, .75, False), (3, .4, .5, False)])

    monkeypatch.setattr(integration, 'shared_fit', lambda: fake_fit)
    evidence = integration.verified_validation_fit(model, loaders, [4, 4], torch.device('cpu'),
                                                  run_dir, fixed, epochs=3)
    assert evidence['best_epoch'] == 1  # Earliest tied maximum.
    assert evidence['epochs_run'] == 3
    checkpoint = torch.load(run_dir / 'best.pt', weights_only=True)
    assert all(torch.equal(model.state_dict()[key], value) for key, value in checkpoint['model_state'].items())
    with pytest.raises(FileExistsError):
        integration.verified_validation_fit(model, loaders, [4, 4], torch.device('cpu'), run_dir, fixed)


def test_validation_requires_validation_data(tmp_path):
    loaders = fixtures()
    _, fixed = audit(loaders)
    loaders[1] = None
    with pytest.raises(ValueError, match='validation loader'):
        integration.verified_validation_fit(baseline.BaselineMLP(), loaders, [4, 4], torch.device('cpu'),
                                            tmp_path / 'invalid', fixed)


@pytest.fixture
def completed_validation_run(tmp_path, monkeypatch):
    loaders = fixtures()
    _, fixed = audit(loaders)
    run_dir = tmp_path / 'validation'
    baseline.seed_everything(42)
    evidence = integration.verified_validation_fit(baseline.BaselineMLP(), loaders, [4, 4],
                                                   torch.device('cpu'), run_dir, fixed, epochs=2)
    loader_file = integration.ROOT / 'data.py'
    context = {'loader_config': {'mode': 'full'}, 'data_sha256': {'windows.npz': 'fixture'}}
    config = {**context, 'protocol': 'validation', 'source_sha256': integration.source_identity(loader_file)}
    integration.write_json(run_dir / 'config.json', config)
    integration.write_json(run_dir / 'loader_config.json', context['loader_config'])
    evidence['config_sha256'] = integration.digest(run_dir / 'config.json')
    integration.write_json(run_dir / 'verification.json', evidence)
    monkeypatch.setattr(integration, 'data_context', lambda args: (loaders, [4, 4], fixed, context))
    args = integration.parser().parse_args(['--evaluate-run', str(run_dir)])
    return args, context


def test_shared_evaluation_exports_selected_checkpoint_once(completed_validation_run):
    args, _ = completed_validation_run
    integration.evaluate_run(args, torch.device('cpu'))
    output = args.evaluate_run / 'val'
    metrics = json.loads((output / 'metrics.json').read_text())
    evidence = json.loads((args.evaluate_run / 'verification.json').read_text())
    assert metrics['checkpoint_epoch'] == evidence['best_epoch']
    assert metrics['n_beats'] == 8
    assert (output / 'predictions.csv').is_file() and (output / 'cost.json').is_file()
    assert not (args.evaluate_run / 'test').exists()
    with pytest.raises(FileExistsError):
        integration.evaluate_run(args, torch.device('cpu'))


@pytest.mark.parametrize('filename', ['best.pt', 'config.json', 'loader_config.json'])
def test_evaluation_rejects_changed_run(completed_validation_run, filename):
    args, _ = completed_validation_run
    path = args.evaluate_run / filename
    if filename == 'loader_config.json':
        path.write_text('{"mode": "sample"}')
    else:
        with path.open('ab') as handle:
            handle.write(b'\n')
    with pytest.raises(ValueError, match='changed'):
        integration.evaluate_run(args, torch.device('cpu'))


def test_evaluation_rejects_changed_dataset(completed_validation_run):
    args, context = completed_validation_run
    context['data_sha256']['windows.npz'] = 'different'
    with pytest.raises(ValueError, match='dataset'):
        integration.evaluate_run(args, torch.device('cpu'))


def test_test_evaluation_requires_recorded_validation_selection(completed_validation_run):
    args, _ = completed_validation_run
    args.split = 'test'
    with pytest.raises(ValueError, match='selection-note'):
        integration.evaluate_run(args, torch.device('cpu'))
    assert not (args.evaluate_run / 'test').exists()
    args.selection_note = 'Synthetic fixture only: choose by validation score.'
    integration.evaluate_run(args, torch.device('cpu'))
    selection = json.loads((args.evaluate_run / 'selection.json').read_text())
    assert selection['test_used_for_selection'] is False
    assert (args.evaluate_run / 'test/metrics.json').exists()


def test_validation_command_saves_complete_run_and_evaluates(tmp_path, monkeypatch):
    loaders = fixtures()
    audit_report, fixed = audit(loaders)
    context = {'loader_config': {'mode': 'full'}, 'class_counts': [4, 4],
               'normalization': NORMALIZATION, 'data_audit': audit_report,
               'data_sha256': {'windows.npz': 'synthetic-fixture'}}
    monkeypatch.setattr(integration, 'data_context', lambda args: (loaders, [4, 4], fixed, context))
    run_dir = tmp_path / 'cli-validation'
    args = integration.parser().parse_args(['--protocol', 'validation', '--epochs', '2',
                                             '--run-dir', str(run_dir)])
    integration.run(args)
    assert (run_dir / 'learning_curves.png').is_file()
    evidence = json.loads((run_dir / 'verification.json').read_text())
    assert evidence['checkpoint_kind'] == 'validation-selected'
    config = json.loads((run_dir / 'config.json').read_text())
    assert config['protocol'] == 'validation' and config['seed'] == 42
    eval_args = integration.parser().parse_args(['--evaluate-run', str(run_dir)])
    integration.run(eval_args)
    assert (run_dir / 'val/metrics.json').is_file()
    assert not (run_dir / 'test').exists()


def test_second_trial_requires_reason_before_creating_run(tmp_path):
    target = tmp_path / 'invalid-trial'
    args = integration.parser().parse_args(['--protocol', 'validation', '--lr', '0.0003',
                                             '--run-dir', str(target)])
    with pytest.raises(ValueError, match='trial-note'):
        integration.run(args)
    assert not target.exists()
