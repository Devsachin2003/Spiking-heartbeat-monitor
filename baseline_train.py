"""Role 3 data audit, smoke/validation training and shared evaluation entry point."""
from __future__ import annotations
import argparse, contextlib, csv, hashlib, importlib.util, inspect, io, json, math, random, re, sys
import importlib.metadata
import subprocess
from pathlib import Path
import torch
from torch.utils.data import DataLoader, RandomSampler, SequentialSampler
import baseline

ROOT = Path(__file__).resolve().parent
# Fixed-v1 split confirmed in Role 1's merged data.py.
EXPECTED_RECORDS = {
    'train': set('101 106 108 111 112 114 115 116 119 122 123 124 200 203 205 208 209 212 213 214 215 220 221 222 228 230 233 234'.split()),
    'val': set('105 109 118 207 223 231'.split()),
    'test': set('100 103 113 117 121 201 202 210 219 232'.split()),
}

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def load_file(path, name):
    path=Path(path).resolve()
    if not path.is_file(): raise FileNotFoundError(f'Actual source file required: {path}')
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec)
    old_path=sys.path.copy()
    try:
        sys.path.insert(0,str(path.parent));sys.modules[name]=module;spec.loader.exec_module(module)
    finally:sys.path[:]=old_path
    return module

def shared_fit():
    # Explicit sibling path prevents an unrelated train_eval.py on PYTHONPATH
    # or already cached under that module name from being used accidentally.
    module=load_file(ROOT/'train_eval.py','_role3_shared_train_eval')
    inspect.signature(module.fit).bind(None,None,None,None,checkpoint_path='x',epochs=1,lr=.001)
    return module.fit

@contextlib.contextmanager
def preserve_rng(loaders):
    state=torch.get_rng_state();py=random.getstate();states={}
    cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    try:
        import numpy as np
        np_state=np.random.get_state()
    except ImportError:np=None;np_state=None
    for loader in loaders:
        for obj in [loader,getattr(loader,'sampler',None)]:
            generator=getattr(obj,'generator',None)
            if isinstance(generator,torch.Generator):states[id(generator)]=(generator,generator.get_state())
    try:yield
    finally:
        torch.set_rng_state(state);random.setstate(py)
        if cuda is not None:torch.cuda.set_rng_state_all(cuda)
        if np is not None:np.random.set_state(np_state)
        for generator,value in states.values():generator.set_state(value)

def patient(record):return '201_202' if record in {'201','202'} else record

def audit_loaders(loaders, class_counts, normalization, *, expected_records=EXPECTED_RECORDS):
    """Audit the actual complete loader datasets; no model sees val/test inputs.

    Normalizer provenance is declared by Role 1, not inferred from an array.
    Aggregate moments independently check global centering/scaling consistency.
    Source review is still required to establish how the supplied scaler was fit.
    """
    if not isinstance(loaders,(tuple,list)) or len(loaders)!=3:
        raise ValueError('get_loaders(config) must return (train, val, test)')
    counts=torch.as_tensor(class_counts,dtype=torch.float64)
    if counts.shape!=(2,) or not torch.isfinite(counts).all() or (counts<=0).any() or not torch.equal(counts,counts.round()):
        raise ValueError('Provide positive integer full-training counts [normal, abnormal]')
    if normalization.get('fit_split')!='train' or normalization.get('ddof')!=0:
        raise ValueError('Role 1 normalization evidence must declare fit_split=train and ddof=0')
    for key in ['mean','std']:
        value=normalization.get(key)
        if not isinstance(value,(int,float)) or not torch.isfinite(torch.tensor(value,dtype=torch.float64)):
            raise ValueError(f'Finite normalization {key} required')
    if normalization['std']<=0:raise ValueError('Positive training standard deviation required')
    report={};seen_patients=set();all_ids=set();fixed=None
    with preserve_rng(loaders):
        for split,loader in zip(['train','val','test'],loaders):
            if not isinstance(loader,DataLoader):raise TypeError('Expected torch DataLoader')
            if loader.drop_last:raise ValueError('drop_last must be False: audit must see all beats')
            if loader.num_workers!=0:raise ValueError('Use num_workers=0 for this reproducible integration audit')
            if split=='train':
                if not isinstance(loader.sampler,RandomSampler) or loader.sampler.replacement:
                    raise ValueError('Training requires shuffled sampling without replacement')
            elif not isinstance(loader.sampler,SequentialSampler):raise ValueError('Validation/test must not be shuffled')
            observed=torch.zeros(2,dtype=torch.int64);records=set();n=0;total=0.;squares=0.;samples=0
            for batch in loader:
                if not isinstance(batch,dict) or not {'x','y','record_id','beat_id'}.issubset(batch):
                    raise ValueError('Batch must include x, y, record_id, beat_id for provenance checks')
                x,y=batch['x'],batch['y']
                if x.dtype!=torch.float32 or x.ndim!=3 or tuple(x.shape[1:])!=(1,256) or not torch.isfinite(x).all():
                    raise ValueError('Expected finite float32 x [B,1,256]')
                if y.dtype!=torch.int64 or y.shape!=(len(x),) or not ((y==0)|(y==1)).all():
                    raise ValueError('Expected int64 binary y [B]')
                if len(batch['record_id'])!=len(y) or len(batch['beat_id'])!=len(y):raise ValueError('Identifier length mismatch')
                if split=='train' and fixed is None:fixed=x.detach().cpu().clone()
                observed+=torch.bincount(y.cpu(),minlength=2);n+=len(y)
                for record,beat in zip(batch['record_id'],batch['beat_id']):
                    record=str(record.item() if isinstance(record,torch.Tensor) else record)
                    beat=str(beat.item() if isinstance(beat,torch.Tensor) else beat)
                    identity=(record,beat)
                    if identity in all_ids:raise ValueError('Duplicate beat IDs or cross-split beat leakage')
                    all_ids.add(identity);records.add(record)
                if split=='train':
                    values=x.double();total+=float(values.sum());squares+=float((values*values).sum());samples+=x.numel()
            if not n or n!=len(loader.dataset):raise ValueError('Empty or incomplete loader traversal')
            patients={patient(r) for r in records}
            if seen_patients.intersection(patients):raise ValueError('Patient overlap between splits')
            seen_patients.update(patients)
            if records!=expected_records[split]:raise ValueError(f'{split} record IDs differ from the agreed fixed-v1 split')
            report[split]={'beats':n,'class_counts':observed.tolist(),'record_ids':sorted(records),'patients':len(patients)}
            if split=='train':
                if observed.tolist()!=counts.to(torch.int64).tolist():raise ValueError('Supplied counts differ from the complete training loader')
                mean=total/samples;std=max(0.,squares/samples-mean*mean)**.5
                if abs(mean)>1e-4 or abs(std-1)>1e-4:
                    raise ValueError('Training windows are not globally centered/scaled as agreed')
                report[split].update(normalized_mean=mean,normalized_population_std=std,
                    shuffle_seed='42, set before loader construction; explicit loader/sampler generators reset to 42')
    report['normalization_evidence']=normalization
    report['scope']='Structure, counts, patient IDs and normalized moments checked; scaler fit provenance declared by Role 1 and requires source review.'
    return report,fixed

class Tee(io.TextIOBase):
    def __init__(self,*streams):self.streams=streams
    def write(self,text):
        for stream in self.streams:stream.write(text);stream.flush()
        return len(text)
    def flush(self):
        for stream in self.streams:stream.flush()

def verified_fit(model,train_loader,class_counts,device,run_dir,fixed_batch,*,epochs=1,lr=.001):
    """Call the exact teammate fit(), instrument gradients, verify last.pt."""
    run=Path(run_dir)
    if run.exists():raise FileExistsError(f'Refusing to overwrite existing path: {run}')
    run.mkdir(parents=True)
    fit=shared_fit();before={k:p.detach().cpu().clone() for k,p in model.named_parameters()}
    gradient_calls={k:0 for k in before};handles=[]
    def hook_for(name):
        def hook(gradient):
            if not torch.isfinite(gradient).all():raise ValueError(f'Non-finite gradient: {name}')
            gradient_calls[name]+=1;return gradient
        return hook
    for name,p in model.named_parameters():handles.append(p.register_hook(hook_for(name)))
    try:
        with (run/'training.log').open('w') as log,contextlib.redirect_stdout(Tee(sys.stdout,log)):
            fit(model,train_loader,class_counts,device,checkpoint_path=run/'last.pt',epochs=epochs,lr=lr)
    finally:
        for handle in handles:handle.remove()
    if not all(torch.isfinite(p).all() for p in model.parameters()):
        raise AssertionError('Non-finite trained parameters')
    if not all(gradient_calls.values()):raise AssertionError('Some parameters received no gradients')
    changed=[k for k,p in model.named_parameters() if not torch.equal(before[k],p.detach().cpu())]
    if not changed:raise AssertionError('No parameter tensors changed')
    checkpoint=torch.load(run/'last.pt',map_location=device,weights_only=True)
    if set(checkpoint)!={'model_state','epoch'} or checkpoint['epoch']!=epochs:
        raise AssertionError('Unexpected checkpoint contract')
    reloaded=baseline.BaselineMLP().to(device);reloaded.load_state_dict(checkpoint['model_state'])
    model.eval();reloaded.eval();fixed_batch=fixed_batch.to(device)
    with torch.no_grad():
        actual=model(fixed_batch)['logits'];restored=reloaded(fixed_batch)['logits']
    if not torch.isfinite(actual).all() or not torch.isfinite(restored).all():
        raise AssertionError('Non-finite evaluation logits')
    torch.testing.assert_close(actual,restored,rtol=1e-6,atol=1e-7)
    losses=[float(v) for v in re.findall(r'train loss:\s*([0-9.eE+-]+)',(run/'training.log').read_text())]
    if len(losses)!=epochs or not torch.isfinite(torch.tensor(losses)).all():raise AssertionError('Missing/non-finite epoch losses')
    return {'fit_source':str(Path(inspect.getsourcefile(fit)).resolve()),'fit_sha256':digest(ROOT/'train_eval.py'),
        'baseline_source':str(Path(baseline.__file__).resolve()),'baseline_sha256':digest(ROOT/'baseline.py'),
        'epochs':epochs,'lr':lr,'device':str(device),'checkpoint':'last.pt','checkpoint_kind':'final epoch, not validation-selected',
        'checkpoint_sha256':digest(run/'last.pt'),'parameter_tensors_changed':changed,
        'finite_gradient_calls':gradient_calls,'reload_logits_match':True,
        'printed_training_losses':losses,'trainable_parameters':baseline.count_trainable_parameters(model),
        'analytical_cost_per_heartbeat':baseline.cost_per_heartbeat(),
        'validation_evaluated':False,'test_evaluated':False}


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def plot_history(run_dir):
    """Plot the shared runner's measurements without computing new metrics."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    with (Path(run_dir) / 'history.csv').open(newline='') as handle:
        rows = list(csv.DictReader(handle))
    epochs = [int(row['epoch']) for row in rows]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5), layout='constrained')
    axes[0].plot(epochs, [float(row['train_weighted_loss']) for row in rows], marker='o')
    axes[0].set(title='Baseline training', xlabel='Epoch', ylabel='Weighted cross-entropy')
    scores = [float(row['val_balanced_accuracy']) for row in rows]
    axes[1].plot(epochs, scores, marker='o')
    best = max(range(len(scores)), key=scores.__getitem__)
    axes[1].scatter([epochs[best]], [scores[best]], color='darkorange', label='Selected epoch', zorder=3)
    axes[1].set(title='Baseline validation', xlabel='Epoch', ylabel='Balanced accuracy', ylim=(0, 1))
    axes[1].legend()
    fig.savefig(Path(run_dir) / 'learning_curves.png', dpi=160)
    plt.close(fig)


def verified_validation_fit(model, loaders, counts, device, run_dir, fixed, *, epochs=30, lr=.001):
    """Use shared fit; verify its selected checkpoint even if final weights differ."""
    if not 1 <= epochs <= 30 or loaders[1] is None:
        raise ValueError('Validation training requires a validation loader and 1–30 epochs')
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=False)
    fit = shared_fit()
    before = {name: p.detach().cpu().clone() for name, p in model.named_parameters()}
    gradient_calls = dict.fromkeys(before, 0)

    def check_gradient(name):
        def hook(gradient):
            if not torch.isfinite(gradient).all():
                raise ValueError(f'Non-finite gradient: {name}')
            gradient_calls[name] += 1
            return gradient
        return hook

    handles = [p.register_hook(check_gradient(name)) for name, p in model.named_parameters()]
    try:
        with (run_dir / 'training.log').open('w') as log, contextlib.redirect_stdout(Tee(sys.stdout, log)):
            fit(model, loaders[0], counts, device, checkpoint_path=run_dir / 'best.pt',
                epochs=epochs, lr=lr, val_loader=loaders[1])
    finally:
        for handle in handles:
            handle.remove()
    if not all(gradient_calls.values()):
        raise AssertionError('Some parameters received no gradients')
    if not all(torch.isfinite(p).all() for p in model.parameters()):
        raise AssertionError('Non-finite final weights')
    with (run_dir / 'history.csv').open(newline='') as handle:
        history = list(csv.DictReader(handle))
    if not 1 <= len(history) <= epochs:
        raise AssertionError('Missing or invalid training history')
    for epoch, row in enumerate(history, 1):
        score = float(row['val_balanced_accuracy'])
        if int(row['epoch']) != epoch or not 0 <= score <= 1 or not math.isfinite(float(row['train_weighted_loss'])):
            raise AssertionError('Invalid epoch or non-finite history metric')
    # max retains the earliest row on ties, matching the agreed shared trainer.
    best = max(history, key=lambda row: float(row['val_balanced_accuracy']))
    checkpoint = torch.load(run_dir / 'best.pt', map_location=device, weights_only=True)
    if checkpoint['epoch'] != int(best['epoch']) or checkpoint['val_balanced_accuracy'] != float(best['val_balanced_accuracy']):
        raise AssertionError('Checkpoint does not match validation selection')
    # The in-memory model may contain later, worse weights. Reload BOTH models
    # from the selected checkpoint instead of comparing it with the last epoch.
    model.load_state_dict(checkpoint['model_state'])
    restored = baseline.BaselineMLP().to(device)
    restored.load_state_dict(checkpoint['model_state'])
    model.eval()
    restored.eval()
    with torch.no_grad():
        actual = model(fixed.to(device))['logits']
        expected = restored(fixed.to(device))['logits']
    if not torch.isfinite(actual).all():
        raise AssertionError('Non-finite selected-checkpoint logits')
    torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-7)
    changed = [name for name, p in model.named_parameters() if not torch.equal(before[name], p.detach().cpu())]
    if not changed:
        raise AssertionError('Selected checkpoint has no updated parameters')
    return {'checkpoint': 'best.pt', 'checkpoint_kind': 'validation-selected',
            'checkpoint_sha256': digest(run_dir / 'best.pt'), 'epochs_run': len(history),
            'best_epoch': checkpoint['epoch'], 'validation_balanced_accuracy': checkpoint['val_balanced_accuracy'],
            'finite_gradient_calls': gradient_calls, 'parameter_tensors_changed': changed,
            'reload_logits_match': True, 'validation_evaluated': True, 'test_evaluated': False}


def data_context(args):
    """Read actual Role 1 defaults and prove supplied metadata matches its files."""
    module = load_file(args.loader_file, '_role3_data_provider')
    config = json.loads(Path(args.config).read_text())
    config = {**module.DEFAULT_CONFIG, **config}
    expected = {'mode': 'full', 'batch_size': 64, 'seed': 42, 'num_workers': 0}
    if any(config[key] != value for key, value in expected.items()):
        raise ValueError('Use full data, batch_size=64, seed=42 and num_workers=0 for fixed v1')
    data_dir = Path(config['data_dir']).expanduser()
    if not data_dir.is_absolute():
        data_dir = Path(args.loader_file).resolve().parent / data_dir
    config['data_dir'] = str(data_dir.resolve())
    loaders = module.get_loaders(config)
    counts = module.get_class_counts(config)
    if args.class_counts is not None and list(args.class_counts) != counts:
        raise ValueError('Supplied counts differ from Role 1 training counts')
    processed = data_dir / 'processed' / f"{module.PROTOCOL_VERSION}_full"
    normalization = json.loads((processed / 'normalization.json').read_text())
    if args.normalization and json.loads(Path(args.normalization).read_text()) != normalization:
        raise ValueError('Supplied normalizer differs from the normalizer used by the loader')
    audit, fixed = audit_loaders(loaders, counts, normalization)
    hashes = {name: digest(processed / name) for name in
              ['windows.npz', 'manifest.csv', 'normalization.json', 'class_counts.json', 'data_config.json']}
    return loaders, counts, fixed, {'loader_config': config, 'class_counts': counts,
                                  'normalization': normalization, 'data_audit': audit,
                                  'data_sha256': hashes}


def source_identity(loader_file):
    return {name: digest(path) for name, path in {
        'baseline.py': ROOT / 'baseline.py', 'baseline_train.py': ROOT / 'baseline_train.py',
        'train_eval.py': ROOT / 'train_eval.py', 'data.py': Path(loader_file)}.items()}


def evaluate_run(args, device):
    """Delegate metrics/cost/predictions to Role 4; never retrain or select on test."""
    run_dir = Path(args.evaluate_run).resolve()
    saved = json.loads((run_dir / 'config.json').read_text())
    evidence = json.loads((run_dir / 'verification.json').read_text())
    if saved['protocol'] != 'validation' or evidence['checkpoint_kind'] != 'validation-selected':
        raise ValueError('Evaluation requires a completed validation-selected run, not smoke weights')
    checkpoint_path = run_dir / 'best.pt'
    if digest(checkpoint_path) != evidence['checkpoint_sha256'] or digest(run_dir / 'config.json') != evidence['config_sha256']:
        raise ValueError('Run configuration or selected checkpoint changed')
    if source_identity(args.loader_file) != saved['source_sha256']:
        raise ValueError('Model, adapter, loader or shared trainer source differs from the training run')
    # Use the run snapshot rather than the caller’s current/default data config.
    context_args = argparse.Namespace(loader_file=args.loader_file, config=run_dir / 'loader_config.json',
                                      class_counts=None, normalization=None)
    loader_config = json.loads(context_args.config.read_text())
    if loader_config != saved['loader_config']:
        raise ValueError('Saved loader configuration changed')
    loaders, _, _, context = data_context(context_args)
    if context['data_sha256'] != saved['data_sha256']:
        raise ValueError('Prepared dataset or normalization differs from the training run')
    output = run_dir / args.split
    if output.exists():
        raise FileExistsError(f'Evaluation already exists: {output}')
    if args.split == 'test':
        if not args.selection_note or not args.selection_note.strip():
            raise ValueError('Record the validation-only choice with --selection-note before test evaluation')
        selection = {'checkpoint_sha256': evidence['checkpoint_sha256'],
                     'best_epoch': evidence['best_epoch'],
                     'validation_balanced_accuracy': evidence['validation_balanced_accuracy'],
                     'selection_note': args.selection_note, 'test_used_for_selection': False}
        selection_path = run_dir / 'selection.json'
        if selection_path.exists():
            if json.loads(selection_path.read_text()) != selection:
                raise ValueError('Existing selection record differs; preserve it')
        else:
            write_json(selection_path, selection)
    shared = load_file(ROOT / 'train_eval.py', '_role3_shared_train_eval')
    metrics = shared.evaluate(baseline.BaselineMLP(), loaders[1 if args.split == 'val' else 2], device,
                              checkpoint_path=checkpoint_path, output_dir=output,
                              split=args.split, model_kind='baseline')
    print(json.dumps(metrics, indent=2))


def run(args):
    if Path(baseline.__file__).resolve() != ROOT / 'baseline.py':
        raise RuntimeError('Wrong baseline module imported')
    if args.threads < 1:
        raise ValueError('--threads must be positive')
    torch.set_num_threads(args.threads)
    baseline.seed_everything(42)
    device = torch.device(args.device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    if args.evaluate_run:
        if args.check_only:
            raise ValueError('--check-only and --evaluate-run are separate operations')
        return evaluate_run(args, device)
    epochs = args.epochs if args.epochs is not None else (1 if args.protocol == 'smoke' else 30)
    if not 1 <= epochs <= 30 or (args.protocol == 'smoke' and epochs != 1):
        raise ValueError('Smoke requires exactly one epoch; validation allows 1–30')
    if args.lr == .0003 and not args.trial_note:
        raise ValueError('Document the validation-based reason for the second trial with --trial-note')
    if args.run_dir is None:
        name = 'smoke' if args.protocol == 'smoke' else ('seed42_lr001' if args.lr == .001 else 'seed42_lr0003')
        args.run_dir = ROOT / 'runs/baseline' / name
    if not args.check_only and Path(args.run_dir).exists():
        raise FileExistsError(f'Choose a new run directory: {args.run_dir}')
    loaders, counts, fixed, context = data_context(args)
    if args.check_only:
        print(json.dumps(context, indent=2))
        return
    baseline.seed_everything(42)
    model = baseline.BaselineMLP().to(device)
    if args.protocol == 'smoke':
        evidence = verified_fit(model, loaders[0], counts, device, args.run_dir, fixed, epochs=epochs, lr=args.lr)
    else:
        evidence = verified_validation_fit(model, loaders, counts, device, args.run_dir, fixed, epochs=epochs, lr=args.lr)
        plot_history(args.run_dir)
    run_dir = Path(args.run_dir)
    git_head = subprocess.run(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], capture_output=True, text=True)
    config = {**context, 'protocol': args.protocol, 'seed': 42, 'max_epochs': epochs,
              'lr': args.lr, 'optimizer': 'Adam', 'weight_decay': 0, 'device': str(device),
              'threads': args.threads, 'trial_note': args.trial_note,
              'selection_criterion': 'maximum validation balanced accuracy; earliest epoch on ties'
                                    if args.protocol == 'validation' else 'one-epoch smoke only',
              'source_sha256': source_identity(args.loader_file),
              'git_head': git_head.stdout.strip() if git_head.returncode == 0 else None,
              'python': sys.version, 'versions': {name: importlib.metadata.version(name)
                                                for name in ['torch', 'numpy', 'wfdb']}}
    write_json(run_dir / 'config.json', config)
    write_json(run_dir / 'loader_config.json', context['loader_config'])
    write_json(run_dir / 'normalization.json', context['normalization'])
    evidence.update(config_sha256=digest(run_dir / 'config.json'),
                    trainable_parameters=baseline.count_trainable_parameters(model),
                    analytical_cost_per_heartbeat=baseline.cost_per_heartbeat())
    write_json(run_dir / 'verification.json', evidence)
    print('Verified run:', run_dir.resolve())


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--loader-file', type=Path, default=ROOT / 'data.py')
    p.add_argument('--config', type=Path, default=ROOT / 'configs/role1_data_v1.json')
    p.add_argument('--class-counts', nargs=2, type=int, help='Optional assertion; read from Role 1 by default')
    p.add_argument('--normalization', type=Path, help='Optional assertion against the actual Role 1 normalizer')
    p.add_argument('--check-only', action='store_true')
    p.add_argument('--protocol', choices=['smoke', 'validation'], default='smoke')
    p.add_argument('--run-dir', type=Path, help='Fresh directory; default is derived from protocol and learning rate')
    p.add_argument('--epochs', type=int, help='Default: 1 for smoke, 30 for validation')
    p.add_argument('--lr', type=float, choices=[.001, .0003], default=.001)
    p.add_argument('--trial-note', help='Validation-only justification for the optional second learning rate')
    p.add_argument('--device', default='cpu')
    p.add_argument('--threads', type=int, default=1)
    p.add_argument('--evaluate-run', type=Path, help='Completed validation run to evaluate without training')
    p.add_argument('--split', choices=['val', 'test'], default='val')
    p.add_argument('--selection-note', help='Required for test: explain the validation-only choice across trials')
    return p


if __name__ == '__main__':
    run(parser().parse_args())
