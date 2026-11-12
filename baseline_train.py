"""Role 3 adapter for Role 4's unchanged fit(); no competing trainer or evaluator."""
from __future__ import annotations
import argparse, contextlib, hashlib, importlib.util, inspect, io, json, random, re, sys
from pathlib import Path
import torch
from torch.utils.data import DataLoader, RandomSampler, SequentialSampler
import baseline

ROOT = Path(__file__).resolve().parent
# Prior team planning guide, slide 15; Role 1 must confirm these settings.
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

def run(args):
    if Path(baseline.__file__).resolve()!=ROOT/'baseline.py':raise RuntimeError('Wrong baseline module imported')
    if args.epochs<1 or args.epochs>30:raise ValueError('Use 1 to 30 epochs')
    if args.protocol=='smoke' and args.epochs!=1:raise ValueError('Smoke protocol is exactly one epoch')
    if args.protocol=='fixed-epochs' and not args.protocol_note:
        raise ValueError('Record the team fixed-epoch protocol decision with --protocol-note; do not silently replace validation selection')
    note=Path(args.protocol_note).read_text() if args.protocol_note else None
    baseline.seed_everything(42)
    module=load_file(args.loader_file,'_role3_data_provider')
    config=json.loads(Path(args.config).read_text());loaders=module.get_loaders(config)
    if not isinstance(loaders,(tuple,list)) or len(loaders)!=3:raise ValueError('Expected (train, val, test)')
    for loader in loaders:
        for obj in [loader,getattr(loader,'sampler',None)]:
            generator=getattr(obj,'generator',None)
            if isinstance(generator,torch.Generator):generator.manual_seed(42)
    normalization=json.loads(Path(args.normalization).read_text())
    audit,fixed=audit_loaders(loaders,args.class_counts,normalization)
    if args.check_only:
        print(json.dumps(audit,indent=2));return
    device=torch.device(args.device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    # Construction is seeded independently of any random setup inside Role 1.
    baseline.seed_everything(42);model=baseline.BaselineMLP()
    evidence=verified_fit(model,loaders[0],args.class_counts,device,args.run_dir,fixed,epochs=args.epochs,lr=args.lr)
    evidence.update(scope='Real-data integration smoke run' if args.protocol=='smoke' else 'Team-approved fixed-epoch baseline run',
        protocol_note=note,loader_source=str(Path(args.loader_file).resolve()),loader_sha256=digest(args.loader_file),
        config=config,config_sha256=digest(args.config),normalization_source=str(Path(args.normalization).resolve()),
        normalization_sha256=digest(args.normalization),data_audit=audit,
        torch_version=torch.__version__,python_version=sys.version)
    (Path(args.run_dir)/'verification.json').write_text(json.dumps(evidence,indent=2)+'\n')
    print('Verified checkpoint and execution record:',Path(args.run_dir).resolve())

def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--loader-file',required=True,help="Actual Role 1 source file exporting get_loaders")
    p.add_argument('--config',required=True,help='Actual Role 1 loader JSON config')
    p.add_argument('--class-counts',nargs=2,type=int,required=True,metavar=('NORMAL','ABNORMAL'))
    p.add_argument('--normalization',required=True,help='Role 1 training-scaler evidence JSON (mean,std,fit_split,ddof)')
    p.add_argument('--run-dir',default=str(ROOT/'runs/baseline/smoke'))
    p.add_argument('--epochs',type=int,default=1);p.add_argument('--lr',type=float,default=.001)
    p.add_argument('--device',default=None);p.add_argument('--check-only',action='store_true')
    p.add_argument('--protocol',choices=['smoke','fixed-epochs'],default='smoke')
    p.add_argument('--protocol-note',help='File containing the explicit team decision for fixed-epoch training')
    return p

if __name__=='__main__':run(parser().parse_args())
