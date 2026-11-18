"""Sequential training, checkpoint reuse, and evaluation for each seed."""
import json
from pathlib import Path
from types import SimpleNamespace

from .common import digest, file_identity, file_lock, load_torch, release_cuda, save_json, write_jsonl
from .data import ClipDataset, read_manifest
from .clip_branch import cache_features, query_step, train_branch
from .evidence import evaluate_heads, train_heads
from .fusion import combine, train_gate
from .metrics import evaluate_rows
from .models import AdaptiveGate, PredicateRanker
from .qwen import cache_hidden, train_stage1
from .training import predictions


def read_config(path):
    config = json.loads(Path(path).read_text())
    # All paths are relative to the command's working directory, documented in README.
    config['manifests'] = {k:str(Path(v).resolve()) for k,v in config['manifests'].items()}
    return config


def reuse_identity(reuse):
    result = {}
    for name,value in reuse.items():
        path = Path(value)
        result[name] = [file_identity(p) for p in sorted(path.glob('*')) if p.is_file()] if path.is_dir() else file_identity(path)
    return result


def checkpoint_for(config, seed, reuse, data):
    identity = digest({'schema':'river-full-v1','config':{k:v for k,v in config.items() if k!='reuse'},'seed':seed,
                       'manifests':[file_identity(p) for p in config['manifests'].values()],
                       'images':[file_identity(p) for p in sorted({r['image'] for rows in data.values() for r in rows})],
                       'reuse':reuse_identity(reuse)})
    return Path(config['output'])/f'seed_{seed}'/identity


def input_data(config, splits=None):
    return {name:read_manifest(path) for name,path in config['manifests'].items() if splits is None or name in splits}


def clip_caches(config, data, device):
    return {name:cache_features(rows,Path(config['cache'])/'clip',config['clip'],device) for name,rows in data.items()}


def hidden_caches(config, data, run, adapter, device, workers):
    identity = digest({'adapter':[file_identity(p) for p in sorted(Path(adapter).glob('*')) if p.is_file()],
                       'settings':config['qwen'],'data':data,
                       'images':[file_identity(p) for p in sorted({r['image'] for rows in data.values() for r in rows})]})
    return cache_hidden(data,run/'hidden'/identity,config['qwen'],adapter,device,workers,identity)


def reused_adapter(reuse, seed):
    adapter = Path(reuse['qwen_adapter']).resolve()
    policy = json.loads((adapter.parent/'config.json').read_text())
    if (int(policy['seed']) != seed or int(policy['epochs']) != 3 or
        policy.get('mode','relation_reasoning') != 'relation_reasoning' or
        not policy.get('no_early_stopping',policy.get('early_stopping') is False)):
        raise ValueError('Reused Qwen must be the same seed, three epochs, and no early stopping')
    if not (adapter/'adapter_config.json').exists():
        raise FileNotFoundError(adapter/'adapter_config.json')
    return adapter


def save_predictions(data, left, right, gate, directory, device):
    directory = Path(directory)
    metrics = {}
    for split, rows in data.items():
        if split in ('train','val'):
            continue
        probability = combine(gate,left[split],right[split],device)
        records = [{'id':r['id'],'label':r['label'],'ooc_probability':p,'prediction':int(p>.5),
                    'cprl_probability':c,'kgpr_probability':v}
                   for r,p,c,v in zip(rows,probability,left[split],right[split])]
        write_jsonl(directory/f'{split}.jsonl',records)
        metrics[split] = evaluate_rows(rows,probability)
        metrics[split]['branches'] = {name:evaluate_rows(rows,values) for name,values in
                                      (('cprl',left[split]),('kgpr',right[split]))}
        print(f'{split}: {metrics[split]}',flush=True)
    save_json(directory/'metrics.json',metrics)
    return metrics


def run_seed(config, seed, device, workers):
    data = input_data(config)
    run = checkpoint_for(config,seed,config.get('reuse',{}).get(str(seed),{}),data)
    with file_lock(run/'.lock'):
        return _run_seed(config,seed,device,workers,data,run)


def _run_seed(config, seed, device, workers, data, run):
    reuse = config.get('reuse',{}).get(str(seed),{})
    if reuse.get('residual') and not reuse.get('evidence'):
        raise ValueError('A reused Rich Residual needs its matching Evidence Head')
    if (run/'complete.json').exists() and all((run/p).exists() for p in ('query/best.pt','evidence/best.pt','residual/best.pt','gate/best.pt','evaluation/metrics.json')):
        print(f'REUSE completed seed {seed}: {run}',flush=True)
        return run
    run.mkdir(parents=True,exist_ok=True)
    save_json(run/'config.json',config)
    state = {'seed':seed,'stages':{},'run':str(run.resolve())}
    def stage(name, action):
        state['current'] = name
        save_json(run/'progress.json',state)
        print(f'SEED {seed}: {name}',flush=True)
        result = action()
        state['stages'][name] = 'completed'
        save_json(run/'progress.json',state)
        return result
    clip_data = {k:v for k,v in data.items() if k!='train' or not reuse.get('query')}
    caches = stage('frozen_clip_features',lambda:clip_caches(config,clip_data,device))
    left = stage('predicate_relation_query_ranking',lambda:train_branch(caches,run,config['clip'],seed,device,reuse))
    adapter = stage('qwen_three_epochs',lambda:reused_adapter(reuse,seed) if reuse.get('qwen_adapter') else
                    train_stage1(data,run/'qwen_stage1',config['qwen'],seed,device,workers,digest([config['qwen'],seed,data['train'],data['val']])))
    # Reference the existing adapter by its source path.
    adapter = Path(adapter).resolve()
    adapter_path = str(adapter.relative_to(run.resolve())) if run.resolve() in adapter.parents else str(adapter)
    save_json(run/'adapter.json',{'path':adapter_path})
    hidden_data = {k:v for k,v in data.items() if k!='train' or not (reuse.get('evidence') and reuse.get('residual'))}
    hidden = stage('frozen_predicate_hidden',lambda:hidden_caches(config,hidden_data,run,adapter,device,workers))
    right = stage('predicate_evidence_and_rich_residual',lambda:train_heads(hidden,run,config['heads'],seed,device,reuse))
    gate = stage('sample_wise_gate',lambda:train_gate(left['val'],right['val'],data['val'],run/'gate',config['gate'],seed,device,reuse))
    stage('test_and_external_evaluation',lambda:save_predictions(data,left,right,gate,run/'evaluation',device))
    save_json(run/'complete.json',{'done':True,'seed':seed,'method':'query_ranking_predicate_rich/cq_adaptive'})
    save_json(run.parent/'latest.json',{'path':str(run.resolve())})
    release_cuda()
    return run


def evaluate(config, checkpoint, splits, device, workers):
    run = Path(checkpoint)
    trained = json.loads((run/'config.json').read_text())
    # Restore the trained architecture and Qwen settings for the evaluation data.
    data = input_data(config,splits)
    missing = set(splits)-set(data)
    if missing:
        raise ValueError(f'No manifests for: {sorted(missing)}')
    caches = clip_caches(trained,data,device)
    model = PredicateRanker(SimpleNamespace(**trained['clip']['architecture'])).to(device)
    model.load_state_dict(load_torch(run/'query/best.pt')['model'])
    left = {s:predictions(model,ClipDataset(load_torch(p)),query_step,device,trained['clip']['query']['batch_size'])[0] for s,p in caches.items()}
    del model
    release_cuda()
    adapter = Path(json.loads((run/'adapter.json').read_text())['path'])
    if not adapter.is_absolute():
        adapter = run/adapter
    hidden = hidden_caches(trained,data,run,adapter,device,workers)
    right = evaluate_heads(hidden,run,trained['heads'],device)
    gate = AdaptiveGate().to(device)
    gate.load_state_dict(load_torch(run/'gate/best.pt')['model'])
    # Apply the saved fusion Gate to the two branch predictions.
    identity = digest([file_identity(config['manifests'][s]) for s in splits])
    return save_predictions(data,left,right,gate,run/'external_evaluation'/identity,device)
