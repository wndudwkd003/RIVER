"""Epoch-resumable training shared by the small modules of the full method."""
import math
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .common import load_torch, save_json, save_torch, seed_everything
from .metrics import binary_metrics


def schedule(optimizer, steps, warmup=.05):
    warm = math.ceil(steps*warmup)
    def factor(step):
        if step < warm:
            return step/max(1, warm)
        return .5*(1+math.cos(math.pi*min(1., (step-warm)/max(1, steps-warm))))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


@torch.inference_mode()
def predictions(model, rows, step, device, batch_size):
    model.eval()
    probabilities, labels = [], []
    loader = DataLoader(rows, batch_size=batch_size, collate_fn=list)
    for batch in loader:
        _, logits, target = step(model, batch, device)
        p = logits.sigmoid() if logits.ndim == 1 else logits.softmax(-1)[:, 1]
        probabilities.extend(p.cpu().tolist())
        labels.extend(target.cpu().tolist())
    return probabilities, binary_metrics(labels, probabilities)


def fit(model, train, validation, step, output, policy, seed, device, identity, *, sampler=None, epoch_zero=False):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    complete, last = output/'complete.json', output/'last.pt'
    model = model.to(device)
    if complete.exists() and (output/'best.pt').exists():
        import json
        if json.loads(complete.read_text())['identity'] == identity:
            model.load_state_dict(load_torch(output/'best.pt')['model'])
            return model.eval()
    seed_everything(seed)
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=policy['learning_rate'], weight_decay=policy['weight_decay'])
    generator = torch.Generator().manual_seed(seed)
    loader = (DataLoader(train, batch_sampler=sampler, collate_fn=list) if sampler is not None else
              DataLoader(train, batch_size=policy['batch_size'], shuffle=True, generator=generator, collate_fn=list))
    scheduler = schedule(optimizer, len(loader)*policy['epochs'], policy.get('warmup_ratio', .05)) if policy.get('schedule') == 'cosine' else None
    start, stale, best, history = 1, 0, -1., []
    criterion = policy.get('selection', 'macro_f1')
    if last.exists():
        state = load_torch(last)
        if state['identity'] != identity:
            raise ValueError(f'Checkpoint settings or upstream inputs changed: {output}')
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        if scheduler:
            scheduler.load_state_dict(state['scheduler'])
        start, stale, best, history = state['epoch']+1, state['stale'], state['best'], state['history']
        random.setstate(state['python_rng'])
        np.random.set_state(state['numpy_rng'])
        torch.set_rng_state(state['torch_rng'])
        generator.set_state(state['loader_rng'])
        if device.startswith('cuda'):
            torch.cuda.set_rng_state_all(state['cuda_rng'])
        if sampler is not None:
            sampler.epoch = state['epoch']
    elif epoch_zero:
        _, metric = predictions(model, validation, step, device, policy['batch_size'])
        best = metric[criterion]
        save_torch(output/'best.pt', {'model': model.state_dict(), 'epoch': 0, 'identity': identity, 'seed': seed})
    for epoch in range(start, policy['epochs']+1):
        if stale >= policy['patience']:
            break
        model.train()
        total, count = 0., 0
        for batch in loader:
            optimizer.zero_grad(set_to_none=True)
            loss, _, _ = step(model, batch, device)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            if scheduler:
                scheduler.step()
            total += loss.item()*len(batch)
            count += len(batch)
        _, metric = predictions(model, validation, step, device, policy['batch_size'])
        improved = metric[criterion] > best
        best, stale = (metric[criterion], 0) if improved else (best, stale+1)
        history.append({'epoch': epoch, 'train_loss': total/count, 'validation': metric})
        print(f'{output.name} epoch {epoch}: {metric}', flush=True)
        state = {'model': model.state_dict(), 'epoch': epoch, 'identity': identity, 'seed': seed}
        if improved:
            save_torch(output/'best.pt', state)
        save_torch(last, {**state, 'optimizer': optimizer.state_dict(), 'scheduler': scheduler.state_dict() if scheduler else None,
                         'best': best, 'stale': stale, 'history': history, 'python_rng': random.getstate(),
                         'numpy_rng': np.random.get_state(), 'torch_rng': torch.get_rng_state(),
                         'loader_rng': generator.get_state(), 'cuda_rng': torch.cuda.get_rng_state_all() if device.startswith('cuda') else []})
        save_json(output/'history.json', history)
    model.load_state_dict(load_torch(output/'best.pt')['model'])
    save_json(complete, {'identity': identity, 'done': True, 'seed': seed})
    return model.eval()


def import_weights(model, path, seed):
    saved = load_torch(path)
    config = saved.get('config', {})
    source_seed = saved.get('seed', config.get('seed',saved.get('metadata',{}).get('seed')))
    if source_seed is None or int(source_seed) != seed:
        raise ValueError('A reused checkpoint must record the requested seed')
    weights = saved.get('model', saved.get('state_dict', saved))
    required = model.state_dict()
    # Import the named tensors required by this module.
    selected = {key: weights[key] for key in required}
    model.load_state_dict(selected, strict=True)
    return model
