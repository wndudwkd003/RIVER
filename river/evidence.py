"""Frozen Qwen -> predicate-pair Evidence Head -> frozen Rich Pair -> residual."""
from pathlib import Path

import torch
from torch.nn import functional as F

from .common import digest, file_identity, load_torch, release_cuda, save_torch, seed_everything
from .models import RelationEvidenceHead, RichResidual
from .qwen import read_cache
from .training import fit, import_weights, predictions


def evidence_step(model, rows, device):
    labels = torch.tensor([r['label'] for r in rows], device=device)
    logits = model(rows, device)
    return F.cross_entropy(logits, labels), logits, labels


def residual_step(model, rows, device):
    labels = torch.tensor([r['label'] for r in rows], device=device)
    tensors = [torch.stack([r[k] for r in rows]).to(device) for k in ('rich','base_logits','head_logits')]
    logits = model(*tensors)
    return F.cross_entropy(logits, labels), logits, labels


@torch.inference_mode()
def rich_rows(head, rows, device):
    head.eval()
    output = []
    for row in rows:
        logits, rich = head.forward_one(row['image_hidden'].to(device), row['caption_hidden'].to(device))
        output.append({'id':row['id'], 'label':row['label'], 'rich':rich.to(torch.bfloat16).cpu(),
                       'base_logits':row['base_logits'], 'head_logits':logits.float().cpu()})
    return output


def train_heads(caches, output, settings, seed, device, reuse=None):
    output = Path(output)
    reused_heads = reuse and reuse.get('evidence') and reuse.get('residual')
    data = {split:read_cache(caches[split]) for split in (('val',) if reused_heads else ('train','val'))}
    seed_everything(seed)
    head = RelationEvidenceHead(data['val'][0]['image_hidden'].shape[-1], settings['dimension'])
    identity = digest({'cache':{k:str(v) for k,v in caches.items()},'settings':settings,'seed':seed})
    if reuse and reuse.get('evidence'):
        head = import_weights(head, reuse['evidence'], seed).to(device).eval()
        save_torch(output/'evidence/best.pt', {'model':head.state_dict(),'seed':seed})
    else:
        head = fit(head, data['train'], data['val'], evidence_step, output/'evidence', settings['evidence'], seed, device, identity)
    del data
    rich = {}
    upstream = digest(file_identity(output/'evidence/best.pt'))
    for split, cache in caches.items():
        if split=='train' and reuse and reuse.get('residual'):
            continue
        path = output/'rich_cache'/upstream/(split+'.pt')
        if not path.exists():
            save_torch(path, rich_rows(head, read_cache(cache), device))
        rich[split] = path
    seed_everything(seed)
    residual = RichResidual(4*settings['dimension'])
    if reuse and reuse.get('residual'):
        residual = import_weights(residual, reuse['residual'], seed).to(device).eval()
        save_torch(output/'residual/best.pt', {'model':residual.state_dict(),'seed':seed})
    else:
        residual = fit(residual, load_torch(rich['train']), load_torch(rich['val']), residual_step, output/'residual',
                       settings['residual'], seed, device, digest([identity,upstream]))
    result = {split:predictions(residual, load_torch(path), residual_step, device, settings['residual']['batch_size'])[0]
              for split,path in rich.items() if split != 'train'}
    del head, residual
    release_cuda()
    return result


def evaluate_heads(caches, checkpoint, settings, device):
    checkpoint = Path(checkpoint)
    first = read_cache(next(iter(caches.values())))
    head = RelationEvidenceHead(first[0]['image_hidden'].shape[-1], settings['dimension']).to(device)
    head.load_state_dict(load_torch(checkpoint/'evidence/best.pt')['model'])
    head.eval()
    del first
    residual = RichResidual(4*settings['dimension']).to(device)
    residual.load_state_dict(load_torch(checkpoint/'residual/best.pt')['model'])
    result = {split:predictions(residual, rich_rows(head,read_cache(path),device), residual_step,
                               device,settings['residual']['batch_size'])[0] for split,path in caches.items()}
    del head,residual
    release_cuda()
    return result
