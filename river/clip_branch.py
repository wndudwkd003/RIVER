"""Frozen OpenAI CLIP features and Predicate Relation Query Ranking."""
from pathlib import Path
from types import SimpleNamespace

from PIL import Image
import torch
from torch.nn import functional as F
from tqdm import tqdm

from .aitr import AITR
from .common import digest, file_identity, file_lock, load_torch, release_cuda, save_json, save_torch, seed_everything
from .data import ClipDataset, collate_clip, move
from .models import PredicateRanker, ranking_loss
from .sampling import PredicateRankingBatchSampler
from .training import fit, import_weights, predictions


def cache_features(rows, directory, settings, device):
    identity = digest({'rows': rows, 'images': [file_identity(r['image']) for r in rows], 'settings': settings})
    path = Path(directory)/f'{identity}.pt'
    with file_lock(path.with_suffix('.lock')):
        return _cache_features(rows,path,settings,device,identity)


@torch.inference_mode()
def _cache_features(rows, path, settings, device, identity):
    import open_clip
    if path.exists():
        return path
    model, _, processor = open_clip.create_model_and_transforms('ViT-L-14', pretrained='openai', cache_dir=settings['weights_cache'])
    model = model.to(device).float().eval().requires_grad_(False)
    tokenizer = open_clip.get_tokenizer('ViT-L-14')
    features = []
    for start in tqdm(range(0, len(rows), settings['extract_batch_size']), desc='Frozen CLIP image/caption'):
        batch = rows[start:start+settings['extract_batch_size']]
        images = []
        for row in batch:
            with Image.open(row['image']) as source:
                image = source.convert('RGB')
                w, h = image.size
                size = (400, max(1, int(h*400/w))) if w > h else (max(1, int(w*400/h)), 400)
                images.append(processor(image.resize(size)))
        image_vectors = model.encode_image(torch.stack(images).to(device)).float()
        text_vectors = model.encode_text(tokenizer([r['caption'] for r in batch]).to(device)).float()
        features.append(torch.cat((image_vectors, text_vectors), -1).cpu())
    lines = list(dict.fromkeys(f'predicate: {p}' for r in rows for side in ('image','text','joint') for p in r['clip_predicates'][side]))
    index = {value: i for i, value in enumerate(lines)}
    vectors = [model.encode_text(tokenizer(lines[i:i+settings['text_batch_size']]).to(device)).float().cpu()
               for i in tqdm(range(0, len(lines), settings['text_batch_size']), desc='Frozen CLIP predicate text')]
    ids = [{side: [index[f'predicate: {p}'] for p in row['clip_predicates'][side]] for side in ('image','text','joint')} for row in rows]
    save_torch(path, {'rows': rows, 'features': torch.cat(features), 'predicates': torch.cat(vectors) if vectors else torch.empty(0,768),
                      'predicate_ids': ids, 'identity': identity})
    del model
    release_cuda()
    return path


def raw_step(model, batch, device):
    batch = move(collate_clip(batch), device)
    logits = model(batch['features'])
    return F.binary_cross_entropy_with_logits(logits, batch['label'].float()), logits, batch['label']


def query_step(model, batch, device):
    batch = move(collate_clip(batch), device)
    logits, score = model(batch)
    loss = F.binary_cross_entropy_with_logits(logits, batch['label'].float())
    if model.training:
        loss = loss + .2*ranking_loss(score, batch)
    return loss, logits, batch['label']


def train_branch(caches, output, settings, seed, device, reuse=None):
    output = Path(output)
    config = SimpleNamespace(**settings['architecture'])
    identity = digest({'cache': {s:str(p) for s,p in caches.items()}, 'settings': settings, 'seed': seed, 'reuse': reuse})
    if reuse and reuse.get('query'):
        seed_everything(seed)
        model = PredicateRanker(config)
        model = import_weights(model, reuse['query'], seed)
        save_torch(output/'query/best.pt', {'model': model.state_dict(), 'seed': seed, 'identity': identity})
        save_json(output/'query/complete.json', {'identity': identity, 'done': True, 'source': file_identity(reuse['query'])})
    else:
        train, val = (ClipDataset(load_torch(caches[s])) for s in ('train','val'))
        seed_everything(seed)
        baseline = AITR(config)
        if reuse and reuse.get('aitr'):
            baseline = import_weights(baseline, reuse['aitr'], seed)
        else:
            baseline = fit(baseline, train, val, raw_step, output/'aitr', settings['baseline'], seed, device, identity)
        seed_everything(seed)
        model = PredicateRanker(config)
        model.aitr.load_state_dict(baseline.state_dict())
        del baseline
        sampler = PredicateRankingBatchSampler(train.samples, settings['query']['batch_size'], True, seed, all_pairs=True)
        model = fit(model, train, val, query_step, output/'query', settings['query'], seed, device, identity,
                    sampler=sampler, epoch_zero=True)
        del train, val
    model.to(device).eval()
    result = {}
    for split, cache in caches.items():
        if split == 'train':
            continue
        data = ClipDataset(load_torch(cache))
        result[split] = predictions(model, data, query_step, device, settings['query']['batch_size'])[0]
    del model
    release_cuda()
    return result
