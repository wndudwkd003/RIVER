"""Fit the sample-wise probability Gate on grouped News validation."""
import random

import numpy as np
import torch
from torch.nn import functional as F

from .common import digest, save_json, seed_everything
from .models import AdaptiveGate, adaptive_features
from .training import fit


def gate_rows(left, right, rows):
    features = adaptive_features(left,right)
    return [{'features':features[i], 'left':left[i], 'right':right[i], 'label':r['label']} for i,r in enumerate(rows)]


def gate_step(model, rows, device):
    features = torch.stack([r['features'] for r in rows]).to(device)
    left, right, label = [torch.tensor([r[k] for r in rows], device=device, dtype=torch.float32) for k in ('left','right','label')]
    p = model(features,left,right).clamp(1e-6,1-1e-6)
    return F.binary_cross_entropy(p,label), torch.logit(p), label.long()


def train_gate(left, right, rows, output, settings, seed, device, reuse=None):
    seed_everything(seed)
    model = AdaptiveGate()
    fitting, selection = shared_source_split(rows,seed)
    if not len(fitting) or not len(selection):
        raise ValueError('Gate fitting needs at least two disconnected image/caption groups in News validation')
    examples = gate_rows(left,right,rows)
    save_json(output/'split.json',{'fit_ids':[rows[i]['id'] for i in fitting], 'selection_ids':[rows[i]['id'] for i in selection]})
    identity = digest({'left':left,'right':right,'rows':rows,'settings':settings,'seed':seed})
    return fit(model,[examples[i] for i in fitting],[examples[i] for i in selection],gate_step,output,settings,seed,device,identity)


@torch.inference_mode()
def combine(model, left, right, device):
    model.eval()
    return model(adaptive_features(left,right).to(device),torch.tensor(left,device=device),torch.tensor(right,device=device)).cpu().tolist()


def shared_source_split(rows, seed=42, fraction=.7):
    """Connected image/caption groups remain on the same side of meta fitting."""
    parent = list(range(len(rows)))
    def find(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index
    seen = {}
    for index, row in enumerate(rows):
        keys = [(kind, str(row[field])) for kind, field in
                (("image", "image_id"), ("image", "image"), ("text", "caption_id"),
                 ("text", "text"), ("group", "source_group")) if row.get(field) is not None]
        for key in keys:
            if key in seen:
                parent[find(index)] = find(seen[key])
            seen[key] = index
    groups = {}
    for index in range(len(rows)):
        groups.setdefault(find(index), []).append(index)
    ordered = list(groups.values()); random.Random(seed).shuffle(ordered)
    fit, selection = [], []
    target = round(len(rows) * fraction)
    for group in ordered:
        (fit if len(fit) < target and len(groups) > 1 else selection).extend(group)
    if not selection:
        selection = fit[-len(ordered[-1]):]; fit = fit[:-len(ordered[-1])]
    return np.array(sorted(fit), dtype=np.int64), np.array(sorted(selection), dtype=np.int64)
