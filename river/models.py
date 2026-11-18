"""Predicate-ranking, relation, residual, and fusion modules."""
import torch
from torch import nn
from torch.nn import functional as F

from .aitr import AITR


class PredicateRanker(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.aitr = AITR(config).requires_grad_(False).eval()
        d, r = config.aitr_dim, config.relation_dim
        self.aux_dropout, self.topk = config.aux_dropout, config.pair_topk
        self.raw_projection = nn.Sequential(nn.LayerNorm(2*d), nn.Linear(2*d, r), nn.GELU())
        self.token_projection = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, r))
        self.type_embedding = nn.Embedding(10, r)
        self.modality_embedding = nn.Embedding(6, r)
        self.pair_projection = nn.Sequential(nn.Linear(4*r, r), nn.GELU(), nn.LayerNorm(r))
        self.query = nn.Parameter(torch.randn(config.queries, r)*.02)
        self.attention = nn.MultiheadAttention(r, config.attention_heads, dropout=.1, batch_first=True)
        self.fusion = nn.Sequential(nn.Linear(2*r, r), nn.GELU(), nn.LayerNorm(r))
        self.gate = nn.Sequential(nn.Linear(2*r, r), nn.GELU(), nn.Linear(r, 2), nn.Sigmoid())
        self.logit_head = nn.Linear(r, 1)
        self.ranking_head = nn.Linear(r, 1)
        nn.init.zeros_(self.logit_head.weight)
        nn.init.zeros_(self.logit_head.bias)

    def train(self, mode=True):
        super().train(mode)
        self.aitr.eval()
        return self

    def forward(self, batch):
        raw = self.raw_projection(batch['features'])
        tokens, masks, values = [], [], []
        for modality, side in enumerate(('image', 'text', 'joint')):
            v, m = batch[f'aux_{side}'], batch[f'aux_{side}_mask']
            if self.training:
                m = m & (torch.rand(m.shape, device=m.device) >= self.aux_dropout)
            tokens.append(self.token_projection(v) + self.type_embedding.weight[0] + self.modality_embedding.weight[modality])
            masks.append(m)
            values.append(v)
        valid = masks[0][:, :, None] & masks[1][:, None, :]
        scores = F.normalize(values[0], dim=-1) @ F.normalize(values[1], dim=-1).transpose(1, 2)
        scores = scores.masked_fill(~valid, -torch.inf)
        b, ni, nt = scores.shape
        ii = torch.arange(ni, device=scores.device)[None, :, None].expand(b, -1, min(self.topk, nt))
        jj = scores.topk(min(self.topk, nt), dim=2).indices
        ri = scores.topk(min(self.topk, ni), dim=1).indices.transpose(1, 2)
        rj = torch.arange(nt, device=scores.device)[None, :, None].expand_as(ri)
        ii, jj = torch.cat((ii.flatten(1), ri.flatten(1)), 1), torch.cat((jj.flatten(1), rj.flatten(1)), 1)
        bi = torch.arange(b, device=scores.device)[:, None]
        left, right = tokens[0][bi, ii], tokens[1][bi, jj]
        pairs = self.pair_projection(torch.cat((left, right, (left-right).abs(), left*right), -1))
        memory = torch.cat((pairs, *tokens), 1)
        mask = torch.cat((valid[bi, ii, jj], *masks), 1)
        available = mask.any(1)
        safe = mask.clone()
        safe[:, 0] |= ~available
        queries = self.query[None] + raw[:, None]
        selected, _ = self.attention(queries, memory, memory, key_padding_mask=~safe, need_weights=False)
        selected = selected.mean(1) * available[:, None]
        fused = self.fusion(torch.cat((raw, selected), -1)) * available[:, None]
        gate = self.gate(torch.cat((raw, fused), -1)).mean(-1) * available
        logits = self.aitr(batch['features']) + gate*self.logit_head(fused).flatten()
        return logits, self.ranking_head(selected).flatten()


def ranking_loss(scores, batch, margin=.2):
    comparisons = []
    positive_negative = batch['label'].eq(0)[:, None] & batch['label'].eq(1)[None]
    for fixed, changed in (('image_group', 'text_group'), ('text_group', 'image_group')):
        mask = positive_negative & batch[fixed][:, None].eq(batch[fixed][None]) & batch[changed][:, None].ne(batch[changed][None])
        comparisons.append((margin-scores[:, None]+scores[None])[mask].clamp_min(0))
    values = torch.cat(comparisons)
    return values.mean() if len(values) else scores.sum()*0


class RelationEvidenceHead(nn.Module):
    def __init__(self, input_dim, dimension=256, hidden=256, dropout=.1):
        super().__init__()
        self.projection = nn.Sequential(nn.LayerNorm(input_dim), nn.Linear(input_dim, dimension), nn.GELU(), nn.Dropout(dropout))
        self.pair_mlp = nn.Sequential(nn.LayerNorm(4*dimension), nn.Linear(4*dimension, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, 2))
        self.attention = nn.Sequential(nn.Linear(4*dimension, hidden), nn.Tanh(), nn.Linear(hidden, 1))

    def pair_features(self, image, caption):
        image, caption = self.projection(image.float()), self.projection(caption.float())
        a = image[:, None].expand(-1, len(caption), -1)
        b = caption[None].expand(len(image), -1, -1)
        return torch.cat((a, b, (a-b).abs(), a*b), -1).flatten(0, 1)

    def forward_one(self, image, caption):
        features = self.pair_features(image, caption)
        weights = self.attention(features).squeeze(-1).softmax(0)
        logits = (weights[:, None]*self.pair_mlp(features)).sum(0)
        return logits, (weights[:, None]*features).sum(0)

    def forward(self, rows, device):
        return torch.stack([self.forward_one(r['image_hidden'].to(device), r['caption_hidden'].to(device))[0] for r in rows])


class RichResidual(nn.Module):
    def __init__(self, input_dim=1024, dimension=256, dropout=.1):
        super().__init__()
        self.correction = nn.Sequential(nn.LayerNorm(input_dim), nn.Linear(input_dim, dimension), nn.GELU(), nn.Dropout(dropout), nn.Linear(dimension, 2))
        self.gate = nn.Sequential(nn.LayerNorm(input_dim+4), nn.Linear(input_dim+4, dimension), nn.GELU(), nn.Dropout(dropout), nn.Linear(dimension, 1))
        for layer in (self.correction[-1], self.gate[-1]):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, rich, base, head):
        rich, base, head = rich.float(), base.float(), head.float()
        confidence = torch.cat((base.softmax(-1), head.softmax(-1)), -1)
        return base + self.gate(torch.cat((rich, confidence), -1)).sigmoid()*self.correction(rich)


def adaptive_features(left, right):
    def confidence(p):
        p = torch.as_tensor(p, dtype=torch.float32).clamp(1e-6, 1-1e-6)
        return torch.stack((p, (p-.5).abs(), -(p*p.log()+(1-p)*(1-p).log()), torch.logit(p).clamp(-12, 12)), 1)
    a, b = confidence(left), confidence(right)
    return torch.cat((a, b, (a[:, :1]-b[:, :1]).abs(), a[:, :1]*b[:, :1]), 1)


class AdaptiveGate(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(10, 32), nn.GELU(), nn.Linear(32, 1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, features, left, right):
        alpha = self.net(features).squeeze(-1).sigmoid()
        return alpha*left + (1-alpha)*right
