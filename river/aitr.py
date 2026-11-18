"""AITR backbone adapted from Papadopoulos et al., Apache-2.0; see THIRD_PARTY_NOTICES.md."""
import torch
from torch import nn
from torch.nn import functional as F


class AITR(nn.Module):
    def __init__(self, config):
        # The upstream AITR constructs its similarity module before CLS/layers
        # and its classifier last. Keep that RNG order for seed comparisons.
        nn.Module.__init__(self)
        dimension = config.aitr_dim
        self.feature_sizes = (dimension, dimension)
        self.similarity = nn.Sequential(nn.Linear(1, dimension), nn.GELU())
        self.cls = nn.Parameter(torch.randn(dimension))
        self.layers = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=dimension, nhead=heads, dim_feedforward=config.aitr_ffn_dim,
                dropout=config.aitr_dropout, activation="gelu", batch_first=True, norm_first=True,
            ) for heads in config.aitr_heads
        ])
        self.query = nn.Linear(dimension, dimension)
        self.key = nn.Linear(dimension, dimension)
        self.value = nn.Linear(dimension, dimension)
        self.classifier = nn.Sequential(nn.Linear(dimension, dimension), nn.GELU(), nn.Linear(dimension, 1))

    def forward(self, features):
        image, text = features.split(self.feature_sizes, dim=-1)
        # combine_features() in the upstream source uses this exact order.
        tokens = torch.stack((image, text, image + text, image * text, image - text), dim=1)
        state = torch.cat((self.cls.expand(len(features), 1, -1), tokens,
                           self.similarity_features(image, text).unsqueeze(1)), dim=1)
        intermediate = []
        for layer in self.layers:
            state = layer(state)
            intermediate.append(state[:, 0])
        cls_states = torch.stack(intermediate, dim=1)
        query, key, value = self.query(cls_states), self.key(cls_states), self.value(cls_states)
        attention = (query @ key.transpose(-2, -1) / query.shape[-1] ** 0.5).softmax(dim=-1)
        return self.classifier((attention @ value).mean(dim=1)).flatten()

    def similarity_features(self, image, text):
        return self.similarity(F.cosine_similarity(image, text, dim=-1).unsqueeze(-1))
