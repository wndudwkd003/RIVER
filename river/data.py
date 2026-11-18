"""One explicit manifest format for NewsCLIPpings and external evaluation."""
from pathlib import Path

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset

from .common import read_jsonl


SIDES = ("image", "text", "joint")


def read_manifest(path):
    path = Path(path).resolve()
    rows = read_jsonl(path)
    seen = set()
    for row in rows:
        if row["id"] in seen:
            raise ValueError(f"Duplicate sample ID: {row['id']}")
        seen.add(row["id"])
        if row["label"] not in (0, 1):
            raise ValueError(f"Expected label 0/1: {row['id']}")
        image = Path(row["image"])
        row["image"] = str(image if image.is_absolute() else path.parent / image)
        for side in SIDES:
            if side not in row["clip_predicates"]:
                raise ValueError(f"Missing CLIP {side} predicates: {row['id']}")
        # An empty list records a completed extraction with unavailable relations.
        for key in ("image_predicates", "caption_predicates", "scene", "objects", "caption"):
            if key not in row:
                raise ValueError(f"Missing {key}: {row['id']}")
        row.setdefault("image_id", row["image"])
        row.setdefault("caption_id", row["caption"])
    return rows


class ClipDataset(Dataset):
    def __init__(self, cache):
        self.cache = cache
        self.rows = cache["rows"]
        self.samples = [{"image": r["image_id"], "text": r["caption_id"], "label": r["label"]} for r in self.rows]
        self.image_groups = {x: i for i, x in enumerate(dict.fromkeys(r["image_id"] for r in self.rows))}
        self.text_groups = {x: i for i, x in enumerate(dict.fromkeys(r["caption_id"] for r in self.rows))}

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        item = {"features": self.cache["features"][index], "label": torch.tensor(row["label"]),
                "image_group": torch.tensor(self.image_groups[row["image_id"]]),
                "text_group": torch.tensor(self.text_groups[row["caption_id"]])}
        for side in SIDES:
            ids = self.cache["predicate_ids"][index][side]
            item[f"aux_{side}"] = self.cache["predicates"][ids]
        return item


def collate_clip(items):
    batch = {key: torch.stack([x[key] for x in items]) for key in ("features", "label", "image_group", "text_group")}
    for side in SIDES:
        key = f"aux_{side}"
        values = [x[key] for x in items]
        lengths = torch.tensor([len(x) for x in values])
        padded = [x if len(x) else x.new_zeros(1, x.shape[-1]) for x in values]
        batch[key] = pad_sequence(padded, batch_first=True)
        batch[key + "_mask"] = torch.arange(batch[key].shape[1])[None] < lengths[:, None]
    return batch


def move(batch, device):
    return {k: v.to(device) for k, v in batch.items()}
