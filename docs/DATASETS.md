# Data inputs

Training uses NewsCLIPpings train/validation. Evaluation covers News test, VERITE, and the available-image 5Pils-OOC subset. Obtain images and annotations from each dataset’s release, then prepare predicates using the [generation flow](PREDICATES.md).

## Manifest format

Each JSONL row represents one image–caption pair. Labels are `0` for REAL/consistent and `1` for OOC/misleading. Relative image paths resolve from the manifest directory.

```json
{
  "id": "example-1",
  "image": "/path/to/image.jpg",
  "caption": "A patient carries a hospital worker.",
  "label": 1,
  "image_id": "image-1",
  "caption_id": "caption-1",
  "clip_predicates": {
    "image": ["carries(staff, patient)"],
    "text": ["carries(patient, staff)"],
    "joint": ["wears(staff, protective_clothing)"]
  },
  "image_predicates": ["carries(staff, patient)"],
  "caption_predicates": ["carries(patient, staff)"],
  "scene": "A hospital worker assists a patient.",
  "objects": ["staff: a hospital worker", "patient: a person receiving help"]
}
```

The example illustrates the schema. Source image/caption IDs identify shared inputs for ranking and validation grouping. Each sample has a unique `id`. Empty predicate lists represent completed extraction with unavailable relations.

## Existing-project inputs

`river prepare --project-root /path/to/project --output data/manifests` reads these locations:

| Dataset | Annotations | Prepared extractions |
|---|---|---|
| NewsCLIPpings | `data/sol_data/samples.jsonl`, `data/news_clippings/data/merged_balanced/` | `data/scene_logic/`, `data/sen/predicate_cross_attention/full_grounded_sequences/`, `data/sen/graph_ooc/scene_summaries_strict/` |
| VERITE | `data/verite/VERITE.csv` | `data/scene_logic/verite/` |
| 5Pils-OOC | `data/5pils_ooc/test_available.json` | `data/scene_logic/5pils_ooc/` |

Existing semantic input caches under `data/muse_aitr/semantic_auxiliary/` are also supported. Images remain at their referenced paths.

## Evaluation

NewsCLIPpings uses 71,072 train, 7,024 validation, and 7,264 test pairs. VERITE includes 1,001 pairs, with separate True/OOC (663) and True/Miscaptioned (676) reports. Set its `category` field to `true`, `out-of-context`, or `miscaptioned`. The available-image 5Pils list contains 1,240 pairs.

For another dataset, add its manifest path to the config and pass its key to `river evaluate --datasets`. Evaluation restores the saved models and fusion Gate.
