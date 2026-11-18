# RIVER

**Relation-Integrated Vision-Language Ensemble Reasoning** for out-of-context image–caption detection.

An image and a caption can share the same people, objects, and setting while describing different events. RIVER uses predicates to compare actions and roles, then combines a CLIP relation model with a VLM that reads the original image and caption.

![RIVER architecture](fig/architecture.png)

## How it works

**Generate predicates and context.** Qwen describes visible objects, and SAM3 grounds them in the image. Qwen then extracts image predicates with the grounded objects as context. Separate caption and joint passes produce caption predicates and joint predicates. Scene and object descriptions retain the surrounding context.

![Image, caption, and joint predicate extraction](fig/predicate_extraction.png)

**Contextual Predicate Relation Learning (CPRL).** Frozen CLIP encodes the image through its image encoder and the caption and predicate strings through its text encoder. The original image–caption features guide learnable Queries over predicate comparisons. Shared-image and shared-caption REAL/OOC pairs teach the selected relation representation to rank compatible pairs higher. A gated residual updates the AITR prediction.

**Knowledge-Guided Predicate Reasoning (KGPR).** Qwen3-VL-8B-Instruct reads the original image, caption, independent image/caption predicates, and image scene/object descriptions. After LoRA training, its predicate hidden states feed a Relation Head that learns the importance and class evidence of image–caption predicate pairs. The resulting Rich Pair representation refines the Qwen prediction through a gated residual.

**Combine the predictions.** A small Gate uses both probabilities, confidence, and disagreement to choose a fusion weight for each sample. RIVER trains on NewsCLIPpings and evaluates on NewsCLIPpings test, VERITE, and 5Pils-OOC.

## Findings

Paper results are accuracy (%) as mean ± standard deviation over seven seeds: 2345, 2026, 9876, 4567, 123789, 13579, and 101010.

| Method | NewsCLIPpings | VERITE True/OOC |
|---|---:|---:|
| AITR + Pred. | 84.03 ± 0.31 | 73.22 ± 0.76 |
| CPRL | 84.38 ± 0.29 | 73.65 ± 0.56 |
| Qwen + Pred. | 84.87 ± 0.21 | 77.50 ± 0.67 |
| KGPR | 84.91 ± 0.27 | 77.66 ± 0.77 |
| CLIP-FT + Qwen (Fixed) | 87.11 ± 0.30 | 78.02 ± 1.12 |
| CLIP-FT + Qwen (Gate) | 87.21 ± 0.33 | 78.28 ± 0.87 |
| CPRL + KGPR (Fixed) | 87.99 ± 0.44 | 78.22 ± 1.32 |
| **RIVER** | **88.17 ± 0.35** | **79.06 ± 1.57** |

CPRL learns which predicate comparisons distinguish compatible image–caption pairs, improving over AITR + Pred. by 0.35 points on NewsCLIPpings.
RIVER combines these relational predictions with contextualized VLM reasoning and exceeds fixed and gated CLIP-FT + Qwen by 1.07 and 0.97 points.
Sample-wise fusion improves the CPRL–KGPR mean over fixed fusion by 0.19 points on NewsCLIPpings and 0.84 on VERITE.

## Setup

Use Python 3.10+ and a CUDA-enabled PyTorch installation.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test,analysis]'
```

## Prepare data

Create JSONL manifests containing image paths, captions, labels, predicates, and context. The [data guide](docs/DATASETS.md) describes the format, and [predicate generation](docs/PREDICATES.md) explains the preprocessing flow.

For an existing checkout with prepared data:

```bash
python -m river prepare --project-root /path/to/original/ooc-detection \
  --output data/manifests
python -m river check --config configs/default.json
```

## Train

```bash
python -u -m river run --config configs/default.json \
  --seeds 2345 2026 9876 4567 123789 13579 101010 \
  --device cuda:0 --num-workers 8
```

Seeds and stages run sequentially. Repeating the command resumes the run and reuses completed stages. Qwen LoRA trains for three epochs, with validation Macro-F1 tracking checkpoint performance.

Existing weights can be supplied through a local config based on [reuse.example.json](configs/reuse.example.json):

```bash
python -u -m river run --config configs/default.json \
  --reuse configs/local-reuse.json --seeds 42 \
  --device cuda:0 --num-workers 8
```

## Evaluate

```bash
python -u -m river evaluate --config configs/default.json \
  --checkpoint outputs/seed_42/<identity> \
  --datasets test verite fivepils --device cuda:0 --num-workers 8
```

The completed run supplies the checkpoint path. Additional datasets use the same manifest format and a new entry in the local config. Generated weights, caches, and evaluation outputs stay in the local directories covered by `.gitignore`.

## Statistical comparisons

Use local per-seed accuracies or saved predictions to run the paper's paired t-tests, Holm correction, and paired bootstrap intervals:

```bash
python -m river statistics --scores outputs/news_accuracy.csv \
  --seeds 2345 2026 9876 4567 123789 13579 101010 \
  --output outputs/statistics --plot
```

The [statistics guide](docs/STATISTICS.md) describes input columns and prediction mappings. Seven-seed bootstrap intervals use the exact resampling distribution. The command also creates the forest plot used to summarize the comparisons. Runs save both branch probabilities alongside the final prediction for local analysis.

[Implementation notes](docs/METHOD.md) · [Attribution](docs/THIRD_PARTY_NOTICES.md)
