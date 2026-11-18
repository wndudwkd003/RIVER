# Statistical comparisons

`river statistics` compares NewsCLIPpings test accuracies over matched training seeds. It uses two-sided paired t-tests and applies Holm correction to these four comparisons together:

| Proposed method ID | Baseline method ID | Comparison |
|---|---|---|
| `cprl` | `aux_predicate` | CPRL vs AITR + Pred. |
| `kgpr` | `stage1` | KGPR vs Qwen + Pred. |
| `river` | `simple_fusion` | RIVER vs CLIP-FT + Qwen, fixed fusion |
| `river` | `full_clip_raw_gate` | RIVER vs CLIP-FT + Qwen, gated fusion |

Optional `aitr_raw_gate` scores add a separate RIVER vs AITR + Qwen comparison with an unadjusted p-value. `stage1` includes predicates and scene/object descriptions. `simple_fusion` uses the validation-selected fixed weight of the predicate-free CLIP-FT + Raw Qwen ensemble. Each seed identifies the corresponding independently trained models and fusion module.

## Per-seed scores

Create a local CSV with columns `method,seed,accuracy,samples`. Accuracy is the unrounded per-seed percentage; `samples` is optional and specifies the evaluated pair count. Add a row for every method and seed in the four comparisons. A JSON list with the same keys also works. An optional `scope` field selects rows with `test`, allowing a local score file to contain other evaluation scopes.

```bash
python -m river statistics --scores outputs/news_accuracy.csv \
  --seeds 2345 2026 9876 4567 123789 13579 101010 \
  --output outputs/statistics --plot
```

All four comparisons, mean accuracies, and sample standard deviations use the same matched seed set. The input reader checks method IDs, seed coverage, and sample counts.

## Saved predictions

Alternatively, create a local CSV with columns `method,seed,path,probability_column`. Each path points to a JSONL containing `id`, `label`, and an OOC probability. Relative paths resolve from the CSV directory. The default probability column is `ooc_probability`; RIVER evaluations also provide `cprl_probability` and `kgpr_probability`, so a single prediction file can supply three methods through separate mapping rows.

```bash
python -m river statistics --predictions outputs/news_prediction_paths.csv \
  --seeds 2345 2026 9876 4567 123789 13579 101010 \
  --output outputs/statistics --plot
```

The loader checks that sample IDs and labels match across inputs and computes accuracy with OOC probability greater than 0.5. Baseline predictions enter through the same mapping format.

## Confidence intervals and output

Bootstrap intervals resample matched seeds and summarize the mean accuracy difference in percentage points. They are individual 95% percentile intervals. With seven seeds, the implementation enumerates the exact distribution of all ordered resamples using multinomial weights. Larger seed sets switch to a reproducible Monte Carlo bootstrap when the count-vector enumeration exceeds 100,000 entries; `--bootstrap-resamples` and `--random-seed` control it.

The local output directory contains `statistics.json`, `comparisons.csv`, and, with `--plot`, PDF/PNG/SVG forest plots. Holm-adjusted paired t-test p-values and bootstrap intervals are stored separately. Plotting requires `pip install -e '.[analysis]'`. Generated scores, predictions, and reports stay in the ignored `outputs/` directory.
