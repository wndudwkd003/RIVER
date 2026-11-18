# Implementation notes

RIVER trains its components in sequence, keeping each seed’s upstream models together.

| Component | Inputs | Training role |
|---|---|---|
| CPRL: Predicate Relation Query Ranking | CLIP image/caption features and image, caption, joint predicates | Learn useful predicate comparisons and refine a frozen AITR |
| Stage 1 Qwen | Original image/caption, independent predicates, image scene/object descriptions | Adapt language q/v projections with LoRA over three epochs |
| Predicate Relation Evidence Head | Frozen Qwen states for complete image/caption predicate spans | Learn pair importance and REAL/OOC evidence |
| Rich Pair Residual | Importance-weighted predicate pairs and Qwen logits | Refine the VLM prediction |
| Sample-wise Gate | Both branch probabilities and their confidence/disagreement features | Learn the final fusion weight |

The CLIP relation memory contains image–caption predicate comparisons and individual image, caption, and joint predicate tokens. Cross-attention aggregates this memory into a selected relation representation. Shared-source ranking supervises its pair-level compatibility score; the classification loss trains its contribution to the final CLIP prediction.

The Evidence Head compares all valid image/caption predicate pairs. Sample labels supervise the importance-weighted evidence. The Rich Pair Residual uses the same learned importance to summarize pair features and update Qwen logits.

The Query uses two learned queries and bidirectional top-2 predicate matches. The shared-source ranking margin is 0.2 and its loss weight is 0.2. Predicate inputs retain semantic names and argument order; unary attributes and binary relations both enter the memory.

The final Gate uses a group-wise 70/30 split of News validation for fitting and validation. Connected image/caption sources stay together. Its output combines the two OOC probabilities, with a final decision threshold of 0.5.

Architecture and training defaults are in [configs/default.json](../configs/default.json). A local reuse file maps each seed to AITR, Query, Qwen adapter, Evidence Head, and Residual weights. The final Gate fits the branch outputs used in that run.

Completed stages reuse their saved artifacts. Small training modules save optimizer and random-number state at epoch boundaries; Qwen uses Trainer checkpoints. Frozen Qwen feature extraction resumes from completed shards.

Evaluation saves CPRL, KGPR, and final OOC probabilities for each sample, along with branch metrics. The [statistics command](STATISTICS.md) accepts these predictions and local baseline predictions to reproduce the paper's four matched-seed comparisons.
