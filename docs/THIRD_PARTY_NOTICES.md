# Attribution

`river/aitr.py` adapts AITR from **Similarity over Factuality: Are we Making Progress on Multimodal Out-of-Context Misinformation Detection?**, by Stefanos-Iordanis Papadopoulos et al. The upstream implementation is available at [outcontext-misinfo-progress](https://github.com/stevejpapad/outcontext-misinfo-progress) under [Apache-2.0](../third_party/Apache-2.0-AITR.txt). This adaptation preserves its feature fusion and layer construction.

RIVER’s predicate ranking, Qwen training, Evidence Head, Rich Pair Residual, and fusion modules are adapted from this project’s `src_sim` and `sen` implementations. Their original entry points include `semantic_ooc.py`, `predicate_rich_vlm.py`, `relation_evidence.py`, and `train_rich_pair_residual.py`.

The included Apache license covers the attributed upstream code. Project-owned contributions retain their existing rights. CLIP, Qwen3-VL, SAM3, and the datasets follow their respective release terms.
