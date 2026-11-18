# Predicate generation

Predicates make event structure explicit: who acts, what happens, and which participant receives the action. For example, `carries(staff, patient)` and `carries(patient, staff)` share the same entities while describing different roles.

![Image, caption, and joint predicate extraction](../fig/predicate_extraction.png)

## Preprocessing flow

1. **Image pass.** Qwen proposes visible objects and descriptions. SAM3 localizes the objects using text prompts. Qwen reads the original image and the grounded-object overlay to generate image predicates and scene context. Semantic names preserve the participants in each relation.
2. **Caption pass.** Qwen reads the caption independently and extracts its entities, actions, and relations. Keeping this pass separate preserves what the caption claims.
3. **Joint pass.** Qwen reads the image and caption together to generate a complementary set of predicates. The CLIP branch uses these alongside the independent predicates.
4. **Cache the inputs.** Save predicates, image scene/object descriptions, and source IDs for reuse across training seeds. Extraction uses the sample’s image and caption, with the OOC answer label reserved for supervised model training.

The CLIP text encoder embeds image, caption, and joint predicate strings. The Qwen reasoning branch receives the original image/caption, independent image/caption predicates, and image scene/object descriptions. This keeps the independent observations available as Qwen forms its own interpretation.

## Connecting prepared extractions

This package’s `river prepare` command converts existing extraction outputs into the [training manifest](DATASETS.md). The upstream Qwen/SAM3 generation stage supplies those outputs. A fresh dataset can enter through the same manifest format after preprocessing.

The converter preserves the original CLIP input budget: semantic types share a 64-token budget per modality, followed by predicate selection. Qwen uses the saved full grounded predicate sequences, retaining predicate names and arguments. The separate manifest fields preserve both input conditions.
