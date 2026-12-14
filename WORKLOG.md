# Work log

Newest entries at the bottom. Each entry records what actually changed, what was learned, and what comes next.

## 2026-12-14 - Day 1: the model and its proof of correctness
- Chose a tiny-transformer explorer (Python training, browser inference) from the Cognition & AI backlog; different language and domain from the recent projects.
- Implemented a pre-LN GPT in NumPy with hand-written backward passes (layer norm, causal attention, GELU, tied embeddings), Adam, and a character tokenizer.
- Tests: 13 passing, including finite-difference checks on every parameter tensor, a causality test (changing future tokens never alters past logits), and an overfit-a-batch test.
- Learned: tied embeddings need gradient contributions from both the output head and the lookup (`np.add.at`); forgetting either is caught immediately by the gradient check.
- Next: corpus, training CLI with validation split and a unigram baseline.
