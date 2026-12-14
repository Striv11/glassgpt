# Work log

Newest entries at the bottom. Each entry records what actually changed, what was learned, and what comes next.

## 2026-12-14 - Day 1: the model and its proof of correctness
- Chose a tiny-transformer explorer (Python training, browser inference) from the Cognition & AI backlog; different language and domain from the recent projects.
- Implemented a pre-LN GPT in NumPy with hand-written backward passes (layer norm, causal attention, GELU, tied embeddings), Adam, and a character tokenizer.
- Tests: 13 passing, including finite-difference checks on every parameter tensor, a causality test (changing future tokens never alters past logits), and an overfit-a-batch test.
- Learned: tied embeddings need gradient contributions from both the output head and the lookup (`np.add.at`); forgetting either is caught immediately by the gradient check.
- Next: corpus, training CLI with validation split and a unigram baseline.

## 2026-12-15 - Day 2: corpus and training CLI
- Added an original ~6.7 KB corpus, `data.py` (split, batching, Laplace unigram baseline) and `train.py` (warmup+cosine LR, global-norm grad clipping, fixed-seed validation, `.npz` checkpoints, `python -m glassgpt.train`).
- Tests (23 total): split disjointness, shifted targets, LR schedule shape, clipping, seed reproducibility (bit-identical weights), checkpoint round-trip gives identical logits, CLI smoke test, and val loss beating unigram by >0.3 nats after 400 steps.
- Learned: a 150-step run did *not* clear the 0.3 margin (2.77 vs 2.91), so the test uses 400 steps rather than a looser threshold. The default 107k-param model memorises this corpus past ~600 steps (val 3.5 at 1500 steps), so the default is 400 steps; a larger corpus or dropout would be the real fix.
- Next: export format (<1 MB), `glassgpt.sample` CLI, golden fixtures for the TypeScript engine.
