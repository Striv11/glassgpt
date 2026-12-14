# glassgpt

> A tiny GPT trained from scratch in NumPy with hand-written backprop, plus a browser explorer where you can watch every attention head and next-token probability as it "thinks".

![CI](https://github.com/Striv11/glassgpt/actions/workflows/ci.yml/badge.svg)

**Live demo:** planned (GitHub Pages, Day 5).

## Problem
Language models are opaque. Tutorials show a diagram of attention, but you rarely get to *poke* a real model: type a prefix, see which earlier characters each head looks at, see the probability distribution for the next character, and change the sampling temperature. Most "explorable" demos either use giant models you can't reason about, or fake the visuals.

## Motivation
- Build the whole stack with no ML framework: forward pass, backward pass (layer norm, causal multi-head attention, GELU MLP, tied embeddings), Adam, sampling.
- Prove it is correct, not just plausible: every parameter's gradient is checked against finite differences in the test-suite.
- Train in Python, run in the browser: weights are exported to a static file and a from-scratch TypeScript inference engine reproduces the Python logits, so the demo is private, offline and needs no API keys.

## Architecture
```
 corpus.txt ──► CharTokenizer ──► GPT (NumPy) ──► Adam training loop
                                      │                  │
                                      │            weights.json (+ vocab, config)
                                      ▼                  ▼
                          attention maps, probs   TypeScript inference (browser)
                                                         │
                                       attention heatmaps · top-k next tokens · sampler
```
Model: pre-LayerNorm decoder, learned positions, GELU MLP, tied input/output embedding, character vocabulary. Key invariants (all tested): attention is causal, rows of every attention map sum to 1, analytic gradients match numeric ones, generation is deterministic for a seed.

## Setup
```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -e '.[dev]'
bash check.sh        # format check, lint, tests
```

## Training
```bash
python -m glassgpt.train --steps 400 --out checkpoint.npz   # ~30 s on a laptop CPU
```
Trains on the bundled, original corpus (`src/glassgpt/data/corpus.txt`, ~6.7 KB) with a 90/10 contiguous train/val split, linear warmup + cosine LR, gradient clipping and a fixed-seed validation set. The log prints a unigram baseline; with defaults validation loss goes from 3.87 to ~1.99 nats/char against 2.91 for the unigram model. Beyond ~600 steps this tiny corpus is memorised (train 0.18 / val 3.5 at 1500 steps), so the default stops early.

## Demo
Planned. The model library:
```python
from glassgpt import Config, GPT, CharTokenizer

tok = CharTokenizer.from_text("hello world")
model = GPT(Config(vocab_size=tok.vocab_size, block_size=16, n_layer=2, n_head=2, d_model=16))
logits, cache = model.forward(np.array([tok.encode("hello")]))
cache["attn"][0].shape  # (1, 2, 5, 5): layer-0 attention for each head
```

## Design decisions & trade-offs
- **Manual backprop over a mini-autograd:** less code per op, faster in NumPy, and the gradient check keeps it honest.
- **Character-level vocabulary:** attention maps stay human-readable (one cell per letter) at the cost of longer sequences.
- **Tiny model on purpose:** a model small enough to inspect and to ship as a few hundred KB of static weights.

## Roadmap
See [PLAN.md](PLAN.md) for the 7-day arc.
- [x] Model, tokenizer, optimizer, gradient checks
- [x] Training CLI and corpus
- [ ] Weight export
- [ ] TypeScript inference with Python parity
- [ ] Attention + probability explorer UI
- [ ] Pages deploy, Playwright e2e, benchmarks
- [ ] Polish and docs

## License
MIT. See [LICENSE](LICENSE).
