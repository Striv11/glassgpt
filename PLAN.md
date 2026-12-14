# Plan

Seven-day arc. Every milestone has acceptance criteria that can be checked by a test or a command.

| Day | Milestone | Acceptance criteria | Status |
|-----|-----------|---------------------|--------|
| 1 | NumPy GPT with manual backprop | `bash check.sh` passes; forward returns per-layer causal attention maps whose rows sum to 1; sampled gradients of every parameter tensor match finite differences (rel. err < 1e-4); Adam overfits a tiny batch to <20% of initial loss; tokenizer round-trips | [x] |
| 2 | Corpus + training CLI | `python -m glassgpt.train` trains on a bundled public-domain/own-written corpus with batching, LR schedule, val split and checkpointing; val loss beats a unigram baseline by a test-asserted margin in a short run; training is reproducible from a seed | [x] |
| 3 | Export format + generation CLI | Weights/config/vocab export to a compact JSON/binary file under 1 MB; `python -m glassgpt.sample` generates text; exported file reloads and reproduces logits to 1e-6; golden test fixtures (prompt, logits, attention) written for the browser | [ ] |
| 4 | TypeScript inference engine | `npm test` (vitest) runs a from-scratch TS forward pass on the golden fixtures matching Python logits and attention within 1e-4; a forward-pass benchmark meets a stated budget | [ ] |
| 5 | Explorer UI + Pages | Vite static build deployed by `pages.yml`; type a prefix and see per-layer/per-head attention heatmaps and top-k next-token bars; empty state, loading and error states; light/dark; responsive on phone widths | [ ] |
| 6 | Interactions + e2e | Temperature/top-k sampler with step-by-step generation, click a token to focus its attention row, keyboard shortcuts; Playwright e2e covers load, type, generate, theme toggle; performance budget enforced in CI | [ ] |
| 7 | Polish and docs | Screenshots in README, landing section, model card (data, size, loss curve), accessibility pass, final worklog; all roadmap items closed | [ ] |

## Stretch
- Train-in-browser mode for a few steps to show loss falling
- Compare a 1-layer and a 4-layer model side by side
- Induction-head detector highlighting heads that copy earlier tokens
