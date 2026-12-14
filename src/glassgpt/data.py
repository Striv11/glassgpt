"""Corpus loading, train/val split, batching and the unigram baseline."""

from __future__ import annotations

from importlib import resources

import numpy as np

from .tokenizer import CharTokenizer


def load_corpus(path: str | None = None) -> str:
    """Return the bundled corpus, or the text of `path` when given."""
    if path is not None:
        with open(path, encoding="utf-8") as f:
            return f.read()
    return resources.files("glassgpt").joinpath("data/corpus.txt").read_text(encoding="utf-8")


def split_ids(ids: np.ndarray, val_frac: float = 0.1) -> tuple[np.ndarray, np.ndarray]:
    """Contiguous split (the tail is validation) so no window leaks across the boundary."""
    if not 0 < val_frac < 1:
        raise ValueError("val_frac must be in (0, 1)")
    cut = int(len(ids) * (1 - val_frac))
    return ids[:cut], ids[cut:]


def get_batch(
    ids: np.ndarray, batch_size: int, block_size: int, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Random windows `x` and next-token targets `y`, both (batch_size, block_size)."""
    if len(ids) < block_size + 1:
        raise ValueError(f"need at least {block_size + 1} tokens, got {len(ids)}")
    starts = rng.integers(0, len(ids) - block_size, batch_size)
    offs = np.arange(block_size)
    x = ids[starts[:, None] + offs]
    y = ids[starts[:, None] + offs + 1]
    return x, y


def unigram_loss(train_ids: np.ndarray, eval_ids: np.ndarray, vocab_size: int) -> float:
    """Cross-entropy (nats/char) of a Laplace-smoothed unigram model fit on train_ids and
    scored on the targets of eval_ids. A trained model must beat this to have learned context."""
    counts = np.bincount(train_ids, minlength=vocab_size) + 1.0
    logp = np.log(counts / counts.sum())
    return float(-logp[eval_ids[1:]].mean())


def encode_corpus(text: str) -> tuple[CharTokenizer, np.ndarray]:
    tok = CharTokenizer.from_text(text)
    return tok, np.array(tok.encode(text), dtype=np.int64)
