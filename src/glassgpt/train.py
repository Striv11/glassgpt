"""Training loop, LR schedule, checkpointing and the `python -m glassgpt.train` CLI."""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .data import encode_corpus, get_batch, load_corpus, split_ids, unigram_loss
from .model import GPT, Config
from .optim import Adam
from .tokenizer import CharTokenizer


def lr_at(step: int, total: int, max_lr: float, warmup: int, min_ratio: float = 0.1) -> float:
    """Linear warmup then cosine decay to max_lr * min_ratio."""
    if step < warmup:
        return max_lr * (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup)
    cos = 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))
    return max_lr * (min_ratio + (1 - min_ratio) * cos)


def clip_grads(grads: dict[str, np.ndarray], max_norm: float) -> float:
    """Scale grads in place so their global L2 norm is at most max_norm. Returns the old norm."""
    norm = math.sqrt(sum(float((g * g).sum()) for g in grads.values()))
    if norm > max_norm:
        for g in grads.values():
            g *= max_norm / (norm + 1e-12)
    return norm


@dataclass
class TrainConfig:
    steps: int = 400
    batch_size: int = 16
    lr: float = 3e-3
    warmup: int = 30
    grad_clip: float = 1.0
    eval_every: int = 100
    eval_batches: int = 8
    val_frac: float = 0.1
    seed: int = 0


def evaluate(model: GPT, ids: np.ndarray, batches: int, batch_size: int, seed: int) -> float:
    """Mean loss over `batches` random windows from a *fixed* seed, so numbers are comparable."""
    rng = np.random.default_rng(seed)
    block = model.config.block_size
    losses = []
    for _ in range(batches):
        x, y = get_batch(ids, batch_size, block, rng)
        losses.append(model.loss(x, y)[0])
    return float(np.mean(losses))


def train(text: str, model_cfg: dict | None = None, tc: TrainConfig | None = None, log=None):
    """Train on `text`. Returns (model, tokenizer, history); fully determined by tc.seed."""
    tc = tc or TrainConfig()
    tok, ids = encode_corpus(text)
    train_ids, val_ids = split_ids(ids, tc.val_frac)
    cfg = Config(vocab_size=tok.vocab_size, **(model_cfg or {}))
    model = GPT(cfg, seed=tc.seed)
    opt = Adam(model.params, lr=tc.lr)
    rng = np.random.default_rng(tc.seed + 1)
    baseline = unigram_loss(train_ids, val_ids, tok.vocab_size)
    history = {"unigram_val": baseline, "train": [], "val": []}
    for step in range(tc.steps):
        x, y = get_batch(train_ids, tc.batch_size, cfg.block_size, rng)
        loss, cache = model.loss(x, y)
        grads = model.backward(cache)
        clip_grads(grads, tc.grad_clip)
        opt.step(grads, lr=lr_at(step, tc.steps, tc.lr, tc.warmup))
        last = step == tc.steps - 1
        if step % tc.eval_every == 0 or last:
            val = evaluate(model, val_ids, tc.eval_batches, tc.batch_size, seed=1234)
            history["train"].append((step, loss))
            history["val"].append((step, val))
            if log:
                log(f"step {step:5d}  train {loss:.3f}  val {val:.3f}  (unigram {baseline:.3f})")
    return model, tok, history


def save_checkpoint(path, model: GPT, tok: CharTokenizer, history: dict | None = None) -> None:
    meta = {"config": model.config.to_dict(), "tokenizer": tok.to_dict(), "history": history}
    np.savez(path, __meta__=np.array(json.dumps(meta)), **model.params)


def load_checkpoint(path) -> tuple[GPT, CharTokenizer, dict | None]:
    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(str(z["__meta__"]))
        model = GPT(Config(**meta["config"]))
        for k in model.params:
            model.params[k][...] = z[k]
    return model, CharTokenizer.from_dict(meta["tokenizer"]), meta["history"]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m glassgpt.train", description=__doc__)
    ap.add_argument("--corpus", help="text file (default: bundled corpus)")
    ap.add_argument("--out", default="checkpoint.npz")
    ap.add_argument("--steps", type=int, default=TrainConfig.steps)
    ap.add_argument("--batch-size", type=int, default=TrainConfig.batch_size)
    ap.add_argument("--lr", type=float, default=TrainConfig.lr)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--block-size", type=int, default=64)
    ap.add_argument("--n-layer", type=int, default=2)
    ap.add_argument("--n-head", type=int, default=4)
    ap.add_argument("--d-model", type=int, default=64)
    a = ap.parse_args(argv)
    tc = TrainConfig(steps=a.steps, batch_size=a.batch_size, lr=a.lr, seed=a.seed)
    mc = dict(block_size=a.block_size, n_layer=a.n_layer, n_head=a.n_head, d_model=a.d_model)
    model, tok, hist = train(load_corpus(a.corpus), mc, tc, log=print)
    save_checkpoint(Path(a.out), model, tok, hist)
    print(f"saved {a.out} ({model.num_params()} params)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
