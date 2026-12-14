"""A GPT in plain NumPy with hand-written backpropagation.

Pre-LayerNorm transformer, learned positions, GELU MLP, tied input/output embedding.
Shapes: B batch, T time, D model width, H heads, hd = D // H, V vocab.
`forward` also returns the attention maps (B, H, T, T) per layer: the point of the project
is to *see* them.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

LN_EPS = 1e-5
_GELU_C = np.sqrt(2.0 / np.pi)


@dataclass(frozen=True)
class Config:
    vocab_size: int
    block_size: int = 64
    n_layer: int = 2
    n_head: int = 4
    d_model: int = 64

    def __post_init__(self):
        if self.d_model % self.n_head:
            raise ValueError("d_model must be divisible by n_head")

    def to_dict(self) -> dict:
        return asdict(self)


# ---------- primitives (each with its matching backward) ----------


def layernorm_fwd(x, g, b):
    mu = x.mean(-1, keepdims=True)
    var = x.var(-1, keepdims=True)
    rstd = 1.0 / np.sqrt(var + LN_EPS)
    xhat = (x - mu) * rstd
    return xhat * g + b, (xhat, rstd, g)


def layernorm_bwd(dy, cache):
    xhat, rstd, g = cache
    dxhat = dy * g
    dx = dxhat - dxhat.mean(-1, keepdims=True) - xhat * (dxhat * xhat).mean(-1, keepdims=True)
    dx *= rstd
    axes = tuple(range(dy.ndim - 1))
    return dx, (dy * xhat).sum(axes), dy.sum(axes)


def gelu_fwd(x):
    u = _GELU_C * (x + 0.044715 * x**3)
    t = np.tanh(u)
    return 0.5 * x * (1 + t), (x, t)


def gelu_bwd(dy, cache):
    x, t = cache
    du = _GELU_C * (1 + 3 * 0.044715 * x**2)
    return dy * (0.5 * (1 + t) + 0.5 * x * (1 - t**2) * du)


def softmax(x):
    e = np.exp(x - x.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def linear_bwd(dy, x, W):
    """y = x @ W + b. Returns dx, dW, db for arbitrary leading dims."""
    dx = dy @ W.T
    dW = x.reshape(-1, x.shape[-1]).T @ dy.reshape(-1, dy.shape[-1])
    return dx, dW, dy.reshape(-1, dy.shape[-1]).sum(0)


class GPT:
    def __init__(self, config: Config, seed: int = 0):
        self.config = config
        rng = np.random.default_rng(seed)
        c = config
        D, V = c.d_model, c.vocab_size
        std = 0.02
        proj_std = std / np.sqrt(2 * c.n_layer)  # GPT-2 style residual scaling
        p: dict[str, np.ndarray] = {
            "wte": rng.normal(0, std, (V, D)),
            "wpe": rng.normal(0, std, (c.block_size, D)),
            "lnf.g": np.ones(D),
            "lnf.b": np.zeros(D),
        }
        for i in range(c.n_layer):
            p |= {
                f"h{i}.ln1.g": np.ones(D),
                f"h{i}.ln1.b": np.zeros(D),
                f"h{i}.qkv.w": rng.normal(0, std, (D, 3 * D)),
                f"h{i}.qkv.b": np.zeros(3 * D),
                f"h{i}.proj.w": rng.normal(0, proj_std, (D, D)),
                f"h{i}.proj.b": np.zeros(D),
                f"h{i}.ln2.g": np.ones(D),
                f"h{i}.ln2.b": np.zeros(D),
                f"h{i}.fc.w": rng.normal(0, std, (D, 4 * D)),
                f"h{i}.fc.b": np.zeros(4 * D),
                f"h{i}.out.w": rng.normal(0, proj_std, (4 * D, D)),
                f"h{i}.out.b": np.zeros(D),
            }
        self.params = p

    def num_params(self) -> int:
        return sum(v.size for v in self.params.values())

    # ---------- forward ----------

    def forward(self, idx: np.ndarray):
        """idx: (B, T) int ids. Returns (logits (B,T,V), cache). cache['attn'] is a list of
        (B, H, T, T) attention probabilities, one per layer."""
        c, P = self.config, self.params
        B, T = idx.shape
        if T > c.block_size:
            raise ValueError(f"sequence length {T} exceeds block_size {c.block_size}")
        H, D = c.n_head, c.d_model
        hd = D // H
        mask = np.triu(np.ones((T, T), dtype=bool), 1)

        x = P["wte"][idx] + P["wpe"][:T]
        layers = []
        for i in range(c.n_layer):
            h, ln1 = layernorm_fwd(x, P[f"h{i}.ln1.g"], P[f"h{i}.ln1.b"])
            qkv = h @ P[f"h{i}.qkv.w"] + P[f"h{i}.qkv.b"]
            q, k, v = (t.reshape(B, T, H, hd).transpose(0, 2, 1, 3) for t in np.split(qkv, 3, -1))
            s = (q @ k.transpose(0, 1, 3, 2)) / np.sqrt(hd)
            s = np.where(mask, -np.inf, s)
            att = softmax(s)
            y = (att @ v).transpose(0, 2, 1, 3).reshape(B, T, D)
            x = x + y @ P[f"h{i}.proj.w"] + P[f"h{i}.proj.b"]
            h2, ln2 = layernorm_fwd(x, P[f"h{i}.ln2.g"], P[f"h{i}.ln2.b"])
            pre = h2 @ P[f"h{i}.fc.w"] + P[f"h{i}.fc.b"]
            act, gelu = gelu_fwd(pre)
            x = x + act @ P[f"h{i}.out.w"] + P[f"h{i}.out.b"]
            layers.append(
                dict(h=h, ln1=ln1, q=q, k=k, v=v, att=att, y=y, h2=h2, ln2=ln2, act=act, gelu=gelu)
            )
        xf, lnf = layernorm_fwd(x, P["lnf.g"], P["lnf.b"])
        logits = xf @ P["wte"].T
        cache = dict(idx=idx, layers=layers, xf=xf, lnf=lnf, attn=[ly["att"] for ly in layers])
        return logits, cache

    def loss(self, idx: np.ndarray, targets: np.ndarray):
        """Mean cross-entropy. Returns (loss, cache for backward)."""
        logits, cache = self.forward(idx)
        probs = softmax(logits)
        n = targets.size
        rows = np.arange(n)
        flat = probs.reshape(n, -1)
        nll = -np.log(flat[rows, targets.reshape(-1)] + 1e-12)
        cache |= dict(probs=probs, targets=targets)
        return float(nll.mean()), cache

    # ---------- backward ----------

    def backward(self, cache) -> dict[str, np.ndarray]:
        c, P = self.config, self.params
        idx, targets, probs = cache["idx"], cache["targets"], cache["probs"]
        B, T = idx.shape
        H, D = c.n_head, c.d_model
        hd = D // H
        G = {k: np.zeros_like(v) for k, v in P.items()}

        dlogits = probs.copy()
        dlogits.reshape(B * T, -1)[np.arange(B * T), targets.reshape(-1)] -= 1.0
        dlogits /= B * T

        G["wte"] += dlogits.reshape(B * T, -1).T @ cache["xf"].reshape(B * T, D)
        dxf = dlogits @ P["wte"]
        dx, G["lnf.g"], G["lnf.b"] = layernorm_bwd(dxf, cache["lnf"])

        for i in reversed(range(c.n_layer)):
            L = cache["layers"][i]
            # MLP branch
            dact, G[f"h{i}.out.w"], G[f"h{i}.out.b"] = linear_bwd(dx, L["act"], P[f"h{i}.out.w"])
            dpre = gelu_bwd(dact, L["gelu"])
            dh2, G[f"h{i}.fc.w"], G[f"h{i}.fc.b"] = linear_bwd(dpre, L["h2"], P[f"h{i}.fc.w"])
            dln, G[f"h{i}.ln2.g"], G[f"h{i}.ln2.b"] = layernorm_bwd(dh2, L["ln2"])
            dx = dx + dln
            # attention branch
            dy, G[f"h{i}.proj.w"], G[f"h{i}.proj.b"] = linear_bwd(dx, L["y"], P[f"h{i}.proj.w"])
            dy = dy.reshape(B, T, H, hd).transpose(0, 2, 1, 3)
            att = L["att"]
            datt = dy @ L["v"].transpose(0, 1, 3, 2)
            dv = att.transpose(0, 1, 3, 2) @ dy
            ds = att * (datt - (datt * att).sum(-1, keepdims=True)) / np.sqrt(hd)
            dq = ds @ L["k"]
            dk = ds.transpose(0, 1, 3, 2) @ L["q"]
            dqkv = np.concatenate(
                [t.transpose(0, 2, 1, 3).reshape(B, T, D) for t in (dq, dk, dv)], -1
            )
            dh, G[f"h{i}.qkv.w"], G[f"h{i}.qkv.b"] = linear_bwd(dqkv, L["h"], P[f"h{i}.qkv.w"])
            dln, G[f"h{i}.ln1.g"], G[f"h{i}.ln1.b"] = layernorm_bwd(dh, L["ln1"])
            dx = dx + dln

        np.add.at(G["wte"], idx, dx)
        G["wpe"][:T] += dx.sum(0)
        return G

    # ---------- inference ----------

    def next_token_probs(self, ids: list[int]) -> np.ndarray:
        ids = ids[-self.config.block_size :]
        logits, _ = self.forward(np.array([ids]))
        return softmax(logits[0, -1])

    def generate(self, ids: list[int], n: int, temperature: float = 1.0, seed: int = 0):
        rng = np.random.default_rng(seed)
        ids = list(ids)
        for _ in range(n):
            logits, _ = self.forward(np.array([ids[-self.config.block_size :]]))
            z = logits[0, -1]
            if temperature <= 0:
                nxt = int(z.argmax())
            else:
                p = softmax(z / temperature)
                nxt = int(rng.choice(len(p), p=p))
            ids.append(nxt)
        return ids
