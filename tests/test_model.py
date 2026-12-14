import numpy as np
import pytest

from glassgpt import GPT, Adam, Config


def make(seed=0, **kw):
    cfg = Config(vocab_size=11, block_size=8, n_layer=2, n_head=2, d_model=8, **kw)
    return GPT(cfg, seed=seed)


def batch(rng, B=2, T=6, V=11):
    return rng.integers(0, V, (B, T)), rng.integers(0, V, (B, T))


def test_forward_shapes_and_attention_maps():
    m = make()
    idx, _ = batch(np.random.default_rng(1))
    logits, cache = m.forward(idx)
    assert logits.shape == (2, 6, 11)
    assert len(cache["attn"]) == 2
    att = cache["attn"][0]
    assert att.shape == (2, 2, 6, 6)
    np.testing.assert_allclose(att.sum(-1), 1.0, atol=1e-9)
    assert np.allclose(np.triu(att[0, 0], 1), 0), "attention must be causal"


def test_causality_future_tokens_do_not_change_past_logits():
    m = make()
    idx, _ = batch(np.random.default_rng(2))
    a, _ = m.forward(idx)
    idx2 = idx.copy()
    idx2[:, 4:] = (idx2[:, 4:] + 1) % 11
    b, _ = m.forward(idx2)
    np.testing.assert_allclose(a[:, :4], b[:, :4], atol=1e-12)


def test_initial_loss_near_uniform():
    m = make()
    idx, tgt = batch(np.random.default_rng(3))
    loss, _ = m.loss(idx, tgt)
    assert abs(loss - np.log(11)) < 0.1


def test_gradients_match_finite_differences():
    m = make(seed=4)
    # give biases / norms non-trivial values so every path is exercised
    rng = np.random.default_rng(5)
    for v in m.params.values():
        v += rng.normal(0, 0.05, v.shape)
    idx, tgt = batch(rng)
    _, cache = m.loss(idx, tgt)
    grads = m.backward(cache)
    eps = 1e-5
    worst = 0.0
    for name, p in m.params.items():
        flat = p.reshape(-1)
        for j in rng.choice(flat.size, size=min(4, flat.size), replace=False):
            old = flat[j]
            flat[j] = old + eps
            lp, _ = m.loss(idx, tgt)
            flat[j] = old - eps
            lm, _ = m.loss(idx, tgt)
            flat[j] = old
            num = (lp - lm) / (2 * eps)
            ana = grads[name].reshape(-1)[j]
            err = abs(num - ana) / max(1e-6, abs(num) + abs(ana))
            worst = max(worst, err)
            assert err < 1e-4, f"{name}[{j}]: numeric {num} vs analytic {ana}"
    assert worst < 1e-4


def test_overfits_a_tiny_batch():
    m = make(seed=6)
    idx, tgt = batch(np.random.default_rng(7))
    opt = Adam(m.params, lr=1e-2)
    first, _ = m.loss(idx, tgt)
    for _ in range(150):
        _, cache = m.loss(idx, tgt)
        opt.step(m.backward(cache))
    last, _ = m.loss(idx, tgt)
    assert last < first * 0.2


def test_generate_is_deterministic_and_respects_block_size():
    m = make(seed=8)
    a = m.generate([1, 2, 3], 20, seed=9)
    b = m.generate([1, 2, 3], 20, seed=9)
    assert a == b and len(a) == 23
    assert m.generate([1], 3, temperature=0) == m.generate([1], 3, temperature=0)


def test_sequence_longer_than_block_rejected():
    m = make()
    with pytest.raises(ValueError):
        m.forward(np.zeros((1, 9), dtype=int))


def test_bad_head_count_rejected():
    with pytest.raises(ValueError):
        Config(vocab_size=5, n_head=3, d_model=8)


def test_next_token_probs_is_distribution():
    p = make().next_token_probs([1, 2, 3])
    assert p.shape == (11,) and abs(p.sum() - 1) < 1e-9
