import numpy as np
import pytest

from glassgpt.data import get_batch, load_corpus, split_ids, unigram_loss
from glassgpt.train import (
    TrainConfig,
    clip_grads,
    load_checkpoint,
    lr_at,
    main,
    save_checkpoint,
    train,
)

SMALL = dict(block_size=32, n_layer=1, n_head=2, d_model=32)
TEXT = load_corpus()


def test_bundled_corpus_is_reasonable():
    assert len(TEXT) > 5000 and TEXT.isascii()


def test_split_is_contiguous_and_disjoint():
    ids = np.arange(100)
    tr, va = split_ids(ids, 0.2)
    assert len(tr) == 80 and tr[-1] + 1 == va[0]
    with pytest.raises(ValueError):
        split_ids(ids, 1.0)


def test_get_batch_targets_are_shifted_inputs():
    ids = np.arange(50)
    x, y = get_batch(ids, 4, 8, np.random.default_rng(0))
    assert x.shape == y.shape == (4, 8)
    np.testing.assert_array_equal(y, x + 1)
    with pytest.raises(ValueError):
        get_batch(ids[:5], 1, 8, np.random.default_rng(0))


def test_unigram_loss_matches_entropy_for_uniform_data():
    ids = np.tile(np.arange(4), 100)
    assert unigram_loss(ids, ids, 4) == pytest.approx(np.log(4), abs=0.01)


def test_lr_schedule_warms_up_then_decays():
    lrs = [lr_at(s, 100, 1.0, 10) for s in range(100)]
    assert lrs[0] < lrs[9] == pytest.approx(1.0)
    assert all(a >= b for a, b in zip(lrs[10:], lrs[11:], strict=False))
    assert lrs[-1] == pytest.approx(0.1, abs=0.01)


def test_clip_grads_bounds_global_norm():
    g = {"a": np.full(4, 3.0), "b": np.full(4, 4.0)}
    old = clip_grads(g, 1.0)
    assert old == pytest.approx(10.0)
    assert np.sqrt(sum((v * v).sum() for v in g.values())) == pytest.approx(1.0)


@pytest.fixture(scope="module")
def trained():
    tc = TrainConfig(steps=400, batch_size=8, eval_every=100, seed=3)
    return train(TEXT, SMALL, tc)


def test_val_loss_beats_unigram_baseline_by_margin(trained):
    _, _, hist = trained
    final_val = hist["val"][-1][1]
    assert final_val < hist["unigram_val"] - 0.3
    assert final_val < hist["val"][0][1]


def test_training_is_reproducible_from_seed(trained):
    model, _, _ = trained
    tc = TrainConfig(steps=400, batch_size=8, eval_every=100, seed=3)
    model2, _, _ = train(TEXT, SMALL, tc)
    for k in model.params:
        np.testing.assert_array_equal(model.params[k], model2.params[k])


def test_checkpoint_roundtrip_reproduces_logits(trained, tmp_path):
    model, tok, hist = trained
    path = tmp_path / "ck.npz"
    save_checkpoint(path, model, tok, hist)
    m2, tok2, hist2 = load_checkpoint(path)
    assert tok2.chars == tok.chars and m2.config == model.config
    x = np.array([tok.encode("the glass house")])
    np.testing.assert_array_equal(model.forward(x)[0], m2.forward(x)[0])
    assert hist2["unigram_val"] == pytest.approx(hist["unigram_val"])


def test_cli_trains_and_writes_checkpoint(tmp_path, capsys):
    out = tmp_path / "m.npz"
    args = ["--steps", "5", "--batch-size", "2", "--block-size", "16"]
    args += ["--n-layer", "1", "--n-head", "2", "--d-model", "16", "--out", str(out)]
    assert main(args) == 0
    assert out.exists() and "saved" in capsys.readouterr().out
