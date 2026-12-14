import pytest

from glassgpt import CharTokenizer


def test_roundtrip_and_sorted_vocab():
    tok = CharTokenizer.from_text("hello world")
    assert tok.chars == sorted(set("hello world"))
    assert tok.decode(tok.encode("low held")) == "low held"


def test_unknown_char_raises():
    tok = CharTokenizer.from_text("abc")
    with pytest.raises(ValueError, match="'z'"):
        tok.encode("abz")


def test_serialization_roundtrip():
    tok = CharTokenizer.from_text("the cat")
    assert CharTokenizer.from_dict(tok.to_dict()).chars == tok.chars


def test_duplicate_vocab_rejected():
    with pytest.raises(ValueError):
        CharTokenizer(["a", "a"])
