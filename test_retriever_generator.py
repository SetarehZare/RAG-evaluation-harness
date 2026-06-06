"""Tests for generator pure functions (no network, no heavy deps)."""

from __future__ import annotations

import pytest

from selective_rag.generator import (
    _normalize,
    _parse_confidence,
    _token_f1,
    is_abstention,
    squad_exact_match,
    squad_token_f1,
)


def test_normalize_strips_punctuation():
    assert _normalize("Hello, World!") == "hello world"


def test_normalize_collapses_whitespace():
    assert _normalize("  a   b  ") == "a b"


def test_parse_confidence_normal():
    assert _parse_confidence("85") == pytest.approx(0.85)


def test_parse_confidence_with_text():
    assert _parse_confidence("I am about 72 percent sure.") == pytest.approx(0.72)


def test_parse_confidence_clamps_over_100():
    assert _parse_confidence("999") == pytest.approx(1.0)


def test_parse_confidence_fallback():
    assert _parse_confidence("no number here") == pytest.approx(0.5)


def test_is_abstention_true():
    assert is_abstention("I don't know.")
    assert is_abstention("i don't know")


def test_is_abstention_false():
    assert not is_abstention("The answer is 42.")


def test_squad_exact_match_hit():
    assert squad_exact_match("New York City", ["new york city", "NYC"])


def test_squad_exact_match_miss():
    assert not squad_exact_match("London", ["Paris"])


def test_squad_token_f1_perfect():
    assert squad_token_f1("the cat sat", ["the cat sat"]) == pytest.approx(1.0)


def test_squad_token_f1_partial():
    # prediction "the cat", gold "the cat sat": precision=1.0, recall=2/3
    f1 = squad_token_f1("the cat", ["the cat sat"])
    assert f1 == pytest.approx(2 * 1.0 * (2 / 3) / (1.0 + 2 / 3), rel=1e-4)


def test_squad_token_f1_no_overlap():
    assert squad_token_f1("dog", ["cat"]) == pytest.approx(0.0)


def test_squad_token_f1_empty_gold():
    assert squad_token_f1("anything", []) == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# RAGGenerator self-consistency fallback
# ---------------------------------------------------------------------------

def test_generator_falls_back_to_sequential_on_batch_rejection():
    """When the batched n>1 call raises, _use_sequential flips and sequential calls run."""
    from unittest.mock import MagicMock, patch
    from selective_rag.generator import RAGGenerator

    call_log = []

    def fake_create(**kwargs):
        call_log.append(kwargs.get("n", 1))
        if kwargs.get("n", 1) > 1:
            raise Exception("405 method not allowed")
        resp = MagicMock()
        resp.choices = [MagicMock()]
        resp.choices[0].message.content = "The Rhine river."
        return resp

    client = MagicMock()
    client.chat.completions.create.side_effect = fake_create

    gen = RAGGenerator(client, model="test", consistency_samples=3)
    assert gen._use_sequential is False

    samples = gen._generate_samples("test query", "test context")

    # Batch call was tried first (n=3), then 3 sequential calls (n=1 each)
    assert call_log[0] == 3           # first attempt was batched
    assert all(n == 1 for n in call_log[1:])  # fallback was sequential
    assert len(samples) == 3          # got all 3 samples
    assert gen._use_sequential is True  # flag flipped for rest of run


def test_generator_skips_batch_after_first_failure():
    """After _use_sequential is True, the batch path is never tried again."""
    from unittest.mock import MagicMock
    from selective_rag.generator import RAGGenerator

    call_log = []

    def fake_create(**kwargs):
        call_log.append(kwargs.get("n", 1))
        resp = MagicMock()
        resp.choices = [MagicMock()]
        resp.choices[0].message.content = "answer"
        return resp

    client = MagicMock()
    client.chat.completions.create.side_effect = fake_create

    gen = RAGGenerator(client, model="test", consistency_samples=2)
    gen._use_sequential = True  # simulate already-flipped state

    samples = gen._generate_samples("q", "ctx")

    assert all(n == 1 for n in call_log)  # no batch call attempted
    assert len(samples) == 2
