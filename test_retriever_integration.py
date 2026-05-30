"""Integration tests for HybridRetriever.

Skipped automatically when bm25s or sentence-transformers are not installed.
Run with: pip install bm25s sentence-transformers
"""

from __future__ import annotations

import importlib

import pytest

bm25s = pytest.importorskip("bm25s", reason="bm25s not installed")
sentence_transformers = pytest.importorskip(
    "sentence_transformers", reason="sentence-transformers not installed"
)

from selective_rag.retriever import HybridRetriever  # noqa: E402


_PASSAGES = [
    "The Eiffel Tower is located in Paris, France.",
    "The Great Wall of China stretches over 13,000 miles.",
    "Mount Everest is the tallest mountain on Earth.",
    "The Amazon River is the largest river by discharge volume.",
    "The Nile is the longest river in the world.",
]


@pytest.fixture(scope="module")
def retriever():
    return HybridRetriever(_PASSAGES, top_k=3)


def test_retriever_returns_top_k(retriever):
    result = retriever.retrieve("Where is the Eiffel Tower?")
    assert len(result.docs) == 3


def test_retriever_top_doc_is_relevant(retriever):
    result = retriever.retrieve("Where is the Eiffel Tower?")
    assert "Eiffel" in result.docs[0].passage


def test_retriever_scores_bounded(retriever):
    result = retriever.retrieve("longest river")
    assert 0.0 <= result.max_score <= 1.0
    assert 0.0 <= result.score_margin <= 1.0
    assert 0.0 <= result.top_k_mean <= 1.0


def test_retriever_score_margin_nonnegative(retriever):
    result = retriever.retrieve("tallest mountain")
    assert result.score_margin >= 0.0


def test_retriever_rejects_empty_corpus():
    with pytest.raises(ValueError, match="non-empty"):
        HybridRetriever([])


def test_retriever_retrieve_before_index_raises():
    r = object.__new__(HybridRetriever)
    r._dense_index = None
    r._bm25_retriever = None
    with pytest.raises(RuntimeError):
        r.retrieve("anything")
