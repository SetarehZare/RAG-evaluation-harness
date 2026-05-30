"""Hybrid dense + BM25 retriever over a SQuAD-style corpus.

Corpus: a list of plain-text passages.  Retrieved as top-k documents with a
reciprocal-rank fusion (RRF) score combining:
  - Dense: cosine similarity via ``sentence-transformers``
  - Sparse: BM25 via ``bm25s``

The retriever exposes the signals the calibrator needs:
  ``max_score``     — top-1 fused RRF score (proxy for retrieval confidence)
  ``score_margin``  — top-1 minus top-2 (measures decisiveness)
  ``top_k_mean``    — mean score over retrieved docs (measures consistency)

All three are bounded on [0, 1] after normalisation; the calibrator feature
names match :data:`selective_rag.calibration.DEFAULT_FEATURES`.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
from numpy.typing import NDArray

logger = logging.getLogger(__name__)

_RRF_K = 60  # standard RRF constant; larger K flattens rank differences


@dataclass
class RetrievedDoc:
    passage: str
    index: int
    rrf_score: float


@dataclass
class RetrievalResult:
    docs: list[RetrievedDoc]
    # Calibrator features (normalised to [0, 1])
    max_score: float
    score_margin: float
    top_k_mean: float


class HybridRetriever:
    """Reciprocal-rank fusion of BM25 and dense retrieval.

    Parameters
    ----------
    passages:
        Corpus to index. Call :meth:`index` (or pass at construction) before
        :meth:`retrieve`.
    model_name:
        ``sentence-transformers`` model.  A small model keeps memory low for
        portfolio / dev use; swap for a better model in production.
    top_k:
        Number of docs to return.
    rrf_k:
        RRF smoothing constant.
    dense_weight / sparse_weight:
        Relative contribution of each signal; they are rank-combined so the
        scale only matters for their ratio.
    """

    def __init__(
        self,
        passages: Sequence[str] | None = None,
        *,
        model_name: str = "all-MiniLM-L6-v2",
        top_k: int = 5,
        rrf_k: int = _RRF_K,
        dense_weight: float = 1.0,
        sparse_weight: float = 1.0,
    ) -> None:
        self._model_name = model_name
        self._top_k = top_k
        self._rrf_k = rrf_k
        self._dense_weight = dense_weight
        self._sparse_weight = sparse_weight

        # lazy imports so the module is importable without GPU/heavy deps
        self._passages: list[str] = []
        self._dense_index: NDArray[np.float32] | None = None
        self._bm25_retriever = None
        self._encoder = None

        if passages is not None:
            self.index(list(passages))

    # ------------------------------------------------------------------
    # Indexing
    # ------------------------------------------------------------------

    def index(self, passages: list[str]) -> None:
        """Build dense and sparse indices over *passages*."""
        if not passages:
            raise ValueError("passages must be non-empty")
        self._passages = passages
        self._build_sparse_index(passages)
        self._build_dense_index(passages)
        logger.info("Indexed %d passages", len(passages))

    def _build_sparse_index(self, passages: list[str]) -> None:
        try:
            import bm25s  # type: ignore[import-untyped]
        except ImportError as exc:
            raise ImportError(
                "bm25s is required for sparse retrieval: pip install bm25s"
            ) from exc

        retriever = bm25s.BM25()
        tokenized = bm25s.tokenize(passages, stopwords="en")
        retriever.index(tokenized)
        self._bm25_retriever = retriever
        self._bm25_tokenize = bm25s.tokenize  # store for query time

    def _build_dense_index(self, passages: list[str]) -> None:
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore[import-untyped]
        except ImportError as exc:
            raise ImportError(
                "sentence-transformers is required: pip install sentence-transformers"
            ) from exc

        encoder = SentenceTransformer(self._model_name)
        embeddings = encoder.encode(passages, convert_to_numpy=True, show_progress_bar=False)
        # normalise so cosine sim == dot product
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        self._dense_index = (embeddings / norms).astype(np.float32)
        self._encoder = encoder

    # ------------------------------------------------------------------
    # Retrieval
    # ------------------------------------------------------------------

    def retrieve(self, query: str) -> RetrievalResult:
        if self._dense_index is None or self._bm25_retriever is None:
            raise RuntimeError("call index() before retrieve()")

        dense_ranks = self._dense_ranks(query)
        sparse_ranks = self._sparse_ranks(query)

        # RRF: score(doc) = w_d/(k+rank_d) + w_s/(k+rank_s)
        n = len(self._passages)
        scores = np.zeros(n, dtype=np.float64)
        for idx, rank in dense_ranks:
            scores[idx] += self._dense_weight / (self._rrf_k + rank + 1)
        for idx, rank in sparse_ranks:
            scores[idx] += self._sparse_weight / (self._rrf_k + rank + 1)

        top_indices = np.argsort(-scores)[: self._top_k]
        top_scores = scores[top_indices]

        # Normalise to [0, 1]: divide by the theoretical maximum (both methods
        # rank this doc first).  This keeps scores comparable across corpora.
        max_possible = (self._dense_weight + self._sparse_weight) / (self._rrf_k + 1)
        norm_scores = np.clip(top_scores / max_possible, 0.0, 1.0)

        docs = [
            RetrievedDoc(passage=self._passages[i], index=int(i), rrf_score=float(s))
            for i, s in zip(top_indices, norm_scores)
        ]

        max_score = float(norm_scores[0]) if len(norm_scores) > 0 else 0.0
        score_margin = (
            float(norm_scores[0] - norm_scores[1]) if len(norm_scores) > 1 else max_score
        )
        top_k_mean = float(norm_scores.mean()) if len(norm_scores) > 0 else 0.0

        return RetrievalResult(
            docs=docs,
            max_score=max_score,
            score_margin=score_margin,
            top_k_mean=top_k_mean,
        )

    def _dense_ranks(self, query: str) -> list[tuple[int, int]]:
        q_emb = self._encoder.encode([query], convert_to_numpy=True, show_progress_bar=False)
        norm = np.linalg.norm(q_emb)
        if norm > 0:
            q_emb = q_emb / norm
        sims = (self._dense_index @ q_emb.T).squeeze()
        order = np.argsort(-sims)
        return [(int(idx), rank) for rank, idx in enumerate(order)]

    def _sparse_ranks(self, query: str) -> list[tuple[int, int]]:
        tokenized_q = self._bm25_tokenize([query], stopwords="en")
        # bm25s returns (results, scores) arrays shaped (n_queries, top_k)
        results, _ = self._bm25_retriever.retrieve(tokenized_q, k=len(self._passages))
        # results[0] contains corpus indices in descending score order
        return [(int(idx), rank) for rank, idx in enumerate(results[0])]
