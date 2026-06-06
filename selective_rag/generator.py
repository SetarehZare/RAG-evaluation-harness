"""Generator + feature extraction layer.

Talks to any OpenAI-compatible endpoint (Ollama, vLLM, hosted OpenAI/Anthropic
proxy) via the ``openai`` SDK.  Produces:
  - A candidate answer string
  - A verbalized confidence score (0–1) extracted from the model's own words
  - N self-consistency samples to compute agreement
  - A feature row compatible with :data:`selective_rag.calibration.DEFAULT_FEATURES`
  - A :class:`~selective_rag.metrics.QueryOutcome` once correctness is judged externally

Self-consistency cap: N=5 is the default sweet spot (see README); raise it only
if you have the latency budget and want to measure the ablation.

Verbalized confidence: the model is asked "How confident are you? Reply with a
number from 0 to 100." and we parse the first integer in its response.  This is
deliberately simple — logprob-based confidence would be stronger but Ollama
support is inconsistent across models.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from selective_rag.metrics import QueryOutcome
from selective_rag.retriever import RetrievalResult

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

_ANSWER_SYSTEM = (
    "You are a precise question-answering assistant. "
    "Use only the provided context. "
    "If the context does not contain enough information to answer, reply exactly: "
    "\"I don't know.\""
)

_ANSWER_USER_TMPL = """\
Context:
{context}

Question: {question}

Answer concisely (one sentence or a short phrase). Do not add caveats."""

_CONFIDENCE_TMPL = """\
You just answered: "{answer}"

How confident are you that this answer is correct, on a scale from 0 to 100?
Reply with only a single integer — nothing else."""

# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------


@dataclass
class GenerationResult:
    """Raw output from one query."""
    answer: str
    verbalized_confidence: float  # 0–1
    self_consistency_agreement: float  # 0–1 fraction of N samples matching answer
    # Feature row aligned with DEFAULT_FEATURES (caller appends retrieval features)
    # [retrieval_max_score, retrieval_score_margin, retrieval_top_k_mean,
    #  verbalized_confidence, self_consistency_agreement]
    feature_row: list[float]


# ---------------------------------------------------------------------------
# Main class
# ---------------------------------------------------------------------------


class RAGGenerator:
    """Generates answers + calibrator features over retrieved context.

    Parameters
    ----------
    client:
        An ``openai.OpenAI`` (or compatible) client pointed at your endpoint.
    model:
        Model identifier understood by the endpoint.
    consistency_samples:
        Number of independent samples for the self-consistency score.
        Higher = more accurate signal, higher latency/cost.
    temperature:
        Sampling temperature.  Must be > 0 for self-consistency to produce
        diverse samples.
    max_tokens:
        Upper bound on answer length in tokens.
    """

    def __init__(
        self,
        client,  # openai.OpenAI or compatible; not typed to avoid import at module level
        *,
        model: str,
        consistency_samples: int = 5,
        temperature: float = 0.7,
        max_tokens: int = 128,
    ) -> None:
        self._client = client
        self._model = model
        self._n = consistency_samples
        self._temperature = temperature
        self._max_tokens = max_tokens
        # Flipped to True on first 405/batch-rejection; stays True for the run
        self._use_sequential: bool = False

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def generate(
        self,
        query: str,
        retrieval: RetrievalResult,
    ) -> GenerationResult:
        """Run the full generation + feature-extraction pipeline for one query."""
        context = self._build_context(retrieval)

        # Primary answer (greedy / low-temperature for the authoritative response)
        answer = self._generate_answer(query, context, temperature=0.0)

        # Verbalized confidence
        raw_conf = self._ask_confidence(answer)

        # Self-consistency: N independent samples at higher temperature
        samples = self._generate_samples(query, context)
        agreement = self._agreement(answer, samples)

        feature_row = [
            retrieval.max_score,
            retrieval.score_margin,
            retrieval.top_k_mean,
            raw_conf,
            agreement,
        ]

        return GenerationResult(
            answer=answer,
            verbalized_confidence=raw_conf,
            self_consistency_agreement=agreement,
            feature_row=feature_row,
        )

    def outcome(
        self,
        query_id: str,
        result: GenerationResult,
        *,
        is_answerable: bool,
        candidate_correct: bool,
        calibrated_confidence: float | None = None,
    ) -> QueryOutcome:
        """Wrap generation result + external correctness judgement into a QueryOutcome.

        ``calibrated_confidence`` replaces verbalized_confidence when the
        calibrator has been fit and applied.  Pass None (default) before fitting.
        """
        confidence = (
            calibrated_confidence
            if calibrated_confidence is not None
            else result.verbalized_confidence
        )
        return QueryOutcome(
            query_id=query_id,
            is_answerable=is_answerable,
            candidate_correct=candidate_correct,
            confidence=confidence,
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _build_context(self, retrieval: RetrievalResult) -> str:
        return "\n\n---\n\n".join(
            f"[{i + 1}] {doc.passage}" for i, doc in enumerate(retrieval.docs)
        )

    def _generate_answer(self, query: str, context: str, temperature: float) -> str:
        response = self._client.chat.completions.create(
            model=self._model,
            messages=[
                {"role": "system", "content": _ANSWER_SYSTEM},
                {
                    "role": "user",
                    "content": _ANSWER_USER_TMPL.format(context=context, question=query),
                },
            ],
            temperature=temperature,
            max_tokens=self._max_tokens,
            n=1,
        )
        return response.choices[0].message.content.strip()

    def _ask_confidence(self, answer: str) -> float:
        """Ask the model to verbalize confidence; parse the integer reply."""
        try:
            response = self._client.chat.completions.create(
                model=self._model,
                messages=[
                    {
                        "role": "user",
                        "content": _CONFIDENCE_TMPL.format(answer=answer),
                    }
                ],
                temperature=0.0,
                max_tokens=8,
                n=1,
            )
            text = response.choices[0].message.content.strip()
            return _parse_confidence(text)
        except Exception:
            logger.warning("Confidence parse failed; defaulting to 0.5", exc_info=True)
            return 0.5

    def _generate_samples(self, query: str, context: str) -> list[str]:
        """N independent samples for self-consistency.

        Tries a single batched call (n=N) first — efficient for OpenAI and
        endpoints that support it.  If the endpoint rejects n>1 (e.g. Ollama
        returns HTTP 405), falls back to N sequential single calls and remembers
        that decision for the rest of the run so we never retry the batch path.
        """
        if self._n <= 0:
            return []

        messages = [
            {"role": "system", "content": _ANSWER_SYSTEM},
            {
                "role": "user",
                "content": _ANSWER_USER_TMPL.format(context=context, question=query),
            },
        ]

        # Fast path: batched call (OpenAI, vLLM, ...)
        if not self._use_sequential:
            try:
                response = self._client.chat.completions.create(
                    model=self._model,
                    messages=messages,
                    temperature=self._temperature,
                    max_tokens=self._max_tokens,
                    n=self._n,
                )
                return [c.message.content.strip() for c in response.choices]
            except Exception:
                logger.warning(
                    "Batched n=%d call failed (endpoint may not support n>1); "
                    "switching to sequential single calls for the rest of this run.",
                    self._n,
                )
                self._use_sequential = True  # don't retry batch path again

        # Fallback path: N sequential single calls (Ollama, LM Studio, ...)
        samples: list[str] = []
        for _ in range(self._n):
            try:
                response = self._client.chat.completions.create(
                    model=self._model,
                    messages=messages,
                    temperature=self._temperature,
                    max_tokens=self._max_tokens,
                    n=1,
                )
                samples.append(response.choices[0].message.content.strip())
            except Exception:
                logger.warning("Sequential sample failed; skipping one sample", exc_info=True)

        return samples

    @staticmethod
    def _agreement(primary: str, samples: list[str]) -> float:
        """Fraction of samples that match the primary answer (normalised exact match)."""
        if not samples:
            return 0.5  # no information; neutral prior
        primary_norm = _normalize(primary)
        matches = sum(1 for s in samples if _normalize(s) == primary_norm)
        return matches / len(samples)


# ---------------------------------------------------------------------------
# Correctness judges (standalone, no LLM dependency)
# ---------------------------------------------------------------------------


def squad_token_f1(prediction: str, gold_answers: Sequence[str]) -> float:
    """Token-F1 as used in SQuAD evaluation; max over all gold answers."""
    return max((_token_f1(prediction, gold) for gold in gold_answers), default=0.0)


def squad_exact_match(prediction: str, gold_answers: Sequence[str]) -> bool:
    """Normalized exact match; True if prediction matches any gold answer."""
    pred_norm = _normalize(prediction)
    return any(pred_norm == _normalize(g) for g in gold_answers)


def is_abstention(answer: str) -> bool:
    """True when the model replied with its explicit 'I don't know' token."""
    return _normalize(answer) == "i don't know"


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------


def _token_f1(prediction: str, gold: str) -> float:
    """Token-level F1 between prediction and a single gold answer."""
    pred_tokens = _normalize(prediction).split()
    gold_tokens = _normalize(gold).split()
    if not pred_tokens or not gold_tokens:
        return 0.0
    common = set(pred_tokens) & set(gold_tokens)
    if not common:
        return 0.0
    # Count with multiplicity
    from collections import Counter
    pred_counter = Counter(pred_tokens)
    gold_counter = Counter(gold_tokens)
    overlap = sum((pred_counter & gold_counter).values())
    precision = overlap / len(pred_tokens)
    recall = overlap / len(gold_tokens)
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def _normalize(text: str) -> str:
    """Lowercase, strip punctuation, collapse whitespace — standard SQuAD norm."""
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s']", " ", text)
    return " ".join(text.split())


def _parse_confidence(text: str) -> float:
    """Extract the first integer 0–100 from *text* and map to [0, 1]."""
    match = re.search(r"\b(\d{1,3})\b", text)
    if match:
        value = int(match.group(1))
        return float(np.clip(value, 0, 100)) / 100.0
    logger.warning("Could not parse confidence from %r; using 0.5", text)
    return 0.5
