"""Selective-prediction metrics for evaluating RAG abstention.

The harness is deliberately decoupled from retrieval and generation: it operates
on :class:`QueryOutcome` records, so the same code evaluates a real RAG system, a
heuristic baseline, or synthetic data in tests. ``candidate_correct`` is the label
for "if the system emitted its candidate answer, would it be judged correct?" — and
is False by construction for unanswerable queries, since answering them is always
wrong. ``confidence`` is the (possibly calibrated) score used to gate answering.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class QueryOutcome:
    query_id: str
    is_answerable: bool
    candidate_correct: bool
    confidence: float


def _unpack(
    outcomes: list[QueryOutcome],
) -> tuple[NDArray[np.float64], NDArray[np.bool_], NDArray[np.bool_]]:
    if not outcomes:
        raise ValueError("outcomes is empty")
    confidence = np.array([o.confidence for o in outcomes], dtype=np.float64)
    correct = np.array([o.candidate_correct for o in outcomes], dtype=bool)
    answerable = np.array([o.is_answerable for o in outcomes], dtype=bool)
    return confidence, correct, answerable


def expected_calibration_error(
    confidence: NDArray[np.float64] | list[float],
    correct: NDArray[np.bool_] | list[bool],
    n_bins: int = 10,
) -> float:
    """Equal-width-bin ECE: weighted mean gap between confidence and accuracy."""
    conf = np.asarray(confidence, dtype=np.float64)
    acc = np.asarray(correct, dtype=np.float64)
    if conf.shape != acc.shape:
        raise ValueError("confidence and correct must have the same shape")
    n = conf.size
    if n == 0:
        raise ValueError("empty input")

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_idx = np.clip(np.digitize(conf, edges[1:-1]), 0, n_bins - 1)

    ece = 0.0
    for b in range(n_bins):
        mask = bin_idx == b
        count = int(mask.sum())
        if count == 0:
            continue
        ece += (count / n) * abs(acc[mask].mean() - conf[mask].mean())
    return float(ece)


def reliability_curve(
    confidence: NDArray[np.float64] | list[float],
    correct: NDArray[np.bool_] | list[bool],
    n_bins: int = 10,
) -> dict[str, NDArray[np.float64]]:
    """Per-bin mean confidence, accuracy, and count for plotting a reliability diagram."""
    conf = np.asarray(confidence, dtype=np.float64)
    acc = np.asarray(correct, dtype=np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_idx = np.clip(np.digitize(conf, edges[1:-1]), 0, n_bins - 1)

    mean_conf = np.full(n_bins, np.nan)
    mean_acc = np.full(n_bins, np.nan)
    counts = np.zeros(n_bins)
    for b in range(n_bins):
        mask = bin_idx == b
        counts[b] = mask.sum()
        if counts[b]:
            mean_conf[b] = conf[mask].mean()
            mean_acc[b] = acc[mask].mean()
    return {"mean_confidence": mean_conf, "mean_accuracy": mean_acc, "count": counts}


def risk_coverage_curve(
    outcomes: list[QueryOutcome],
) -> dict[str, NDArray[np.float64]]:
    """Risk (error rate among answered) as a function of coverage (fraction answered).

    Answers are ordered by descending confidence; the k-th point answers the k most
    confident queries. Ties are broken arbitrarily, as is standard for empirical AURC.
    """
    confidence, correct, _ = _unpack(outcomes)
    order = np.argsort(-confidence, kind="stable")
    correct_sorted = correct[order].astype(np.float64)
    k = np.arange(1, correct_sorted.size + 1)
    risk = 1.0 - np.cumsum(correct_sorted) / k
    coverage = k / correct_sorted.size
    return {"coverage": coverage, "risk": risk}


def area_under_risk_coverage(outcomes: list[QueryOutcome]) -> float:
    """AURC: mean selective risk over all coverage levels. Lower is better."""
    return float(risk_coverage_curve(outcomes)["risk"].mean())


def confident_wrong_rate(outcomes: list[QueryOutcome], threshold: float) -> float:
    """Fraction of all queries that are answered (confidence >= threshold) yet wrong.

    This is the headline metric: it counts both wrong answers on answerable queries
    and any answer on unanswerable queries (since those are wrong by construction).
    """
    confidence, correct, _ = _unpack(outcomes)
    answered = confidence >= threshold
    return float(np.mean(answered & ~correct))


def selective_metrics_at_threshold(
    outcomes: list[QueryOutcome], threshold: float
) -> dict[str, float]:
    """Coverage, selective risk, confident-wrong rate, and abstention PR at a threshold.

    Abstention precision/recall treat refusing-an-unanswerable as the positive event:
    precision = (abstained & unanswerable) / abstained, recall = (abstained &
    unanswerable) / unanswerable. Undefined ratios return NaN.
    """
    confidence, correct, answerable = _unpack(outcomes)
    answered = confidence >= threshold
    abstained = ~answered
    unanswerable = ~answerable

    n_answered = int(answered.sum())
    n_abstained = int(abstained.sum())
    n_unanswerable = int(unanswerable.sum())

    def _safe(num: float, den: float) -> float:
        if den == 0:
            logger.warning("metric undefined (denominator is 0); returning NaN")
            return float("nan")
        return float(num / den)

    correct_abstentions = float((abstained & unanswerable).sum())
    return {
        "threshold": float(threshold),
        "coverage": n_answered / confidence.size,
        "selective_risk": _safe(float((answered & ~correct).sum()), n_answered),
        "accuracy_on_answered": _safe(float((answered & correct).sum()), n_answered),
        "confident_wrong_rate": float(np.mean(answered & ~correct)),
        "abstention_precision": _safe(correct_abstentions, n_abstained),
        "abstention_recall": _safe(correct_abstentions, n_unanswerable),
    }
