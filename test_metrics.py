import math

import numpy as np
import pytest

from selective_rag.calibration import ConfidenceCalibrator
from selective_rag.metrics import (
    QueryOutcome,
    area_under_risk_coverage,
    confident_wrong_rate,
    expected_calibration_error,
    risk_coverage_curve,
    selective_metrics_at_threshold,
)


def _outcomes(rows):
    # rows: (is_answerable, candidate_correct, confidence)
    return [
        QueryOutcome(query_id=str(i), is_answerable=a, candidate_correct=c, confidence=p)
        for i, (a, c, p) in enumerate(rows)
    ]


def test_ece_perfectly_calibrated_is_zero():
    # All conf 0.5, exactly half correct -> single bin, acc == conf.
    ece = expected_calibration_error([0.5, 0.5, 0.5, 0.5], [1, 1, 0, 0])
    assert ece == pytest.approx(0.0, abs=1e-9)


def test_ece_fully_overconfident():
    # Conf 0.9 on items that are all wrong -> gap of 0.9.
    ece = expected_calibration_error([0.9, 0.9], [0, 0])
    assert ece == pytest.approx(0.9, abs=1e-9)


def test_aurc_known_case():
    # Confidences strictly ordered; two correct then two wrong.
    # prefix risks: 0, 0, 1/3, 2/4 -> mean = 0.208333...
    outcomes = _outcomes(
        [(True, True, 0.9), (True, True, 0.8), (True, False, 0.7), (True, False, 0.6)]
    )
    assert area_under_risk_coverage(outcomes) == pytest.approx(0.208333, abs=1e-5)


def test_risk_coverage_endpoints():
    outcomes = _outcomes([(True, True, 0.9), (True, False, 0.1)])
    curve = risk_coverage_curve(outcomes)
    assert curve["coverage"][-1] == pytest.approx(1.0)
    assert curve["risk"][0] == pytest.approx(0.0)  # most confident is correct
    assert curve["risk"][-1] == pytest.approx(0.5)  # one of two wrong overall


def test_confident_wrong_counts_unanswerable_answers():
    # Answered an unanswerable (wrong) + answered a wrong answerable; one correct.
    outcomes = _outcomes(
        [(False, False, 0.9), (True, False, 0.8), (True, True, 0.95), (True, True, 0.2)]
    )
    # threshold 0.5: first three answered, two of them wrong -> 2/4.
    assert confident_wrong_rate(outcomes, 0.5) == pytest.approx(0.5)


def test_abstention_precision_recall():
    outcomes = _outcomes(
        [
            (False, False, 0.1),  # unanswerable, correctly abstained at 0.5
            (False, False, 0.9),  # unanswerable, wrongly answered
            (True, True, 0.2),  # answerable, abstained (hurts precision)
            (True, True, 0.8),  # answerable, answered
        ]
    )
    m = selective_metrics_at_threshold(outcomes, 0.5)
    # Abstained: items 0 and 2. Of those, one is unanswerable.
    assert m["abstention_precision"] == pytest.approx(0.5)
    # Unanswerable: items 0 and 1. We abstained on one.
    assert m["abstention_recall"] == pytest.approx(0.5)
    assert m["coverage"] == pytest.approx(0.5)


def test_metrics_undefined_returns_nan():
    outcomes = _outcomes([(True, True, 0.9), (True, True, 0.8)])
    # threshold 0.0 -> nothing abstained -> abstention precision undefined.
    m = selective_metrics_at_threshold(outcomes, 0.0)
    assert math.isnan(m["abstention_precision"])


def test_calibrator_smoke():
    rng = np.random.default_rng(0)
    n = 400
    # One informative feature: higher -> more likely correct.
    signal = rng.normal(size=n)
    noise = rng.normal(size=n, scale=0.5)
    X = np.column_stack([signal, noise])
    p = 1.0 / (1.0 + np.exp(-2.0 * signal))
    y = (rng.uniform(size=n) < p).astype(int)

    cal = ConfidenceCalibrator(method="sigmoid", cv=3).fit(X, y)
    out = cal.predict_confidence(X)
    assert out.shape == (n,)
    assert np.all((out >= 0.0) & (out <= 1.0))
    # Calibrated confidence should track the informative feature.
    assert np.corrcoef(out, signal)[0, 1] > 0.5


def test_calibrator_rejects_single_class():
    X = np.zeros((10, 2))
    with pytest.raises(ValueError):
        ConfidenceCalibrator().fit(X, np.zeros(10, dtype=int))
