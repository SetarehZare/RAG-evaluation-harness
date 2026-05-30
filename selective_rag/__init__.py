"""selective_rag — calibrated abstention layer for retrieval-augmented QA.

Import the submodules directly for full control, or use this package-level
namespace for the most common types and functions.

Heavy optional dependencies (openai, sentence-transformers, bm25s, datasets,
matplotlib) are imported lazily inside their respective submodules so that
``import selective_rag`` succeeds in any environment.
"""

from selective_rag.calibration import DEFAULT_FEATURES, ConfidenceCalibrator
from selective_rag.metrics import (
    QueryOutcome,
    area_under_risk_coverage,
    confident_wrong_rate,
    expected_calibration_error,
    reliability_curve,
    risk_coverage_curve,
    selective_metrics_at_threshold,
)

__all__ = [
    # metrics + core types — always available (numpy + sklearn only)
    "QueryOutcome",
    "expected_calibration_error",
    "reliability_curve",
    "risk_coverage_curve",
    "area_under_risk_coverage",
    "confident_wrong_rate",
    "selective_metrics_at_threshold",
    "ConfidenceCalibrator",
    "DEFAULT_FEATURES",
]
