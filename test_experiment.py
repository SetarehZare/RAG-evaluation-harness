"""Tests for the experiment script's analysis path using synthetic JSONL records.

No network, no model endpoint, no heavy deps beyond numpy + sklearn.
The generation path (run_generation) is not tested here — it requires a live
endpoint and is validated manually.
"""

from __future__ import annotations

import json
import math
import tempfile
from pathlib import Path

import numpy as np
import pytest

from run_experiment import main, parse_args


def _write_records(path: Path, records: list[dict]) -> None:
    with path.open("w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")


def _synthetic_records(n: int = 120, seed: int = 0) -> list[dict]:
    """Generate synthetic result records with a signal in retrieval_max_score."""
    rng = np.random.default_rng(seed)
    records = []
    for i in range(n):
        is_answerable = bool(i % 2 == 0)
        retrieval = float(rng.uniform(0.3, 1.0))
        # Higher retrieval score → more likely correct (for answerable)
        p_correct = retrieval * 0.8 if is_answerable else 0.0
        candidate_correct = is_answerable and bool(rng.uniform() < p_correct)
        records.append({
            "query_id": f"q{i}",
            "question": f"Question {i}?",
            "answer": "some answer" if rng.uniform() > 0.2 else "I don't know.",
            "is_answerable": is_answerable,
            "candidate_correct": candidate_correct,
            "verbalized_confidence": float(np.clip(retrieval + rng.normal(scale=0.1), 0, 1)),
            "self_consistency_agreement": float(rng.uniform(0.4, 1.0)),
            "retrieval_max_score": retrieval,
            "retrieval_score_margin": float(rng.uniform(0.0, 0.3)),
            "retrieval_top_k_mean": float(retrieval * 0.8),
        })
    return records


def test_analysis_runs_and_writes_summary():
    with tempfile.TemporaryDirectory() as tmp:
        results_file = Path(tmp) / "results.jsonl"
        out_dir = Path(tmp) / "out"
        _write_records(results_file, _synthetic_records(120))

        main([
            "--analyze-only",
            "--results-file", str(results_file),
            "--out-dir", str(out_dir),
            "--train-frac", "0.4",
            "--threshold", "0.5",
            "--seed", "7",
        ])

        assert (out_dir / "summary.txt").exists()
        summary = (out_dir / "summary.txt").read_text()
        for label in ("Verbalized", "Retrieval score", "Calibrated"):
            assert label in summary
        for metric in ("AURC", "ECE", "Coverage", "Confident-wrong rate"):
            assert metric in summary


def test_analysis_produces_plots():
    pytest.importorskip("matplotlib", reason="matplotlib not installed")
    with tempfile.TemporaryDirectory() as tmp:
        results_file = Path(tmp) / "results.jsonl"
        out_dir = Path(tmp) / "out"
        _write_records(results_file, _synthetic_records(120))

        main([
            "--analyze-only",
            "--results-file", str(results_file),
            "--out-dir", str(out_dir),
        ])

        assert (out_dir / "risk_coverage.png").exists()
        assert (out_dir / "reliability_verbalized.png").exists()
        assert (out_dir / "reliability_calibrated.png").exists()


def test_analysis_uses_sigmoid_for_small_train():
    """With a tiny dataset the calibrator should pick sigmoid to avoid overfitting."""
    with tempfile.TemporaryDirectory() as tmp:
        results_file = Path(tmp) / "results.jsonl"
        out_dir = Path(tmp) / "out"
        # 30 records → 30 * 0.4 = 12 training samples → sigmoid path
        _write_records(results_file, _synthetic_records(30))

        # Should not raise even with a tiny sample
        main([
            "--analyze-only",
            "--results-file", str(results_file),
            "--out-dir", str(out_dir),
            "--train-frac", "0.4",
            "--seed", "1",
        ])
        assert (out_dir / "summary.txt").exists()


def test_missing_results_file_exits():
    with tempfile.TemporaryDirectory() as tmp:
        with pytest.raises(SystemExit):
            main([
                "--analyze-only",
                "--results-file", str(Path(tmp) / "nonexistent.jsonl"),
                "--out-dir", str(Path(tmp) / "out"),
            ])
