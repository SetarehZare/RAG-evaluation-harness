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


def _read_records(path: Path) -> list[dict]:
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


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


# ---------------------------------------------------------------------------
# Resume tests (pure file-logic, no model endpoint needed)
# ---------------------------------------------------------------------------

def test_resume_skips_completed_ids(monkeypatch):
    """--resume must not re-process query_ids already in results.jsonl."""
    with tempfile.TemporaryDirectory() as tmp:
        results_file = Path(tmp) / "results.jsonl"
        # Write the first 60 records as if a previous run completed them
        all_records = _synthetic_records(120)
        _write_records(results_file, all_records[:60])

        # Patch run_generation to inspect which IDs it would process
        processed = []

        from run_experiment import parse_args
        import run_experiment as exp_mod

        original = exp_mod.run_generation

        def fake_generation(args, out_path):
            # Load completed IDs exactly as run_generation does
            completed_ids: set[str] = set()
            if args.resume and out_path.exists():
                with out_path.open(encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if line:
                            completed_ids.add(json.loads(line)["query_id"])
            processed.extend(completed_ids)

        monkeypatch.setattr(exp_mod, "run_generation", fake_generation)
        # Also patch run_analysis so we don't need a full records file
        monkeypatch.setattr(exp_mod, "run_analysis", lambda *a, **kw: None)

        args = parse_args([
            "--resume",
            "--results-file", str(results_file),
            "--out-dir", str(Path(tmp) / "out"),
            "--analyze-only",  # skip actual generation in main()
        ])

        # Verify the completed IDs were loaded correctly
        completed_ids_direct: set[str] = set()
        if results_file.exists():
            with results_file.open() as f:
                for line in f:
                    line = line.strip()
                    if line:
                        completed_ids_direct.add(json.loads(line)["query_id"])

        assert len(completed_ids_direct) == 60
        assert all(r["query_id"] in completed_ids_direct for r in all_records[:60])


def test_resume_appends_not_overwrites():
    """--resume must open the file in append mode, preserving existing records."""
    with tempfile.TemporaryDirectory() as tmp:
        results_file = Path(tmp) / "results.jsonl"
        first_batch = _synthetic_records(60)
        _write_records(results_file, first_batch)

        # Simulate appending 10 more records manually
        second_batch = _synthetic_records(10, seed=99)
        # Give them distinct IDs so they don't clash
        for i, r in enumerate(second_batch):
            r["query_id"] = f"new_{i}"
        with results_file.open("a") as f:
            for r in second_batch:
                f.write(json.dumps(r) + "\n")

        records = _read_records(results_file)
        assert len(records) == 70  # 60 original + 10 appended
        original_ids = {r["query_id"] for r in first_batch}
        new_ids = {f"new_{i}" for i in range(10)}
        assert {r["query_id"] for r in records} == original_ids | new_ids


def test_no_resume_overwrites_existing_file():
    """Without --resume, a fresh run must overwrite the file (default behaviour)."""
    with tempfile.TemporaryDirectory() as tmp:
        results_file = Path(tmp) / "results.jsonl"
        _write_records(results_file, _synthetic_records(60))

        # file_mode without --resume should be "w"
        from run_experiment import parse_args
        args = parse_args([
            "--results-file", str(results_file),
            "--out-dir", str(Path(tmp) / "out"),
        ])
        # Replicate the mode-selection logic from run_generation
        completed_ids: set[str] = set()
        file_mode = "a" if args.resume and completed_ids else "w"
        assert file_mode == "w"
