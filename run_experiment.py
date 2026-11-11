"""End-to-end RAG abstention experiment on SQuAD 2.0.

Usage
-----
# Against Ollama (default):
python run_experiment.py --model llama3.2 --limit 200

# Against OpenAI:
python run_experiment.py --model gpt-4o-mini --base-url https://api.openai.com/v1 --api-key $OPENAI_API_KEY

# Skip generation; re-run analysis + plots from a saved results file:
python run_experiment.py --results-file results.jsonl --analyze-only

# Resume a run that was interrupted partway through:
python run_experiment.py --model llama3.2 --limit 500 --resume

Flags
-----
--model         Model name understood by the endpoint.
--base-url      OpenAI-compatible base URL (default: http://localhost:11434/v1 for Ollama).
--api-key       API key (default: "ollama" which Ollama ignores).
--limit         Max queries to process (subsample, balanced answerable/unanswerable).
--n-samples     Self-consistency samples per query (default: 5).
--threshold     Confidence threshold for reporting selective metrics (default: 0.5).
--train-frac    Fraction of queries for calibrator training (default: 0.4).
--results-file  JSONL file to save/load raw per-query results.
--analyze-only  Skip generation; load --results-file and re-run analysis.
--resume        Skip queries already saved in --results-file; append new results.
--out-dir       Directory for plots and summary (default: ./experiment_out).
--split         SQuAD split to use: train or validation (default: validation).
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import sys
import time
from pathlib import Path

import numpy as np

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="llama3.2")
    p.add_argument("--base-url", default="http://localhost:11434/v1")
    p.add_argument("--api-key", default="ollama")
    p.add_argument("--limit", type=int, default=None, help="Max queries (balanced)")
    p.add_argument("--n-samples", type=int, default=5)
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--train-frac", type=float, default=0.4)
    p.add_argument("--results-file", default="results.jsonl")
    p.add_argument("--analyze-only", action="store_true")
    p.add_argument("--resume", action="store_true",
                   help="Skip queries already saved in --results-file and append new results")
    p.add_argument("--out-dir", default="experiment_out")
    p.add_argument("--split", default="validation", choices=["train", "validation"])
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args(argv)


# ---------------------------------------------------------------------------
# Generation loop
# ---------------------------------------------------------------------------

def run_generation(args: argparse.Namespace, out_path: Path) -> None:
    """Retrieve + generate over the SQuAD corpus; write one JSON record per query."""
    from openai import OpenAI

    from selective_rag.generator import RAGGenerator, is_abstention, squad_token_f1
    from selective_rag.retriever import HybridRetriever
    from selective_rag.squad_data import load_squad_v2

    corpus = load_squad_v2(split=args.split)

    # Balanced subsample
    queries = corpus.queries
    if args.limit:
        rng = random.Random(args.seed)
        answerable = [q for q in queries if q.is_answerable]
        unanswerable = [q for q in queries if not q.is_answerable]
        half = args.limit // 2
        queries = rng.sample(answerable, min(half, len(answerable))) + \
                  rng.sample(unanswerable, min(args.limit - half, len(unanswerable)))
        rng.shuffle(queries)
        logger.info("Subsampled to %d queries (%d answerable, %d unanswerable)",
                    len(queries),
                    sum(q.is_answerable for q in queries),
                    sum(not q.is_answerable for q in queries))

    logger.info("Indexing %d passages…", len(corpus.passages))
    retriever = HybridRetriever(corpus.passages, top_k=5)

    client = OpenAI(base_url=args.base_url, api_key=args.api_key)
    generator = RAGGenerator(client, model=args.model, consistency_samples=args.n_samples)

    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Resume: load IDs already written so we can skip them
    completed_ids: set[str] = set()
    if args.resume and out_path.exists():
        with out_path.open(encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    completed_ids.add(json.loads(line)["query_id"])
        logger.info("Resuming — skipping %d already-completed queries", len(completed_ids))

    file_mode = "a" if args.resume and completed_ids else "w"
    written = 0
    skipped = len(completed_ids)
    with out_path.open(file_mode, encoding="utf-8") as f:
        for i, query in enumerate(queries):
            if query.query_id in completed_ids:
                continue
            try:
                retrieval = retriever.retrieve(query.question)
                result = generator.generate(query.question, retrieval)

                abstained = is_abstention(result.answer)
                if query.is_answerable and not abstained:
                    f1 = squad_token_f1(result.answer, query.gold_answers)
                    candidate_correct = f1 >= 0.5
                else:
                    # Unanswerable: answering is always wrong; abstaining is correct
                    # but we track it via is_answerable/confidence, not candidate_correct
                    candidate_correct = False

                record = {
                    "query_id": query.query_id,
                    "question": query.question,
                    "answer": result.answer,
                    "is_answerable": query.is_answerable,
                    "candidate_correct": candidate_correct,
                    "verbalized_confidence": result.verbalized_confidence,
                    "self_consistency_agreement": result.self_consistency_agreement,
                    "retrieval_max_score": retrieval.max_score,
                    "retrieval_score_margin": retrieval.score_margin,
                    "retrieval_top_k_mean": retrieval.top_k_mean,
                }
                f.write(json.dumps(record) + "\n")
                written += 1

                if (written + skipped) % 20 == 0:
                    logger.info("  %d/%d done (%d new, %d resumed)",
                                written + skipped, len(queries), written, skipped)

            except Exception:
                logger.warning("Query %s failed; skipping", query.query_id, exc_info=True)

    logger.info("Finished — wrote %d new records, %d skipped (already done). File: %s",
                written, skipped, out_path)


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------

def run_analysis(args: argparse.Namespace, results_path: Path, out_dir: Path) -> None:
    """Load saved records, fit calibrator, compare signals, produce plots + summary."""
    from selective_rag.calibration import ConfidenceCalibrator
    from selective_rag.metrics import (
        QueryOutcome,
        area_under_risk_coverage,
        confident_wrong_rate,
        expected_calibration_error,
        reliability_curve,
        risk_coverage_curve,
        selective_metrics_at_threshold,
    )
    from selective_rag.plots import reliability_diagram, risk_coverage_plot

    records = []
    with results_path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))

    if not records:
        logger.error("No records found in %s", results_path)
        sys.exit(1)

    logger.info("Loaded %d records", len(records))

    rng = np.random.default_rng(args.seed)
    indices = np.arange(len(records))
    rng.shuffle(indices)
    n_train = max(1, int(len(records) * args.train_frac))
    train_idx = indices[:n_train]
    test_idx = indices[n_train:]

    # Feature matrix for calibrator: columns match DEFAULT_FEATURES order
    def feature_row(r):
        return [
            r["retrieval_max_score"],
            r["retrieval_score_margin"],
            r["retrieval_top_k_mean"],
            r["verbalized_confidence"],
            r["self_consistency_agreement"],
        ]

    X_train = np.array([feature_row(records[i]) for i in train_idx])
    y_train = np.array([records[i]["candidate_correct"] for i in train_idx], dtype=int)
    X_test = np.array([feature_row(records[i]) for i in test_idx])

    # Calibrator method: isotonic needs ~200+ samples
    method = "isotonic" if n_train >= 200 else "sigmoid"
    # cv must not exceed the minority-class count (sklearn constraint)
    min_class_count = int(np.bincount(y_train).min())
    cv = min(5, min_class_count)
    if cv < 2:
        logger.warning("Too few samples per class (%d) to fit calibrator; skipping", min_class_count)
        # Fall back to raw verbalized confidence for calibrated signal
        calibrated_conf = np.array([records[i]["verbalized_confidence"] for i in test_idx])
    else:
        logger.info("Fitting calibrator (method=%s, n_train=%d, cv=%d)…", method, n_train, cv)
        calibrator = ConfidenceCalibrator(method=method, cv=cv)
        calibrator.fit(X_train, y_train)
        calibrated_conf = calibrator.predict_confidence(X_test)


    def make_outcomes(confidences, label):
        return [
            QueryOutcome(
                query_id=records[i]["query_id"],
                is_answerable=records[i]["is_answerable"],
                candidate_correct=records[i]["candidate_correct"],
                confidence=float(c),
            )
            for i, c in zip(test_idx, confidences)
        ]

    verbalized_conf = np.array([records[i]["verbalized_confidence"] for i in test_idx])
    retrieval_conf = np.array([records[i]["retrieval_max_score"] for i in test_idx])
    test_correct = np.array([records[i]["candidate_correct"] for i in test_idx])

    outcomes_v = make_outcomes(verbalized_conf, "verbalized")
    outcomes_r = make_outcomes(retrieval_conf, "retrieval")
    outcomes_c = make_outcomes(calibrated_conf, "calibrated")

    # Three-way metric table
    thr = args.threshold
    signals = [
        ("Verbalized", outcomes_v, verbalized_conf, test_correct),
        ("Retrieval score", outcomes_r, retrieval_conf, test_correct),
        ("Calibrated", outcomes_c, calibrated_conf, test_correct),
    ]

    from selective_rag.generator import is_abstention as _is_abstention

    out_dir.mkdir(parents=True, exist_ok=True)
    n_answerable = sum(records[i]["is_answerable"] for i in test_idx)
    n_unanswerable = len(test_idx) - n_answerable

    abstained_on_answerable = sum(
        _is_abstention(records[i]["answer"])
        for i in test_idx if records[i]["is_answerable"]
    )
    abstained_on_unanswerable = sum(
        _is_abstention(records[i]["answer"])
        for i in test_idx if not records[i]["is_answerable"]
    )
    n_correct = sum(records[i]["candidate_correct"] for i in test_idx)
    baseline_acc = n_correct / len(test_idx) if test_idx.size else 0.0

    summary_lines = [
        "=" * 64,
        f"Results on {len(test_idx)} test queries (threshold={thr})",
        f"  {n_answerable} answerable  |  {n_unanswerable} unanswerable",
        f"  Baseline accuracy (no abstention): {n_correct}/{len(test_idx)} = {baseline_acc:.1%}",
        f"  Model abstained on {abstained_on_answerable}/{n_answerable} answerable "
        f"({abstained_on_answerable/n_answerable:.0%} false-abstain rate)  |  "
        f"{abstained_on_unanswerable}/{n_unanswerable} unanswerable "
        f"({abstained_on_unanswerable/n_unanswerable:.0%} correct-abstain rate)",
        "=" * 64,
    ]

    for name, outcomes, conf, correct in signals:
        aurc = area_under_risk_coverage(outcomes)
        ece = expected_calibration_error(conf.tolist(), correct.tolist())
        m = selective_metrics_at_threshold(outcomes, thr)
        summary_lines.append(
            f"\n{name}\n"
            f"  AURC (lower=better):        {aurc:.4f}\n"
            f"  ECE  (lower=better):        {ece:.4f}\n"
            f"  Coverage:                   {m['coverage']:.1%}\n"
            f"  Selective risk:             {m['selective_risk']:.1%}\n"
            f"  Confident-wrong rate:       {m['confident_wrong_rate']:.1%}\n"
            f"  Abstention precision:       {m['abstention_precision']:.1%}\n"
            f"  Abstention recall:          {m['abstention_recall']:.1%}"
        )

    # Recommend the threshold where calibrated confident-wrong rate first drops below 20%
    recommendation = ""
    for t in np.arange(0.05, 1.0, 0.05):
        m = selective_metrics_at_threshold(outcomes_c, float(t))
        if m["confident_wrong_rate"] <= 0.20 and m["coverage"] > 0:
            recommendation = (
                f"\n{'=' * 64}\n"
                f"Recommended threshold (calibrated, confident-wrong <= 20%):\n"
                f"  --threshold {t:.2f}  =>  coverage {m['coverage']:.1%}, "
                f"confident-wrong {m['confident_wrong_rate']:.1%}, "
                f"abstention recall {m['abstention_recall']:.1%}\n"
                f"Re-run analysis: python run_experiment.py --threshold {t:.2f} --analyze-only"
            )
            break

    summary_text = "\n".join(summary_lines) + recommendation
    print(summary_text)
    summary_path = out_dir / "summary.txt"
    summary_path.write_text(summary_text, encoding="utf-8")
    logger.info("Summary written to %s", summary_path)

    # Plots
    for name, outcomes, conf, correct in signals:
        slug = name.lower().replace(" ", "_")
        rc = reliability_curve(conf.tolist(), correct.tolist())
        reliability_diagram(
            rc["mean_confidence"],
            rc["mean_accuracy"],
            rc["count"],
            label=name,
            out_path=out_dir / f"reliability_{slug}.png",
        )

    cov_list, risk_list, labels = [], [], []
    for name, outcomes, _, _ in signals:
        curve = risk_coverage_curve(outcomes)
        cov_list.append(curve["coverage"])
        risk_list.append(curve["risk"])
        labels.append(name)

    risk_coverage_plot(cov_list, risk_list, labels, out_path=out_dir / "risk_coverage.png")
    logger.info("Plots written to %s/", out_dir)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main(argv=None) -> None:
    args = parse_args(argv)
    results_path = Path(args.results_file)
    out_dir = Path(args.out_dir)
    _start = time.monotonic()

    if not args.analyze_only:
        run_generation(args, results_path)

    if not results_path.exists():
        logger.error(
            "Results file not found: %s  (run without --analyze-only first)", results_path
        )
        sys.exit(1)

    run_analysis(args, results_path, out_dir)
    elapsed = time.monotonic() - _start
    logger.info("Total runtime: %dm %02ds", int(elapsed // 60), int(elapsed % 60))


if __name__ == "__main__":
    main()
