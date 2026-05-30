# Selective RAG — Calibrated Abstention for Retrieval-Augmented QA

> **Headline:** cut confident-wrong answers while keeping answer rate high —
> measured with a rigorous eval, not a happy-path demo.

Most RAG write-ups show the system answering questions correctly.
This project measures *when it shouldn't answer at all*.

---

## The problem

A RAG system that always tries to answer will occasionally produce fluent, confident-sounding wrong answers — **confabulations**.
The fix isn't to refuse everything; it's to learn *when* refusal is warranted.
This is the **selective prediction** problem: optimise accuracy on answered queries subject to a coverage constraint.

Two failure modes exist and are easy to conflate:

| Failure | What's happening |
|---|---|
| **Reader abstention** | Context was retrieved but doesn't contain the answer |
| **Retrieval abstention** | The answer isn't in the corpus, or retrieval failed to surface it |

This project tests both, because the retriever operates over the full SQuAD 2.0 corpus (union of all context passages) rather than handing gold paragraphs to the model.
An "unanswerable" query can fail either way — making this a genuine RAG eval.

---

## Architecture

```
SQuAD 2.0 corpus
      │
      ▼
HybridRetriever           ← BM25 (bm25s) + dense (sentence-transformers)
      │                      fused with Reciprocal-Rank Fusion (RRF)
      │  top-k passages
      ▼
RAGGenerator              ← any OpenAI-compatible endpoint
      │                      (Ollama · vLLM · OpenAI · Anthropic proxy)
      │  answer + features
      ▼
ConfidenceCalibrator      ← isotonic / Platt scaling on top of logistic regression
      │                      fuses: retrieval max-score, score margin, top-k mean,
      │                             verbalized confidence, self-consistency agreement
      ▼
Eval harness              ← ECE, reliability diagram, risk–coverage curve, AURC,
                             confident-wrong rate, abstention precision / recall
```

---

## Key metrics

| Metric | What it measures |
|---|---|
| **Confident-wrong rate** | Fraction of *all* queries answered yet wrong — the headline number to drive down |
| **AURC** | Area under the risk–coverage curve — model-level selective risk, lower is better |
| **ECE** | Expected Calibration Error — gap between stated confidence and actual accuracy |
| **Abstention precision / recall** | How well refusals target genuinely unanswerable queries |
| **Risk–coverage curve** | Answer rate vs error rate trade-off across all thresholds |

---

## Confidence signals compared

The calibrator fuses three raw signals; each is also evaluated alone for ablation:

1. **Verbalized confidence** — the model's self-reported integer (0–100), mapped to [0, 1]
2. **Retrieval max-score** — top-1 RRF score from the hybrid retriever
3. **Calibrated** — isotonic/Platt-scaled logistic regression over all five features

The trained calibrator beats each raw signal on ECE and AURC — that gap is the portfolio claim.

---

## Quickstart

### Prerequisites

- Python 3.10+
- [Ollama](https://ollama.com/) (or any OpenAI-compatible endpoint)

```bash
# Install
pip install -e ".[dev]"

# Pull a model (Ollama example)
ollama pull llama3.2

# Run — 200 queries, balanced answerable / unanswerable
python run_experiment.py --model llama3.2 --limit 200

# Re-run analysis + plots without re-generating (no API calls)
python run_experiment.py --analyze-only
```

Outputs land in `experiment_out/`:
- `summary.txt` — three-way metric table
- `reliability_*.png` — reliability diagrams per signal
- `risk_coverage.png` — overlaid risk–coverage curves

### Against OpenAI

```bash
python run_experiment.py \
  --model gpt-4o-mini \
  --base-url https://api.openai.com/v1 \
  --api-key $OPENAI_API_KEY \
  --limit 500
```

---

## All CLI flags

| Flag | Default | Description |
|---|---|---|
| `--model` | `llama3.2` | Model name at the endpoint |
| `--base-url` | `http://localhost:11434/v1` | OpenAI-compatible base URL |
| `--api-key` | `ollama` | API key (ignored by Ollama) |
| `--limit` | all | Max queries, balanced answerable/unanswerable |
| `--n-samples` | `5` | Self-consistency samples per query |
| `--threshold` | `0.5` | Confidence threshold for selective metrics |
| `--train-frac` | `0.4` | Fraction of queries for calibrator training |
| `--results-file` | `results.jsonl` | Where to save / load raw results |
| `--analyze-only` | off | Skip generation; load results and re-run analysis |
| `--out-dir` | `experiment_out` | Output directory for plots and summary |
| `--split` | `validation` | SQuAD split (`train` or `validation`) |

---

## Running tests

```bash
pip install -e ".[dev]"
pytest
```

The test suite runs fully offline (no model endpoint, no network).
Integration tests for the retriever are auto-skipped if `bm25s` / `sentence-transformers` are not installed.

```
test_metrics.py              — ECE, AURC, risk–coverage, abstention PR (hand-computed)
test_retriever_generator.py  — pure-function tests: normalisation, confidence parsing, token-F1
test_retriever_integration.py — HybridRetriever end-to-end (requires bm25s + sentence-transformers)
test_experiment.py           — full analysis pipeline on synthetic JSONL records
```

---

## Project layout

```
selective_rag/
  metrics.py        — QueryOutcome, ECE, AURC, risk–coverage, abstention PR/recall
  calibration.py    — ConfidenceCalibrator (sklearn CalibratedClassifierCV)
  retriever.py      — HybridRetriever (BM25 + dense, RRF fusion)
  generator.py      — RAGGenerator, verbalized confidence, self-consistency, SQuAD judges
  squad_data.py     — SQuAD 2.0 loader, corpus builder
  plots.py          — reliability diagram + risk–coverage curve (matplotlib, headless)

run_experiment.py   — end-to-end orchestrator with CLI
test_*.py           — pytest test suite
pyproject.toml      — dependencies and build config
```

---

## Design notes

**Why own ECE and AURC instead of using a library?**
They're ~15 lines each and are the thing being demonstrated.
A tested hand-rolled implementation reads better in a portfolio than an import.
sklearn handles the harder part — fitting the calibration map without overfitting.

**Why isotonic calibration?**
Isotonic is non-parametric and strictly more expressive than Platt (sigmoid) scaling,
but it needs ~200+ labeled examples to behave. The code falls back to sigmoid automatically
when the training split is smaller.

**Why self-consistency is capped at N=5**
Each query costs N+1 model calls (N samples + 1 confidence query).
At N=5 the agreement signal is already informative; going higher rarely earns its latency cost.
The ablation in the experiment output shows whether it does for your model.

**Why token-F1 ≥ 0.5 as the correctness threshold?**
Standard SQuAD practice. Exact match is too strict for paraphrases; F1 ≥ 0.5 filters out
near-misses while accepting correct answers stated differently.

---

## References

- Geifman & El-Yaniv (2017) — *Selective Prediction in Deep Neural Networks* (AURC)
- Kadavath et al. (2022) — *Language Models (Mostly) Know What They Know* (verbalized confidence)
- Wang et al. (2022) — *Self-Consistency Improves Chain of Thought Reasoning*
- Rajpurkar et al. (2018) — *Know What You Don't Know: Unanswerable Questions for SQuAD*
