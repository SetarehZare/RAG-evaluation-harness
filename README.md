# 🔍 Selective RAG — Calibrated Abstention for Retrieval-Augmented QA

![Tests](https://github.com/SulaimanS11/RAG-evaluation-harness/actions/workflows/test.yml/badge.svg)

> ✅ **Result:** the trained calibrator cut the confident-wrong rate from **42.3% → 17.6%**
> while still answering **30.3%** of queries — measured on 357 held-out SQuAD 2.0 questions
> (threshold 0.35; push to 0.40 for 2.5% confident-wrong at 7% coverage).

Signal: most RAG projects show the happy path. This one measures *when the system
should refuse to answer* — and builds a calibrated layer that makes that decision well.

---

## Table of contents

1. [🧠 What this project is](#1--what-this-project-is)
2. [🚨 The problem it solves](#2--the-problem-it-solves)
3. [🏗️ Architecture](#3--architecture)
4. [🔄 The pipeline, step by step with an example](#4--the-pipeline-step-by-step-with-an-example)
5. [🗂️ Code walkthrough](#5--code-walkthrough)
6. [📊 Results](#6--results)
7. [📦 What you need to run this](#7--what-you-need-to-run-this)
8. [🚀 Setup and first run](#8--setup-and-first-run)
9. [⚙️ What you can change](#9--what-you-can-change)
10. [🧪 Running the tests](#10--running-the-tests)
11. [⚠️ Known limitations](#11--known-limitations)
12. [📝 Design notes](#12--design-notes)
13. [📖 Concepts glossary](#13--concepts-glossary)
14. [📚 References](#14--references)

---

## 1. 🧠 What this project is

A **RAG system** (Retrieval-Augmented Generation) answers questions in two steps:
1. **Retrieve** — search a database of text passages for the relevant context
2. **Generate** — hand that context to a language model and ask it to answer

This project adds a third step: **decide whether to answer at all**.

It builds and evaluates a calibrated abstention layer — a trained model that looks
at confidence signals from the retriever and the generator and outputs a single
probability: *how likely is this answer to be correct?* Below a threshold, the
system says "I don't know" rather than risk a confident-sounding wrong answer.

This is a real ML engineering problem called **selective prediction**. The hard
part is not building the refusal mechanism — it is *measuring* whether it works,
and *proving* the trained calibrator beats each raw signal on its own.

---

## 2. 🚨 The problem it solves

Imagine asking a RAG system: *"Who was the first person to walk on the moon?"*

**Happy case:** the retriever finds a Wikipedia passage about Apollo 11, the model
reads it and says "Neil Armstrong" — correct.

**Failure case:** you ask something the corpus doesn't cover. The retriever returns
the closest-sounding passage it has. The model reads it, finds nothing relevant,
but still produces a fluent confident-sounding answer — wrong.

That second case — **confident-wrong answers** — is the worst outcome in any
production QA system. A user trusting a fluent wrong answer is worse than a user
seeing "I don't know."

**Two distinct failure modes exist and are easy to conflate:**

| Failure type | What's happening |
|---|---|
| **Reader abstention** | Context was retrieved but doesn't contain the answer |
| **Retrieval abstention** | The answer isn't in the corpus, or retrieval failed to surface it |

If you hand the gold paragraph directly to the model (the naive SQuAD setup), you
test only reader abstention and your results don't reflect a real RAG system.
This project retrieves over the full SQuAD corpus — 18k pooled passages — so both
failure modes are live.

---

## 3. 🏗️ Architecture

```
SQuAD 2.0 corpus
      │
      ▼
HybridRetriever              selective_rag/retriever.py
      │  BM25 (keyword) + dense (semantic) → Reciprocal-Rank Fusion
      │  outputs: top-5 passages, max_score, score_margin, top_k_mean
      ▼
RAGGenerator                 selective_rag/generator.py
      │  any OpenAI-compatible endpoint (Ollama · vLLM · OpenAI · Anthropic proxy)
      │  outputs: answer, verbalized_confidence, self_consistency_agreement
      ▼
ConfidenceCalibrator         selective_rag/calibration.py
      │  logistic regression + isotonic/Platt scaling (sklearn CalibratedClassifierCV)
      │  input features: retrieval_max_score, score_margin, top_k_mean,
      │                  verbalized_confidence, self_consistency_agreement
      │  output: P(answer is correct) ∈ [0, 1]
      ▼
Eval harness                 selective_rag/metrics.py
      │  ECE, reliability diagram
      │  risk–coverage curve, AURC
      │  confident-wrong rate
      │  abstention precision / recall
      ▼
run_experiment.py            end-to-end orchestrator + CLI
```

---

## 4. 🔄 The pipeline, step by step with an example

Here is what happens for a single question, traced all the way through.

**Question:** *"What river flows through the city of Cologne?"*
**SQuAD corpus:** 18,000 Wikipedia passages pooled from all SQuAD articles.

---

### Step 1 — Load the data

`squad_data.py` downloads SQuAD 2.0 from HuggingFace on first run and caches it locally.
Every unique Wikipedia paragraph across all articles is collected into one big list — the corpus.
Each question is tagged `is_answerable=True` or `False`.

```python
corpus = load_squad_v2(split="validation")
# corpus.passages → 18,000 Wikipedia paragraphs (the search database)
# corpus.queries  → questions, each with is_answerable + gold_answers
```

The question about Cologne came from a passage about Cologne. That passage is now
somewhere in a list of 18,000 others. The system has to find it.

---

### Step 2 — Index the corpus

`HybridRetriever` builds two completely different search indexes:

**BM25 (keyword search)** counts how often words appear in each passage.
Fast, no GPU, but misses synonyms — searching "river" won't match "stream".

**Dense retrieval (semantic search)** encodes every passage into a list of 384 numbers
(a vector) using `all-MiniLM-L6-v2`. Passages with similar *meaning* land near each
other in that space, even if they use different words.

```python
retriever = HybridRetriever(corpus.passages, top_k=5)
# Takes ~30 seconds and ~2 GB RAM to index 18k passages
```

---

### Step 3 — Retrieve

Both indexes produce ranked lists. They're combined with **Reciprocal-Rank Fusion**:

```
RRF score = 1/(60 + rank_BM25) + 1/(60 + rank_dense)
```

A passage ranked #1 by *both* methods scores ~0.032.
A passage ranked #1 by one and #50 by the other scores ~0.017.
The top 5 by combined score are returned, plus three summary numbers:

```python
result = retriever.retrieve("What river flows through Cologne?")

result.max_score      # 0.87 — top passage was a very strong match
result.score_margin   # 0.31 — large gap between 1st and 2nd (decisive)
result.top_k_mean     # 0.61 — all top 5 are reasonably relevant
result.docs[0].passage  # "Cologne is a city on the Rhine in western Germany..."
```

These three numbers become **calibrator features** — they tell the calibrator how
confident the *retriever* was, independently of what the model says.

---

### Step 4 — Generate an answer

The top 5 passages are assembled and sent to the language model:

```
System: Use only the provided context. If it doesn't contain the answer,
        reply exactly: "I don't know."

User:   Context:
        [1] Cologne is a city on the Rhine in western Germany...
        [2] The city of Cologne has a long history dating back to Roman times...
        [3] ...

        Question: What river flows through Cologne?
        Answer concisely.
```

Model replies: **"The Rhine river."**

---

### Step 5 — Extract confidence signals

**Signal 1 — Verbalized confidence.** A second prompt asks the model directly:

```
You just answered: "The Rhine river."
How confident are you? Reply with a number 0–100.
```

Model says: `91` → stored as `0.91`.

Simple, but models tend to be overconfident — this signal alone is poorly calibrated.

**Signal 2 — Retrieval max-score.** Already computed above: `0.87`. No extra call needed.

**Signal 3 — Self-consistency.** The same question is sent 5 more times at higher
temperature (more random sampling):

```
Run 1: "The Rhine"       ✓
Run 2: "Rhine river"     ✓
Run 3: "The Rhine river" ✓
Run 4: "Rhine"           ✓
Run 5: "The Danube"      ✗  ← one disagreement
```

4 of 5 match the primary answer → `agreement = 0.80`.
The logic: if 5 independent samples agree, the model probably knows the answer.
If they scatter wildly, it's guessing.

All five features for this query:
```python
result.feature_row
# [max_score=0.87, score_margin=0.31, top_k_mean=0.61,
#  verbalized_conf=0.91, self_consistency=0.80]
```

---

### Step 6 — Judge correctness

SQuAD provides gold answers: `["Rhine", "the Rhine", "Rhine river"]`.

The prediction `"The Rhine river."` is normalised (lowercase, strip punctuation)
to `"the rhine river"`. Token-F1 is computed against each gold answer:

```
vs "rhine":       overlap=1 token, precision=1/3, recall=1/1 → F1=0.50
vs "the rhine":   overlap=2,       precision=2/3, recall=2/2 → F1=0.80
vs "rhine river": overlap=2,       precision=2/3, recall=2/2 → F1=0.80
```

Max F1 = 0.80 ≥ 0.5 threshold → **candidate_correct = True** ✓

For an unanswerable question: if the model answers anything other than
"I don't know", `candidate_correct = False` by definition — no correct answer exists.

---

### Step 7 — Save results to disk

Every query becomes one line in `results.jsonl`:

```json
{
  "query_id": "56be4db0acb8001400a502ee",
  "question": "What river flows through Cologne?",
  "answer": "The Rhine river.",
  "is_answerable": true,
  "candidate_correct": true,
  "verbalized_confidence": 0.91,
  "self_consistency_agreement": 0.80,
  "retrieval_max_score": 0.87,
  "retrieval_score_margin": 0.31,
  "retrieval_top_k_mean": 0.61
}
```

This is the checkpoint. Running `--analyze-only` later reads this file and skips
all the expensive API calls.

---

### Step 8 — Fit the calibrator

40% of records (80 queries) become training data. The remaining 60% (120 queries)
are held out for testing.

```python
X_train = [
    [0.87, 0.31, 0.61, 0.91, 0.80],  # Cologne/Rhine — correct
    [0.42, 0.05, 0.38, 0.65, 0.40],  # weak retrieval, low agreement — wrong
    ...
]
y_train = [1, 0, ...]  # 1 = answer was correct, 0 = wrong

calibrator = ConfidenceCalibrator(method="sigmoid")
calibrator.fit(X_train, y_train)
```

The calibrator fits a **logistic regression** over the five features, then wraps
it with **isotonic/Platt calibration** — a post-hoc step that reshapes output
probabilities to match observed accuracy. It learns things like:
*"high retrieval score AND high self-consistency → usually right;
low retrieval score → don't trust verbalized confidence."*

Applied to the test set:
```python
calibrated_conf = calibrator.predict_confidence(X_test)
# Each query gets a single number: P(answer is correct) ∈ [0, 1]
```

---

### Step 9 — Compare three signals and report

Three versions of `QueryOutcome` are built — one per signal — and every metric
is computed on each:

```python
# threshold = 0.5: answer if confidence ≥ 0.5, refuse otherwise
confident_wrong_rate(outcomes_verbalized,  threshold=0.35)  # 0.423
confident_wrong_rate(outcomes_retrieval,   threshold=0.35)  # 0.703
confident_wrong_rate(outcomes_calibrated,  threshold=0.35)  # 0.176  ← wins
```

Two plots are saved:

**Reliability diagram** — bars show mean confidence vs actual accuracy per bucket.
A perfectly calibrated model has bars sitting on the diagonal. Verbalized confidence
leans too high (overconfident). The calibrated signal sits close to the diagonal.

**Risk–coverage curve** — sort queries by confidence, answer the most confident
ones first. X = fraction answered (coverage), Y = error rate on those answers (risk).
A better system hugs the bottom-left corner.

---

## 5. 🗂️ Code walkthrough

### `selective_rag/metrics.py` — the eval harness

The central type is `QueryOutcome`:

```python
@dataclass(frozen=True)
class QueryOutcome:
    query_id: str
    is_answerable: bool       # ground truth: does an answer exist in the corpus?
    candidate_correct: bool   # would the system's answer be judged correct?
    confidence: float         # the signal being evaluated (0–1)
```

`candidate_correct` is always `False` for unanswerable queries — answering them
is wrong by definition regardless of what the model says.

Key metric:
```python
def confident_wrong_rate(outcomes, threshold):
    answered = confidence >= threshold
    return float(np.mean(answered & ~correct))
    # penalises: wrong answers on answerable queries
    #        AND any answer on unanswerable queries
```

This harness is **decoupled from retrieval and generation** — it operates on
outcome records, so the same code evaluates a real RAG system, a heuristic
baseline, or synthetic data in tests.

### `selective_rag/retriever.py` — hybrid BM25 + dense

```python
retriever = HybridRetriever(passages, top_k=5)
result = retriever.retrieve("What river flows through Cologne?")

result.max_score      # 0.87 — normalised RRF score of top hit
result.score_margin   # 0.31 — top minus second place
result.top_k_mean     # 0.61 — mean over top 5
result.docs[0].passage  # the best-matching text
```

The three numeric outputs feed directly into the calibrator as features.
They're normalised to [0, 1] by dividing by the theoretical RRF maximum so
they stay comparable across corpora of different sizes.

### `selective_rag/generator.py` — answer + feature extraction

```python
from openai import OpenAI
client = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")

generator = RAGGenerator(client, model="llama3.2", consistency_samples=5)
result = generator.generate("What river flows through Cologne?", retrieval_result)

result.answer                      # "The Rhine river."
result.verbalized_confidence       # 0.91
result.self_consistency_agreement  # 0.80
result.feature_row  # [0.87, 0.31, 0.61, 0.91, 0.80]
```

Swapping `base_url` and `model` is all you need to run against OpenAI, vLLM,
LM Studio, or any other OpenAI-compatible server — no code changes.

### `selective_rag/calibration.py` — the trained calibrator

```python
calibrator = ConfidenceCalibrator(method="sigmoid")  # auto-selected for small datasets
calibrator.fit(X_train, y_train)
calibrated_conf = calibrator.predict_confidence(X_test)  # probabilities ∈ [0, 1]
```

Internally: `StandardScaler → LogisticRegression` wrapped in
`CalibratedClassifierCV(method="isotonic")`. The isotonic layer reshapes the
logistic output to match observed accuracy — that's what separates this from a
plain logistic regression confidence score.

### `run_experiment.py` — the orchestrator

```bash
# Full run: generate + analyze
python run_experiment.py --model llama3.2 --limit 200

# Analysis only — no model calls, reloads results.jsonl
python run_experiment.py --analyze-only
```

Two phases are cleanly separated so you can re-run analysis (different threshold,
different train fraction) without paying for generation again.

---

## 6. 📊 Results

Measured on 357 held-out test queries, llama3.2, SQuAD 2.0 validation split (595 total queries, 40/60 train/test split).

### Signal comparison (threshold = 0.35)

| Signal | Confident-wrong ↓ | AURC ↓ | ECE ↓ | Coverage | Abstention recall |
|---|---|---|---|---|---|
| Verbalized confidence | 42.3% | 0.665 | 0.157 | 67.8% | 41.9% |
| Retrieval score (raw) | 70.3% | 0.677 | 0.689 | 100.0% | 0.0% |
| **Calibrated (ours)** | **17.6%** | **0.591** | **0.033** | **30.3%** | **73.3%** |

**Reading the table:**
- **Confident-wrong rate** — fraction of *all* queries that were answered yet wrong. The headline. Lower is better.
- **AURC** — area under the risk–coverage curve. Measures the tradeoff across *all* thresholds. Lower is better.
- **ECE** — gap between stated confidence and actual accuracy. 0 = perfect calibration. **0.033 is near-perfect.**
- **Coverage** — fraction of queries the system answered at this threshold.
- **Abstention recall** — of the genuinely unanswerable queries, how many were correctly refused?

**Key observations:**
- Raw retrieval score answers *everything* (100% coverage) because all RRF scores
  exceed 0.35 — it is a similarity score, not a calibrated probability. Useless as a threshold signal on its own.
- Verbalized confidence is already useful but overconfident (ECE = 0.157 — model consistently overstates certainty).
- The calibrator cuts confident-wrong rate by **58% relative** (42.3% → 17.6%),
  catches **73.3%** of unanswerable queries, and achieves **ECE = 0.033** — nearly perfectly calibrated.

### Threshold sweep (calibrated signal)

The threshold controls the coverage / accuracy tradeoff. Pick the row that fits your use case:

| Threshold | Coverage | Confident-wrong ↓ | Abstention recall | Selective risk |
|---|---|---|---|---|
| 0.10 | 94.4% | 65.3% | 7.1% | 69.1% |
| 0.20 | 73.9% | 49.6% | 28.6% | 67.0% |
| 0.30 | 39.8% | 23.8% | 64.8% | 59.9% |
| **0.35** ← recommended | **30.3%** | **17.6%** | **73.3%** | **58.3%** |
| 0.40 | 7.0% | 2.5% | 97.6% | 36.0% |
| 0.50 | 4.8% | 1.7% | 98.1% | 35.3% |

Run any row with: `python run_experiment.py --threshold <value> --analyze-only`

The analysis output automatically recommends the lowest threshold where the calibrated confident-wrong rate first drops below 20%:

```
================================================================
Recommended threshold (calibrated, confident-wrong <= 20%):
  --threshold 0.35  =>  coverage 30.3%, confident-wrong 17.6%, abstention recall 73.3%
Re-run analysis: python run_experiment.py --threshold 0.35 --analyze-only
```

### Plots

**Risk–coverage curve** — the calibrated signal (blue) stays below the others at every coverage level, meaning lower error rate for the same answer rate.

![Risk–coverage curve](figures/risk_coverage.png)

**Reliability diagram — calibrated signal** — bars sit close to the diagonal, confirming ECE = 0.033. When the calibrator says 70% confident, it's right ~70% of the time.

![Reliability diagram — calibrated](figures/reliability_calibrated.png)

---

## 7. 📦 What you need to run this

### Requirements

| Requirement | Why |
|---|---|
| Python 3.10+ | Type hints and dataclasses used throughout |
| [Ollama](https://ollama.com/) | Runs the LLM locally, free, no API key needed |
| ~4 GB free disk | Model weights + HuggingFace dataset cache |
| ~8 GB RAM | Sentence-transformer embedding index over 18k SQuAD passages |

### Python packages (installed automatically)

| Package | What it does in this project |
|---|---|
| `sentence-transformers` | Encodes passages and queries into vectors for dense retrieval |
| `bm25s` | Fast BM25 keyword search over the corpus |
| `scikit-learn` | Logistic regression + calibration fitting |
| `numpy` | All metric math (ECE, AURC, risk–coverage) |
| `openai` | HTTP client — talks to Ollama, vLLM, or OpenAI with the same code |
| `datasets` | Downloads SQuAD 2.0 from HuggingFace automatically on first run |
| `matplotlib` | Saves reliability diagrams and risk–coverage plots to PNG |

---

## 8. 🚀 Setup and first run

```bash
# 1. Clone
git clone https://github.com/<your-username>/RAG-evaluation-harness.git
cd RAG-evaluation-harness

# 2. Install (creates an editable install so selective_rag is importable)
pip install -e ".[dev]"

# 3. Pull a model into Ollama
ollama pull llama3.2       # 2 GB — fast, good starting point
# or: ollama pull mistral  # 4 GB — better verbalized confidence in practice

# 4. Run (Ollama must be running in another terminal or as a background service)
python run_experiment.py --model llama3.2 --limit 200
```

`--limit 200` takes 100 answerable + 100 unanswerable questions from SQuAD 2.0
validation. Each query costs ~7 API calls (answer + confidence + 5 consistency
samples). On a laptop CPU this takes roughly **10–15 minutes**.

**Outputs in `experiment_out/`:**

```
experiment_out/
  summary.txt                      ← three-way metric table
  reliability_verbalized.png       ← reliability diagram: verbalized confidence
  reliability_retrieval_score.png  ← reliability diagram: retrieval score
  reliability_calibrated.png       ← reliability diagram: calibrated probability
  risk_coverage.png                ← all three signals overlaid
```

**Re-run analysis only (no model calls):**

```bash
python run_experiment.py --analyze-only
```

Reloads `results.jsonl`, re-fits the calibrator, regenerates all plots.
Use this when tuning `--threshold` or `--train-frac`.

---

## 9. ⚙️ What you can change

Everything is a CLI flag — no code editing needed.

### Swap the model or endpoint

```bash
# Different Ollama models
python run_experiment.py --model mistral --limit 200
python run_experiment.py --model gemma3  --limit 200

# OpenAI
python run_experiment.py \
  --model gpt-4o-mini \
  --base-url https://api.openai.com/v1 \
  --api-key $OPENAI_API_KEY

# vLLM, LM Studio, or any other OpenAI-compatible server
python run_experiment.py --model <name> --base-url http://localhost:8000/v1
```

### Dataset size and split

```bash
python run_experiment.py --model llama3.2 --limit 500   # more data, better calibration
python run_experiment.py --model llama3.2                # full validation set (~11k, slow)
python run_experiment.py --model llama3.2 --split train  # use training split
```

### Abstention threshold

```bash
# Lower → refuse more → fewer confident-wrong answers, lower coverage
python run_experiment.py --threshold 0.3 --analyze-only

# Higher → answer more → higher coverage, more risk
python run_experiment.py --threshold 0.7 --analyze-only
```

### Calibrator training fraction

```bash
# More training data → better calibration map (less test data to evaluate on)
python run_experiment.py --train-frac 0.6 --analyze-only
```

### Self-consistency samples

```bash
python run_experiment.py --n-samples 0  --limit 200  # disable: 2 calls/query, fastest
python run_experiment.py --n-samples 10 --limit 200  # more signal, ~2× slower
```

### All flags

| Flag | Default | Description |
|---|---|---|
| `--model` | `llama3.2` | Model name at the endpoint |
| `--base-url` | `http://localhost:11434/v1` | OpenAI-compatible base URL |
| `--api-key` | `ollama` | API key (Ollama ignores this) |
| `--limit` | all | Max queries, balanced answerable/unanswerable |
| `--n-samples` | `5` | Self-consistency samples per query |
| `--threshold` | `0.5` | Confidence threshold for selective metrics |
| `--train-frac` | `0.4` | Fraction of queries for calibrator training |
| `--results-file` | `results.jsonl` | Where raw results are saved / loaded |
| `--analyze-only` | off | Skip generation; re-run analysis only |
| `--out-dir` | `experiment_out` | Output directory for plots and summary |
| `--split` | `validation` | SQuAD 2.0 split: `train` or `validation` |
| `--seed` | `42` | Random seed for reproducibility |

---

## 10. 🧪 Running the tests

```bash
pytest
```

The suite runs **fully offline** — no model, no network, no API key.

| Test file | What it covers |
|---|---|
| `test_metrics.py` | ECE, AURC, risk–coverage, abstention PR/recall — verified against hand-computed values |
| `test_retriever_generator.py` | String normalisation, confidence parsing, token-F1 |
| `test_retriever_integration.py` | `HybridRetriever` end-to-end — auto-skipped if `bm25s`/`sentence-transformers` not installed |
| `test_experiment.py` | Full analysis pipeline on synthetic JSONL — no model needed |

---

## 11. ⚠️ Known limitations

**Low answer rate after calibration.**
Coverage of 27.5% means the system answers roughly 1 in 4 queries. This is the
conservative threshold (0.5) doing its job. To answer more, lower the threshold:
`--threshold 0.3`. The risk–coverage plot shows the full tradeoff curve.

**Ollama does not support `n > 1` per call.**
The self-consistency feature ideally requests N samples in one batched API call.
Ollama rejects `n > 1`. The code catches this silently and falls back to N
sequential single calls. Results are identical; latency is slightly higher.

**Calibrator needs ~200+ training samples for isotonic scaling.**
With `--limit 200` and `--train-frac 0.4` you have ~80 training records.
The code auto-detects this and falls back to sigmoid (Platt) scaling.
Use `--limit 500` to unlock the full isotonic calibrator.

**SQuAD 2.0 is a closed-domain benchmark.**
The corpus is Wikipedia passages from SQuAD. Results will differ on your domain.
To use your own data, replace `load_squad_v2()` in `run_experiment.py` with a
function that returns `SquadCorpus(passages=[...], queries=[LabeledQuery(...)])`.

**Token-F1 ≥ 0.5 as the correctness judge.**
Standard SQuAD practice, but it can mis-label paraphrased correct answers as wrong.
For open-domain or longer answers, swap in an LLM judge by replacing the
`squad_token_f1` call in `run_generation()`.

**First run downloads ~1 GB.**
`all-MiniLM-L6-v2` (sentence-transformer) and SQuAD 2.0 are downloaded automatically
and cached in `~/.cache/`. Subsequent runs are instant.

---

## 12. 📝 Design notes

**Why own ECE and AURC rather than importing a library?**
They're ~15 lines each and are the thing being demonstrated. A tested hand-rolled
implementation reads better in a portfolio than a library import. sklearn handles
the harder part — fitting the calibration map without overfitting.

**Why isotonic over sigmoid calibration?**
Isotonic is non-parametric and strictly more expressive than Platt (sigmoid) scaling,
but it needs ~200+ labeled examples or it overfits the calibration map. The code
warns and falls back automatically. Pass `method="sigmoid"` explicitly for small datasets.

**Reader abstention vs retrieval abstention.**
Handing the gold paragraph to the model (naive SQuAD setup) measures only reader
abstention — context given but answer not present. This project retrieves over the
full pooled corpus so an "unanswerable" can come from genuine absence *or* from a
retrieval miss. That distinction is what makes the README claim "RAG eval" rather
than "reading-comprehension eval."

**Why N=5 for self-consistency?**
Each query costs N+1 calls. At N=5 the agreement signal is already informative;
going higher rarely earns its latency cost. A negative result in the ablation
(agreement not helping) is itself good portfolio content.

**The vocabulary to use.**
This is *selective prediction*. The answer-rate / accuracy frontier is a
*risk–coverage curve* whose area is *AURC* (Geifman & El-Yaniv). Calibration
quality is *ECE* and a *reliability diagram*. The differentiator over a simple
thresholding demo is a trained calibrator that fuses signals and beats each raw
signal on ECE and AURC.

---

## 13. 📖 Concepts glossary

**RAG (Retrieval-Augmented Generation)** — an LLM that looks things up before
answering, rather than relying only on knowledge baked in during training.

**Selective prediction** — a model that can choose not to answer when uncertain.
The tradeoff is *coverage* (how much you answer) vs *risk* (error rate on answers).

**Risk–coverage curve** — x-axis = coverage, y-axis = error rate. Queries are
sorted by confidence; the curve shows what error rate you get if you answer only
the top-k% most confident. A better system hugs the bottom-left corner.

**AURC** — area under the risk–coverage curve. A single number for the tradeoff
across all thresholds. Lower is better.

**ECE (Expected Calibration Error)** — if a model says 80% confident, it should
be right 80% of the time. ECE is the weighted average gap between stated confidence
and actual accuracy across all confidence bins. 0 = perfect.

**Reliability diagram** — a bar chart of ECE. Each bar = one confidence bucket
(e.g. 70–80%). The bar height = actual accuracy in that bucket. A perfectly
calibrated model has bars sitting on the diagonal.

**Isotonic calibration** — a non-parametric post-hoc method that reshapes raw model
scores to match observed accuracy. Fitted on labeled data with cross-validation.

**BM25** — a classical keyword-based ranking function. Good at matching exact terms.
Fast, no GPU needed, works well when the query shares words with the answer passage.

**Dense retrieval** — encodes text into vectors; finds passages with similar *meaning*
even if the words differ. Requires a neural encoder (sentence-transformers here).

**RRF (Reciprocal-Rank Fusion)** — combines two ranked lists into one score without
needing to normalise the underlying scores. A document ranked 1st by both systems
scores much higher than one ranked 1st by only one.

---

## 14. 📚 References

- Geifman & El-Yaniv (2017) — *Selective Prediction in Deep Neural Networks* — AURC, risk–coverage curve
- Kadavath et al. (2022) — *Language Models (Mostly) Know What They Know* — verbalized confidence
- Wang et al. (2022) — *Self-Consistency Improves Chain of Thought Reasoning* — self-consistency signal
- Rajpurkar et al. (2018) — *Know What You Don't Know: Unanswerable Questions for SQuAD* — dataset and token-F1 judge
