"""SQuAD 2.0 data loading and corpus construction.

Downloads the dataset via HuggingFace ``datasets`` on first call; cached
locally after that. The corpus is the deduplicated union of all context
passages so that retrieval can fail independently of answerability — making
this a genuine RAG eval, not a reading-comprehension eval.

A query is *answerable* when SQuAD provides at least one gold answer text.
An unanswerable query has ``is_impossible=True`` in SQuAD 2.0; we keep its
passage in the corpus but there is no correct answer string to retrieve.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)


@dataclass
class LabeledQuery:
    query_id: str
    question: str
    gold_answers: list[str]   # empty for unanswerable
    is_answerable: bool
    # The gold context passage index in the shared corpus (for analysis)
    gold_passage_idx: int


@dataclass
class SquadCorpus:
    passages: list[str]
    queries: list[LabeledQuery]


def load_squad_v2(split: str = "validation") -> SquadCorpus:
    """Load SQuAD 2.0 and return a deduplicated corpus + labeled queries.

    Parameters
    ----------
    split:
        ``"train"`` or ``"validation"``.  The validation set is smaller and
        faster to iterate on during development.
    """
    try:
        from datasets import load_dataset  # type: ignore[import-untyped]
    except ImportError as exc:
        raise ImportError(
            "datasets is required to load SQuAD 2.0: pip install datasets"
        ) from exc

    logger.info("Loading SQuAD 2.0 (%s split)…", split)
    ds = load_dataset("rajpurkar/squad_v2", split=split)

    # Deduplicate passages while preserving insertion order
    passage_to_idx: dict[str, int] = {}
    passages: list[str] = []

    queries: list[LabeledQuery] = []

    for row in ds:
        ctx = row["context"].strip()
        if ctx not in passage_to_idx:
            passage_to_idx[ctx] = len(passages)
            passages.append(ctx)

        gold_answers = [a for a in row["answers"]["text"] if a]
        is_answerable = bool(gold_answers)

        queries.append(
            LabeledQuery(
                query_id=row["id"],
                question=row["question"],
                gold_answers=gold_answers,
                is_answerable=is_answerable,
                gold_passage_idx=passage_to_idx[ctx],
            )
        )

    logger.info(
        "Corpus: %d passages | Queries: %d answerable, %d unanswerable",
        len(passages),
        sum(q.is_answerable for q in queries),
        sum(not q.is_answerable for q in queries),
    )
    return SquadCorpus(passages=passages, queries=queries)
