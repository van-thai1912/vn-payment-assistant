"""Relevance matching and ranking metrics for the retrieval evaluation.

Gold items take one of three forms:
- {"slug", "article", "clause"}, where clause may be null (the whole article);
- {"slug", "appendix"};
- {"slug", "note"}, the note chunk's id suffix, e.g. "fn50" or "amended-by-436-2026-nd-cp".

Relevance is judged at article level, the same way for both chunkings:
- Structured chunks:
  - an article gold matches an article or clause chunk of that article when the clause matches
    or is missing on either side;
  - an appendix gold matches that appendix's chunks;
  - a note gold matches that note chunk.
- Fixed windows ("units" lists what each one covers):
  - a gold (N, null) matches a window that covers any unit of article N (heading, intro or any
    clause);
  - a gold (N, M) matches only a window that covers (N, M);
  - appendix and note golds match a window that covers that appendix or note.
- An appendix gold with an "evidence" phrase (copied from the appendix body) matches only the
  chunks or windows of that appendix whose text contains the phrase, whitespace-normalized: an
  appendix is split into parts, and only some of them hold the row the question needs. That
  check needs the chunk text in the metadata ("text"). The other forms ignore evidence.

Metrics use each gold item's rank: the rank of the first chunk that matches it, or None when
none of the top k does.
- Hit@k: some gold item is in the top k.
- Recall@k: the share of gold items in the top k.
- MRR@k: 1 / the best rank.
- nDCG@k: per gold item, the sum of 1/log2(1 + rank), divided by the ideal (gold items at ranks
  1..|G|) and capped at 1. A chunk that covers several gold items counts for each of them.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np

HIT_KS = (1, 3, 5, 10)
RECALL_KS = (5, 10)
TOP_N = 10


def gold_form(item: dict[str, Any]) -> str:
    if item.get("note"):
        return "note"
    if item.get("appendix"):
        return "appendix"
    return "article"


def note_id(meta: dict[str, Any]) -> str | None:
    chunk_id = meta.get("chunk_id") or ""
    return chunk_id.split("#", 1)[1] if meta.get("kind") == "note" and "#" in chunk_id else None


def _text(value: Any) -> str | None:
    return None if value is None else str(value)


def flat(text: str) -> str:
    """Whitespace-normalized text: runs of spaces and line breaks become one space."""
    return " ".join(text.split())


def holds_evidence(meta: dict[str, Any], gold: dict[str, Any]) -> bool:
    """True when the gold has no evidence phrase or the chunk text contains it."""
    evidence = gold.get("evidence")
    if not evidence:
        return True
    text = meta.get("text")
    if text is None:
        raise ValueError(f"matching {gold!r} by its evidence needs the chunk text")
    return flat(evidence) in flat(text)


def matches(meta: dict[str, Any], gold: dict[str, Any]) -> bool:
    """Does the chunk with this metadata (and, for appendix gold with evidence, text) match the
    gold item?"""
    if meta.get("slug") != gold["slug"]:
        return False
    form = gold_form(gold)
    if meta.get("kind") == "fixed":
        units = meta.get("units") or []
        if form == "note":
            return any(u.get("note") == gold["note"] for u in units)
        if form == "appendix":
            covers = any(u.get("appendix") == _text(gold["appendix"]) for u in units)
            return covers and holds_evidence(meta, gold)
        article, clause = _text(gold["article"]), _text(gold.get("clause"))
        return any(
            u.get("article") == article and (clause is None or u.get("clause") == clause)
            for u in units
        )
    if form == "note":
        return note_id(meta) == gold["note"]
    if form == "appendix":
        part = meta.get("kind") == "appendix" and meta.get("appendix") == _text(gold["appendix"])
        return part and holds_evidence(meta, gold)
    if meta.get("kind") not in ("article", "clause"):
        return False
    if meta.get("article") != _text(gold["article"]):
        return False
    clause = _text(gold.get("clause"))
    return clause is None or meta.get("clause") is None or meta.get("clause") == clause


def gold_ranks(
    ranked: Sequence[dict[str, Any]], gold: Sequence[dict[str, Any]], k: int = TOP_N
) -> list[int | None]:
    """For each gold item, the 1-based rank of the first matching chunk in the top k."""
    ranks: list[int | None] = []
    for item in gold:
        rank = next((i for i, meta in enumerate(ranked[:k], start=1) if matches(meta, item)), None)
        ranks.append(rank)
    return ranks


def _within(ranks: Iterable[int | None], k: int) -> list[int]:
    return [r for r in ranks if r is not None and r <= k]


def hit_at(ranks: Sequence[int | None], k: int) -> float:
    return 1.0 if _within(ranks, k) else 0.0


def recall_at(ranks: Sequence[int | None], k: int) -> float:
    return len(_within(ranks, k)) / len(ranks) if ranks else 0.0


def mrr_at(ranks: Sequence[int | None], k: int = TOP_N) -> float:
    found = _within(ranks, k)
    return 1.0 / min(found) if found else 0.0


def ndcg_at(ranks: Sequence[int | None], k: int = TOP_N) -> float:
    if not ranks:
        return 0.0
    dcg = sum(1.0 / math.log2(1 + r) for r in _within(ranks, k))
    ideal = sum(1.0 / math.log2(1 + j) for j in range(1, min(len(ranks), k) + 1))
    return min(1.0, dcg / ideal)


def question_metrics(ranks: Sequence[int | None]) -> dict[str, float]:
    row = {f"hit@{k}": hit_at(ranks, k) for k in HIT_KS}
    row.update({f"recall@{k}": recall_at(ranks, k) for k in RECALL_KS})
    row["mrr@10"] = mrr_at(ranks, 10)
    row["ndcg@10"] = ndcg_at(ranks, 10)
    return row


def mean_metrics(rows: Sequence[dict[str, float]]) -> dict[str, float]:
    if not rows:
        return {}
    return {key: round(sum(r[key] for r in rows) / len(rows), 4) for key in rows[0]}


def percentile(values: Sequence[float], q: float) -> float | None:
    return round(float(np.percentile(values, q)), 2) if len(values) else None
