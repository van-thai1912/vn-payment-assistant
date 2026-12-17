"""The agent's corrective step (Task 9): one extra round per question, at most MAX_ADDED blocks
appended after the retrieved chunks and numbered after them.

The cap fills in this order:
1. Appendix links (no LLM call, at most MAX_APPENDIX_LINKS), only when the question asks how a
   transaction is confirmed (CONFIRMATION_WORDS: xác thực, xác nhận, OTP, mã PIN, sinh trắc học,
   khuôn mặt, ...): the Phụ lục 01 or 03 rows of Thông tư 50/2024 (VBHN) in the context bring the
   Phụ lục 02 or 04 rows of the transaction types their non-empty cells name ("Giao dịch loại B:
   …" that is not "(để trống)"; a cell that splits a type into C1, C2 or C3 still names C).
   The two appendix pairs (01 → 02, 03 → 04) go in the order of their best-ranked row in the
   context, and each pair brings all the types its rows name (Phụ lục 02 has four rows, 04
   three), so a low-ranked row that holds the right type is not cut off by a higher one. A pair
   present only through its confirmation rows brings its other types, and a Phụ lục 04 row
   without a Phụ lục 03 row brings that single row. The rows come from the index by chunk id
   (`#pl02-loai-x`, `#pl04-loai-x`, `#pl03-dong-1`); rows already in the context are skipped.
   Agent version ag2 (Task 10) follows only the rows that fit the question: the card pair (03/04,
   card payments) only when about_card() finds the question is about a card; the account pair
   (01/02) as before. ag2 also keeps FOLLOWUP_SLOTS of the MAX_ADDED slots for the follow-up when
   it will run, so the links fill at most MAX_ADDED - FOLLOWUP_SLOTS (the agent sets the limits).
2. Reference links (no LLM call, at most MAX_REFERENCE_LINKS): clause-level references to
   another article of the same document ("khoản 2 Điều 25", "điểm b khoản 2 Điều 25 Thông tư
   này") in the body of the top REFERENCE_SOURCE_TOP chunks. A reference followed by the name or
   number of another document is skipped, and so are the "Ghi chú" lines. Each target clause is
   read with get_article (tools.articles) and added as a block whose metadata (slug, article,
   clause, kind "clause") lets gold matching and source labels treat it like a chunk. A clause
   already in the context (its own chunk, or its article's single chunk) is skipped.
3. Graded follow-up (documents route only, after the links; the agent runs it): a grader call
   (prompt g1) says whether every part of the question is answered by the context. When it is
   not, one hybrid_noaccent retrieval of the grader's query adds at most MAX_FOLLOWUP new chunks.
   When the grader judges the context complete, nothing is added.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel, Field

from guardrails.references import DOC_NUMBER_RE, find_references
from retrieval.text_norm import nfc, remove_diacritics

MAX_ADDED = 6
MAX_APPENDIX_LINKS = 4
MAX_REFERENCE_LINKS = 2
MAX_FOLLOWUP = 2
FOLLOWUP_SLOTS = 1  # ag2: slots kept for the graded follow-up when it will run
REFERENCE_SOURCE_TOP = 3
APPENDIX_SLUG = "50-2024-tt-nhnn-vbhn"
APPENDIX_PAIRS = {"01": "02", "03": "04"}
PAIR_TYPES = {"01": "ABCD", "03": "EFG"}
# Words of a question that asks how a transaction is confirmed (accent-free, whole words).
CONFIRMATION_WORDS = (
    "xac thuc",
    "xac nhan",
    "otp",
    "ma pin",
    "pin",
    "sinh trac",
    "khuon mat",
    "van tay",
    "fido",
    "token",
    "chu ky dien tu",
    "emv",
    "3ds",
)
# A card question (ag2): "thẻ" as a word in the accented text, unless a matrix-card OTP (a
# confirmation method) or an ID card follows; or one of CARD_WORDS in the accent-free text.
CARD_WORD = re.compile(r"(?<!\w)thẻ(?!\w)(?!\s+(?:ma\s+trận|căn\s+cước))")
CARD_WORDS = ("card", "mastercard", "visa")
TYPE_CELL = re.compile(r"Giao dịch loại ([A-G])\s*:\s*(.*)$")
EMPTY_CELL = "(để trống)"
# After a reference: the name or number of another document ("Nghị định số 52/2024/NĐ-CP").
OTHER_DOCUMENT = re.compile(
    r"^\s*,?\s*(?:của\s+)?(?:thông\s+tư|nghị\s+định|luật|bộ\s+luật|quyết\s+định|văn\s+bản)"
    r"\s+(?:số\s+)?\d",
    re.IGNORECASE,
)
SOURCES = ("appendix_link", "reference_link", "followup")


class GradeOutput(BaseModel):
    complete: bool = Field(description="True when every part of the question is answered")
    missing: str = Field(description="The part of the question no chunk answers, or empty")
    query: str = Field(description="A short search query for the missing part, or empty")


@dataclass
class Addition:
    """A block the corrective step adds: chunk metadata, raw text (breadcrumb first), and why."""

    meta: dict[str, Any]
    text: str
    source: str  # one of SOURCES
    detail: dict[str, Any] = field(default_factory=dict)

    @property
    def chunk_id(self) -> str:
        return str(self.meta.get("chunk_id") or "")


# --- appendix links ---------------------------------------------------------------------------


def asks_confirmation(*texts: str) -> bool:
    """Does the question ask how a transaction is confirmed (the Phụ lục 02/04 second hop)?
    Accent-free word match, so a question typed without diacritics counts too."""
    folded = " " + " ".join(remove_diacritics(nfc(t or "")).lower() for t in texts) + " "
    folded = re.sub(r"[^a-z0-9]+", " ", folded)
    return any(f" {word} " in folded for word in CONFIRMATION_WORDS)


def about_card(*texts: str) -> bool:
    """Is the question about a card payment, the subject of Phụ lục 03/04 (ag2)? "thẻ" as a word in
    the accented question or restored query, not followed by "ma trận" or "căn cước"; or "card",
    "mastercard" or "visa" accent-free. The accented form matters: accent-free "the" is also
    "thể" in "có thể". The understand step restores the diacritics of a question typed without
    them, so its restored query carries the "thẻ"."""
    for text in texts:
        accented = nfc(text or "").lower()
        if CARD_WORD.search(accented):
            return True
        folded = " " + re.sub(r"[^a-z0-9]+", " ", remove_diacritics(accented)) + " "
        if any(f" {word} " in folded for word in CARD_WORDS):
            return True
    return False


def row_types(text: str) -> list[str]:
    """The transaction types an appendix row's non-empty cells name, in order (A-G)."""
    found = []
    for line in text.split("\n")[1:]:
        if line.startswith("(Ban hành kèm theo") or line.startswith("Ghi chú"):
            break
        match = TYPE_CELL.search(line)
        if match and match.group(2).strip() and match.group(2).strip() != EMPTY_CELL:
            found.append(match.group(1))
    return list(dict.fromkeys(found))


def _pair_of(meta: dict[str, Any]) -> str | None:
    """'01' for a Phụ lục 01 or 02 row of 50/2024 (VBHN), '03' for 03 or 04, else None."""
    if meta.get("slug") != APPENDIX_SLUG or meta.get("kind") != "appendix":
        return None
    return {"01": "01", "02": "01", "03": "03", "04": "03"}.get(str(meta.get("appendix") or ""))


def appendix_links(
    context: Sequence[Any],
    nodes: dict[str, Any],
    allowed: Iterable[str] | None = None,
    limit: int = MAX_APPENDIX_LINKS,
    card_pair: bool = True,
) -> list[Addition]:
    """The Phụ lục 02/04 rows the context's appendix rows point to (see the module docstring).
    `context` holds objects with .meta and .text (ContextChunk), in rank order; `nodes` maps
    chunk ids to index nodes (with .metadata and .text); `allowed` limits the targets to the
    chunk ids of the retrieval mode; with card_pair False (ag2, a question not about a card) the
    Phụ lục 03/04 rows are not followed. The caller checks asks_confirmation first."""
    have = {c.meta.get("chunk_id") or getattr(c, "chunk_id", "") for c in context}
    allowed_set = set(allowed) if allowed is not None else None
    rows: dict[str, list[Any]] = {}
    for chunk in context:  # rank order: each pair's rows, best first
        pair = _pair_of(chunk.meta)
        if pair is not None and (card_pair or pair != "03"):
            rows.setdefault(pair, []).append(chunk)
    targets: list[tuple[str, dict[str, Any]]] = []
    for pair, chunks in rows.items():  # pairs in the order of their best-ranked row
        confirm = APPENDIX_PAIRS[pair]
        classifying = [c for c in chunks if str(c.meta.get("appendix")) == pair]
        if classifying:
            letters: list[str] = []
            for chunk in classifying:
                letters += row_types(chunk.text)
            letters = list(dict.fromkeys(letters))
            source = classifying[0].meta.get("chunk_id")
        else:  # only confirmation rows: every type of the pair
            letters = list(PAIR_TYPES[pair])
            source = chunks[0].meta.get("chunk_id")
        for letter in sorted(letters):
            target = f"{APPENDIX_SLUG}#pl{confirm}-loai-{letter.lower()}"
            targets.append((target, {"from": source, "type": letter}))
        if pair == "03" and not classifying:  # Phụ lục 03 has one row: bring it back
            targets.append((f"{APPENDIX_SLUG}#pl03-dong-1", {"from": source, "type": "row"}))
    out: list[Addition] = []
    for target, detail in targets:
        if len(out) >= limit:
            break
        if target in have or target not in nodes:
            continue
        if allowed_set is not None and target not in allowed_set:
            continue
        node = nodes[target]
        node_meta = {k: v for k, v in node.metadata.items() if k != "retrieval"}
        out.append(Addition(node_meta, node.text, "appendix_link", detail))
        have.add(target)
    return out


# --- reference links --------------------------------------------------------------------------


def _body(text: str) -> str:
    """A rendered block's body: no breadcrumb, no "Tình trạng" line, no "Ghi chú" lines."""
    lines = text.split("\n")[1:]
    return "\n".join(line for line in lines if not line.startswith(("Tình trạng:", "Ghi chú")))


def clause_references(text: str, own_article: Any) -> list[tuple[str, str]]:
    """(article, clause) pairs of the same-document, clause-level references to other articles
    in a block's body, in text order."""
    body = _body(text)
    pairs: list[tuple[str, str]] = []
    for ref in find_references(body):
        after = body[ref.end : ref.end + 80]
        if OTHER_DOCUMENT.match(after) or DOC_NUMBER_RE.match(after.strip(" ,")):
            continue
        for article, clause in ref.pairs:
            if clause is None or article == str(own_article):
                continue
            pairs.append((article, clause))
    return list(dict.fromkeys(pairs))


def holds_clause(context: Iterable[Any], slug: str, article: str, clause: str) -> bool:
    """Is that clause already in the context: its own chunk, or its article as one chunk?"""
    for chunk in context:
        meta = chunk.meta
        if meta.get("slug") != slug or str(meta.get("article")) != article:
            continue
        if meta.get("kind") == "article" and not meta.get("part"):
            return True
        if meta.get("kind") == "clause" and str(meta.get("clause")) == clause:
            return True
    return False


def article_block(result: dict[str, Any], doc: dict[str, Any]) -> tuple[dict[str, Any], str]:
    """A get_article result as chunk metadata and text (breadcrumb first)."""
    info = result["document"]
    article, clause = result["article"], result["clause"]
    title = result.get("article_title") or ""
    crumb = f"{info['doc_id']} – {info['title']} > Điều {article}" + (f". {title}" if title else "")
    meta = {
        "chunk_id": f"{info['slug']}#d{article}-k{clause}",
        "slug": info["slug"],
        "doc_id": info["doc_id"],
        "doc_title": info["title"],
        "doc_type": doc.get("doc_type"),
        "doc_status": info["status"],
        "consolidated": bool(doc.get("consolidated")),
        "kind": "clause",
        "article": article,
        "article_title": title,
        "clause": clause,
        "appendix": None,
        "part": None,
        "effective_from": result.get("effective_from"),
        "repealed": result.get("status") == "repealed",
        "amendments": result.get("amendments") or [],
    }
    return meta, f"{crumb}\n{result['text']}"


def reference_links(
    context: Sequence[Any],
    store: Any,
    limit: int = MAX_REFERENCE_LINKS,
    top: int = REFERENCE_SOURCE_TOP,
    extra: Sequence[Any] = (),
) -> list[Addition]:
    """Clauses referenced by the top chunks, read with get_article. `extra`: blocks already
    added in this round (they count as present)."""
    from tools.errors import ToolError

    out: list[Addition] = []
    present = list(context) + list(extra)
    for chunk in list(context)[:top]:
        meta = chunk.meta
        if meta.get("kind") not in ("article", "clause") or not meta.get("slug"):
            continue
        for article, clause in clause_references(chunk.text, meta.get("article")):
            if len(out) >= limit:
                return out
            if holds_clause(present, meta["slug"], article, clause):
                continue
            try:
                result = store.get_article(meta["slug"], article, clause)
            except ToolError:
                continue
            doc = store.docs.get(meta["slug"], {})
            block_meta, text = article_block(result, doc)
            addition = Addition(
                block_meta,
                text,
                "reference_link",
                {"from": meta.get("chunk_id"), "reference": f"khoản {clause} Điều {article}"},
            )
            out.append(addition)
            present.append(addition)
    return out


# --- the link part of a round -----------------------------------------------------------------


def follow_links(
    context: Sequence[Any],
    question: str,
    restored: str,
    nodes: dict[str, Any],
    allowed: Iterable[str] | None,
    store: Any,
    *,
    fit: bool = False,
    budget: int = MAX_ADDED,
) -> tuple[list[Addition], dict[str, Any]]:
    """The appendix links, then the reference links, within `budget` slots: what the agent adds
    before the graded follow-up (the replay in eval.fix_decision runs the same function). With
    `fit` (ag2), the card pair is followed only for a card question. Returns the additions and a
    summary for the record."""
    asks = asks_confirmation(question, restored)
    card = about_card(question, restored) if fit else None
    appendix: list[Addition] = []
    if asks and budget > 0:
        appendix = appendix_links(
            context,
            nodes,
            allowed,
            limit=min(MAX_APPENDIX_LINKS, budget),
            card_pair=card is not False,
        )
    references: list[Addition] = []
    if store is not None and budget - len(appendix) > 0:
        references = reference_links(
            context, store, limit=min(MAX_REFERENCE_LINKS, budget - len(appendix)), extra=appendix
        )
    summary = {
        "rule": "fit" if fit else "all",
        "asks_confirmation": asks,
        "about_card": card,
        "budget": budget,
    }
    return appendix + references, summary


# --- follow-up --------------------------------------------------------------------------------


def followup_picks(
    hits: Sequence[tuple[dict[str, Any], str]],
    present: Sequence[Any],
    limit: int = MAX_FOLLOWUP,
) -> list[Addition]:
    """The first `limit` retrieved chunks not already present (by chunk id, or by the clause a
    linked block holds)."""
    ids = {c.meta.get("chunk_id") for c in present}
    out = []
    for rank, (meta, text) in enumerate(hits, start=1):
        if len(out) >= limit:
            break
        chunk_id = meta.get("chunk_id")
        if chunk_id in ids:
            continue
        slug, article, clause = meta.get("slug"), meta.get("article"), meta.get("clause")
        linked = any(
            c.meta.get("slug") == slug
            and str(c.meta.get("article")) == str(article)
            and str(c.meta.get("clause")) == str(clause)
            for c in present
            if c.meta.get("added_by") == "reference_link"
        )
        if linked and clause is not None:
            continue
        out.append(Addition(meta, text, "followup", {"rank": rank}))
        ids.add(chunk_id)
    return out
