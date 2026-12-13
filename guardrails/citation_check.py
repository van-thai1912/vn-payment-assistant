"""Rule-based citation check of an answer against its numbered context chunks.

Rules (a failure is an Issue with a Vietnamese message that the repair prompt can quote):
1. marker_out_of_range: every [n] in the answer, and every citation id, is between 1 and the
   number of chunks. "[1][2]", "[1, 2]" and "[1-3]" are read as markers; "[^2]" is not.
2. quote_not_found: every citation quote is found in chunk n. Both sides go through the index
   normalization (NFC, lowercase, tone placement, joined thousands) with whitespace flattened;
   outer quotation marks and trailing punctuation of the quote are stripped.
3. sentence_without_marker: a sentence with a digit, or naming a provision (Điều, khoản or điểm
   with an identifier; Thông tư or Nghị định with a number or a name; Luật with a name), carries a
   marker. Exempt since check rules c2, when the caller passes `exempt`
   (guardrails.number_check.question_numbers): a sentence that names no provision or document
   (names_provision) and whose numbers all come from the question, its restored form or today's
   date, such as "Hôm nay là 12/12/2026" or a statement that the documents do not cover "trẻ 16
   tuổi". These are counted as sentences_exempt, not as sentences needing a marker.
4. reference_mismatch: each article (and clause) a sentence names is held by one of the chunks the
   sentence cites: the chunk is that article (with that clause, or the whole article), or its text
   names it (an amending article, a note line). Appendices ("Phụ lục 02") likewise.
5. answer_without_marker (added after the first full run): an answer labelled "full" or
   "partial" cites at least one chunk, so a broken output with nothing to check cannot pass.

Sentences are split at line breaks and at . ! ? … followed by a space; markers right after the
punctuation stay with their sentence.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

from guardrails.references import find_references, reference_spans
from retrieval.text_norm import normalize_index_text

MARKER_RE = re.compile(r"\[(\d+(?:\s*[,;–-]\s*\d+)*)\]")
_END_RE = re.compile(r"[.!?…](?:\s*\[\d+(?:\s*[,;–-]\s*\d+)*\])*(?=\s|$)")
_PROVISION_RE = re.compile(
    r"\b(?:Thông tư|Nghị định|Quyết định)\s+(?:số\s+)?(?:\d|[A-ZĐ])"
    r"|\bLuật\s+(?:số\s+)?(?:\d|[A-ZĐ])"
)
_QUOTE_STRIP = "\"'“”„‘’«»`"


@dataclass
class Sentence:
    text: str  # as written, markers included
    plain: str  # markers removed
    markers: list[int]


@dataclass
class Issue:
    rule: str
    message: str
    detail: dict[str, Any] = field(default_factory=dict)


@dataclass
class CheckReport:
    name: str
    issues: list[Issue]
    stats: dict[str, int]

    @property
    def passed(self) -> bool:
        return not self.issues

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "passed": self.passed,
            "stats": self.stats,
            "issues": [asdict(issue) for issue in self.issues],
        }


def parse_markers(text: str) -> list[int]:
    """The chunk numbers cited in a piece of text, in order ("[1-3]" gives 1, 2, 3)."""
    out: list[int] = []
    for m in MARKER_RE.finditer(text):
        tokens = re.split(r"\s*([,;–-])\s*", m.group(1))
        numbers = [int(t) for t in tokens[::2]]
        seps = tokens[1::2]
        for i, number in enumerate(numbers):
            if i and seps[i - 1] in "–-" and numbers[i - 1] < number <= numbers[i - 1] + 20:
                out.extend(range(numbers[i - 1] + 1, number + 1))
            else:
                out.append(number)
    return out


def strip_markers(text: str) -> str:
    return " ".join(MARKER_RE.sub(" ", text).split())


def split_sentences(answer: str) -> list[Sentence]:
    sentences: list[Sentence] = []
    for line in answer.splitlines():
        start = 0
        pieces = []
        for m in _END_RE.finditer(line):
            pieces.append(line[start : m.end()])
            start = m.end()
        pieces.append(line[start:])
        for piece in pieces:
            # a marker list opening the next piece belongs to the previous sentence
            lead = re.match(r"\s*((?:\[\d+(?:\s*[,;–-]\s*\d+)*\]\s*)+)", piece)
            if lead and sentences and lead.group(1).strip():
                prev = sentences[-1]
                prev.text = f"{prev.text}{lead.group(1).rstrip()}"
                prev.markers += parse_markers(lead.group(1))
                piece = piece[lead.end() :]
            if piece.strip():
                sentences.append(
                    Sentence(piece.strip(), strip_markers(piece), parse_markers(piece))
                )
    return sentences


def needs_marker(plain: str) -> bool:
    """A digit, or a named provision."""
    if re.search(r"\d", plain):
        return True
    if _PROVISION_RE.search(plain):
        return True
    return any(ref.pairs or ref.raw.lower().startswith("điểm") for ref in find_references(plain))


def names_provision(plain: str) -> bool:
    """Does the sentence name a legal provision or document: an article, clause, point or
    appendix (even without its article), a chapter, section or group, a document number, or
    Thông tư/Nghị định/Quyết định/Luật with a number or a name?"""
    return bool(_PROVISION_RE.search(plain)) or bool(reference_spans(plain))


def normalize_quote(text: str) -> str:
    text = text.strip().strip(_QUOTE_STRIP).strip().rstrip(".,;:").strip()
    return " ".join(normalize_index_text(text).split())


def _flat(text: str) -> str:
    return " ".join(normalize_index_text(text).split())


def quote_found(quote: str | None, text: str) -> bool:
    """Is the quote in the chunk text, both normalized as the index normalizes text?"""
    wanted = normalize_quote(quote or "")
    return bool(wanted) and wanted in _flat(text)


_OWN_HEADING = re.compile(r"^\s*(?:điều\s+\d+[a-zđ]?|phụ\s+lục\s+\d+)\s*\.?", re.IGNORECASE)


def referenced_text(text: str) -> str:
    """The parts of a rendered chunk that can name other provisions: the title of its own
    article or appendix (its heading "Điều N." removed) and the body, without the breadcrumb
    path and the status line."""
    lines = text.split("\n")
    title = _OWN_HEADING.sub("", lines[0].rsplit(" > ", 1)[-1]) if lines else ""
    body = [line for line in lines[1:] if not line.startswith("Tình trạng:")]
    return "\n".join([title, *body])


def _chunk_refs(text: str) -> tuple[set[tuple[str, str | None]], set[str]]:
    pairs: set[tuple[str, str | None]] = set()
    appendices: set[str] = set()
    for ref in find_references(referenced_text(text)):
        pairs.update((a.lower(), c.lower() if c else None) for a, c in ref.pairs)
        appendices.update(ref.appendices)
    return pairs, appendices


def chunk_holds(meta: dict[str, Any], text: str, article: str, clause: str | None) -> bool:
    """Is article (clause) this chunk, or named in its text?"""
    article, clause = article.lower(), clause.lower() if clause else None
    own_article = str(meta.get("article") or "").lower()
    own_clause = str(meta.get("clause") or "").lower() or None
    if own_article == article and (clause is None or own_clause in (None, clause)):
        return True
    pairs, _ = _chunk_refs(text)
    named = {a for a, _ in pairs}
    if clause is None:
        return article in named
    return (article, clause) in pairs or (article, None) in pairs


def chunk_holds_appendix(meta: dict[str, Any], text: str, appendix: str) -> bool:
    own = meta.get("appendix")
    if own is not None and str(own).isdigit() and int(own) == int(appendix):
        return True
    _, appendices = _chunk_refs(text)
    return appendix in appendices


def _short(text: str, limit: int = 90) -> str:
    return text if len(text) <= limit else text[: limit - 1] + "…"


def check_citations(
    answer: str,
    citations: Sequence[Any],
    context: Sequence[Any],
    answerability: str | None = None,
    exempt: Callable[[str], bool] | None = None,
) -> CheckReport:
    """`citations`: objects or dicts with id and quote; `context`: chunks with n, text, meta;
    `answerability`, when given, lets rule 5 catch an answer that cites nothing; `exempt`, when
    given, is the marker exemption of rule 3 (a test on a sentence's plain text)."""
    by_n = {chunk.n: chunk for chunk in context}
    count = len(context)
    issues: list[Issue] = []
    stats = {
        "markers": 0,
        "markers_in_range": 0,
        "citations": 0,
        "quotes_found": 0,
        "sentences_needing_marker": 0,
        "sentences_with_marker": 0,
        "sentences_exempt": 0,
        "references": 0,
        "references_consistent": 0,
    }

    markers = parse_markers(answer)
    stats["markers"] = len(markers)
    stats["markers_in_range"] = sum(1 for n in markers if n in by_n)
    if answerability in ("full", "partial") and not markers:
        issues.append(
            Issue(
                "answer_without_marker",
                f'Câu trả lời được đánh dấu answerability "{answerability}" nhưng không dẫn đoạn'
                " nào [n].",
                {"answerability": answerability},
            )
        )
    for n in sorted({n for n in markers if n not in by_n}):
        issues.append(
            Issue(
                "marker_out_of_range",
                f"Dấu trích dẫn [{n}] không có đoạn tương ứng (chỉ có các đoạn [1] đến [{count}]).",
                {"marker": n},
            )
        )

    for citation in citations:
        cid = citation["id"] if isinstance(citation, dict) else citation.id
        quote = citation["quote"] if isinstance(citation, dict) else citation.quote
        stats["citations"] += 1
        if cid not in by_n:
            issues.append(
                Issue(
                    "marker_out_of_range",
                    f"Trích dẫn có id {cid}, nhưng chỉ có các đoạn [1] đến [{count}].",
                    {"citation_id": cid},
                )
            )
            continue
        if quote_found(quote, by_n[cid].text):
            stats["quotes_found"] += 1
            continue
        issues.append(
            Issue(
                "quote_not_found",
                f'Trích dẫn cho [{cid}] không có nguyên văn trong đoạn [{cid}]: "{_short(quote)}".',
                {"citation_id": cid, "quote": quote},
            )
        )

    for sentence in split_sentences(answer):
        cited = [by_n[n] for n in dict.fromkeys(sentence.markers) if n in by_n]
        if needs_marker(sentence.plain):
            if (
                not sentence.markers
                and exempt is not None
                and not names_provision(sentence.plain)
                and exempt(sentence.plain)
            ):
                stats["sentences_exempt"] += 1
                continue  # no marker, so no cited chunk and no reference to check either
            stats["sentences_needing_marker"] += 1
            if sentence.markers:
                stats["sentences_with_marker"] += 1
            else:
                issues.append(
                    Issue(
                        "sentence_without_marker",
                        "Câu có con số hoặc căn cứ pháp lý nhưng không có dấu trích dẫn [n]:"
                        f' "{_short(sentence.plain)}".',
                        {"sentence": sentence.plain},
                    )
                )
        if not cited:
            continue
        for ref in find_references(sentence.plain):
            for article, clause in ref.pairs:
                stats["references"] += 1
                if any(chunk_holds(c.meta, c.text, article, clause) for c in cited):
                    stats["references_consistent"] += 1
                    continue
                named = f"khoản {clause} Điều {article}" if clause else f"Điều {article}"
                marks = "".join(f"[{c.n}]" for c in cited)
                issues.append(
                    Issue(
                        "reference_mismatch",
                        f"Câu nêu {named} nhưng các đoạn được dẫn {marks} không có {named}:"
                        f' "{_short(sentence.plain)}".',
                        {"article": article, "clause": clause, "cited": [c.n for c in cited]},
                    )
                )
            for appendix in ref.appendices:
                stats["references"] += 1
                if any(chunk_holds_appendix(c.meta, c.text, appendix) for c in cited):
                    stats["references_consistent"] += 1
                    continue
                marks = "".join(f"[{c.n}]" for c in cited)
                issues.append(
                    Issue(
                        "reference_mismatch",
                        f"Câu nêu Phụ lục {appendix} nhưng các đoạn được dẫn {marks} không có"
                        f' Phụ lục {appendix}: "{_short(sentence.plain)}".',
                        {"appendix": appendix, "cited": [c.n for c in cited]},
                    )
                )
    return CheckReport("citations", issues, stats)
