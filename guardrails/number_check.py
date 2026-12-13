"""Rule-based number check: every number in an answer must appear, with its unit, in the chunks
its sentence cites or in the question.

Extraction (extract_numbers), in this order, each match blanked before the next step:
1. citation markers [n] and footnote markers [^n] are removed; legal references, appendix,
   chapter, section and group numbers and document numbers are blanked (guardrails.references),
   so "khoản 2, 3 Điều 12" or "40/2024/TT-NHNN" are not read as amounts or counts; list numbering
   such as "(1)" or "1." at the start of a line is blanked too;
2. number words in parentheses after digits are dropped: "100 (một trăm) triệu" -> "100 triệu";
3. dates: "01/7/2026", "ngày 01 tháng 7 năm 2026" (both -> 2026-07-01), "tháng 7/2026" or
   "tháng 7 năm 2026" (a month), "ngày 01/7" (day and month), "năm 2026" (a year), "tháng 7";
   other "N/YYYY" tokens are document numbers and are blanked;
4. amounts: digits with nghìn/ngàn, triệu, tỷ/tỉ, "tr" or "k", and/or đồng, VND, VNĐ or đ. "." is
   the thousands separator and "," the decimal point (Vietnamese usage), so 100.000.000 đồng,
   100 triệu đồng and 100 (một trăm) triệu đồng are the same amount, and "1,5 tỷ" is 1.5e9 đồng;
5. percentages ("0,5%", "5 phần trăm");
6. durations: ngày làm việc, ngày, tháng, năm, giờ, phút, giây, tuần, quý ("07 ngày làm việc");
7. counts: digits before a counting noun (lần, ký tự, chữ số, khách hàng, tuổi, ...);
8. any other number.
Leading zeros do not matter ("08" = 8).

Matching (check_numbers): a mention is supported when a mention of the same kind and value (and
unit, for durations and counts) appears in the sentence's cited chunks, in the question (or its
restored form), or is today's date. A coarser date is supported by a finer one ("tháng 7/2026" by
"01/07/2026"), never the reverse. A bare number is supported when the same number appears anywhere
in those texts. When a sentence has no marker, all chunks cited in the answer are used (the
citation check reports the missing marker).

question_numbers() gives the citation check its marker exemption (check rules c2): a sentence
whose numbers all come from the question, its restored form, or are today's full date.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import date
from typing import Any

from guardrails.citation_check import (
    CheckReport,
    Issue,
    parse_markers,
    split_sentences,
    strip_markers,
)
from guardrails.references import blank, reference_spans
from retrieval.text_norm import nfc

SCALES = {"nghìn": 1e3, "ngàn": 1e3, "k": 1e3, "triệu": 1e6, "tr": 1e6, "tỷ": 1e9, "tỉ": 1e9}
DURATION_UNITS = ("ngày làm việc", "ngày", "tháng", "năm", "giờ", "phút", "giây", "tuần", "quý")
COUNT_NOUNS = (
    "ký tự",
    "chữ số",
    "lần",
    "ví điện tử",
    "ví",
    "tài khoản",
    "khách hàng",
    "tổ chức",
    "giao dịch",
    "tuổi",
    "người",
    "loại",
    "bước",
    "yếu tố",
    "thiết bị",
    "ngân hàng",
    "văn bản",
    "trường hợp",
    "hình thức",
    "phương thức",
    "kênh",
    "số",
)
_NUMBER = r"\d{1,3}(?:\.\d{3})+(?:,\d+)?|\d+(?:[.,]\d+)?"
_DATE_FULL = re.compile(r"(?<![\d/])(\d{1,2})/(\d{1,2})/(\d{4})(?![\d/])")
_DATE_WORDS = re.compile(
    r"ngày\s+(\d{1,2})\s+tháng\s+(\d{1,2})\s+năm\s+(\d{4})(?!\d)", re.IGNORECASE
)
_MONTH_YEAR = re.compile(r"tháng\s+(\d{1,2})\s*(?:/|năm)\s*(\d{4})(?!\d)", re.IGNORECASE)
_DAY_MONTH = re.compile(r"ngày\s+(\d{1,2})/(\d{1,2})(?![\d/])", re.IGNORECASE)
_YEAR = re.compile(r"năm\s+(\d{4})(?!\d)", re.IGNORECASE)
_MONTH = re.compile(r"tháng\s+(\d{1,2})(?![\d/]|\s*(?:/|năm))", re.IGNORECASE)
_SLASH_TOKEN = re.compile(r"(?<![\w/])\d{1,4}/\d{4}(?![\w/])")
_PAREN_WORDS = re.compile(r"(\d[\d.,]*)\s*\(\s*[^\W\d_][^()\d]{0,40}\)")
_LIST_NUMBER = re.compile(r"(?m)^\s*\(?\d{1,2}[.)](?=\s)|\(\d{1,2}\)")
_MARKERS = re.compile(r"\[\^?\d+(?:\s*[,;–-]\s*\d+)*\]")
_MONEY = re.compile(
    rf"(?<![\w.,])(?P<num>{_NUMBER})\s*(?P<scale>nghìn|ngàn|triệu|tỷ|tỉ|tr(?!\w)|k(?!\w))?"
    r"\s*(?P<cur>đồng|VNĐ|VND|đ(?!\w))?",
    re.IGNORECASE,
)
_PERCENT = re.compile(rf"(?<![\w.,])(?P<num>{_NUMBER})\s*(?:%|phần\s+trăm)", re.IGNORECASE)
_DURATION = re.compile(
    rf"(?<![\w.,])(?P<num>\d+)\s*(?P<unit>{'|'.join(DURATION_UNITS)})(?!\w)", re.IGNORECASE
)
_COUNT = re.compile(
    rf"(?<![\w.,])(?P<num>\d+)\s+(?P<unit>{'|'.join(COUNT_NOUNS)})(?!\w)", re.IGNORECASE
)
_BARE = re.compile(rf"(?<![\w.,])(?:{_NUMBER})(?![\w])")


@dataclass(frozen=True)
class Mention:
    kind: str  # date, money, percent, duration, count, number
    value: Any  # a float, or (year, month, day) for dates, None where a part is missing
    unit: str = ""
    raw: str = ""


def parse_number(text: str) -> float:
    """Vietnamese digits: '100.000.000' -> 1e8, '1,5' -> 1.5, '08' -> 8.0, '1.5' -> 1.5."""
    if re.fullmatch(r"\d{1,3}(?:\.\d{3})+(?:,\d+)?", text):
        return float(text.replace(".", "").replace(",", "."))
    return float(text.replace(",", "."))


def _consume(text: str, pattern: re.Pattern, build) -> tuple[str, list[Mention]]:
    mentions: list[Mention] = []
    spans: list[tuple[int, int]] = []
    for m in pattern.finditer(text):
        mention = build(m)
        if mention is not None:
            raw = " ".join(mention.raw.split())  # blanked spans leave runs of spaces
            mentions.append(Mention(mention.kind, mention.value, mention.unit, raw))
            spans.append((m.start(), m.end()))
    return blank(text, spans), mentions


def _date(y: str | None, m: str | None, d: str | None, raw: str) -> Mention | None:
    year = int(y) if y else None
    month = int(m) if m else None
    day = int(d) if d else None
    if month is not None and not 1 <= month <= 12:
        return None
    if day is not None and not 1 <= day <= 31:
        return None
    return Mention("date", (year, month, day), raw=raw)


def _money(m: re.Match) -> Mention | None:
    scale, currency = m.group("scale"), m.group("cur")
    if not scale and not currency:
        return None
    base = parse_number(m.group("num"))
    value = base * SCALES.get((scale or "").lower(), 1.0)
    return Mention("money", value, "đồng", m.group(0).strip())


def extract_numbers(text: str) -> list[Mention]:
    """The number mentions of a text (see the module docstring for the rules)."""
    text = nfc(text)
    text = _MARKERS.sub(lambda m: " " * len(m.group(0)), text)
    text = blank(text, reference_spans(text))
    text = _LIST_NUMBER.sub(lambda m: " " * len(m.group(0)), text)
    text = _PAREN_WORDS.sub(lambda m: m.group(1) + " " * (len(m.group(0)) - len(m.group(1))), text)
    found: list[Mention] = []
    steps = [
        (_DATE_WORDS, lambda m: _date(m.group(3), m.group(2), m.group(1), m.group(0))),
        (_DATE_FULL, lambda m: _date(m.group(3), m.group(2), m.group(1), m.group(0))),
        (_MONTH_YEAR, lambda m: _date(m.group(2), m.group(1), None, m.group(0))),
        (_DAY_MONTH, lambda m: _date(None, m.group(2), m.group(1), m.group(0))),
        (_YEAR, lambda m: _date(m.group(1), None, None, m.group(0))),
        (_MONTH, lambda m: _date(None, m.group(1), None, m.group(0))),
        (_SLASH_TOKEN, lambda m: Mention("document", m.group(0))),
        (_PERCENT, lambda m: Mention("percent", parse_number(m.group("num")), "%", m.group(0))),
        (_MONEY, _money),
        (
            _DURATION,
            lambda m: Mention(
                "duration", float(m.group("num")), m.group("unit").lower(), m.group(0)
            ),
        ),
        (
            _COUNT,
            lambda m: Mention("count", float(m.group("num")), m.group("unit").lower(), m.group(0)),
        ),
        (_BARE, lambda m: Mention("number", parse_number(m.group(0)), raw=m.group(0))),
    ]
    for pattern, build in steps:
        text, mentions = _consume(text, pattern, build)
        found += mentions
    return [m for m in found if m.kind != "document"]


def numbers_in(text: str) -> set[float]:
    """Every number written in a text, after removing markers (for bare-number matching)."""
    text = _MARKERS.sub(" ", nfc(text))
    return {parse_number(n) for n in re.findall(_NUMBER, text)} | {
        float(n) for n in re.findall(r"\d+", text)
    }


def _same(a: float, b: float) -> bool:
    return abs(a - b) <= 1e-9 * max(1.0, abs(a), abs(b))


def supported(mention: Mention, sources: Sequence[Mention], numbers: set[float]) -> bool:
    if mention.kind == "number":
        return any(_same(mention.value, n) for n in numbers)
    for s in sources:
        if s.kind != mention.kind:
            continue
        if mention.kind == "date":
            parts = zip(mention.value, s.value, strict=True)
            if all(m is None or (v is not None and v == m) for m, v in parts):
                return True
        elif mention.kind in ("duration", "count"):
            if s.unit == mention.unit and _same(s.value, mention.value):
                return True
        elif _same(s.value, mention.value):
            return True
    return False


def _question_sources(
    question_texts: Sequence[str], today: date | None = None
) -> tuple[list[Mention], set[float]]:
    """The number mentions and bare numbers of the question texts, plus today's date if given."""
    mentions: list[Mention] = [m for q in question_texts for m in extract_numbers(q)]
    numbers: set[float] = set().union(*(numbers_in(q) for q in question_texts))
    if today is not None:
        mentions.append(Mention("date", (today.year, today.month, today.day), raw="today"))
        numbers |= {float(today.year), float(today.month), float(today.day)}
    return mentions, numbers


def question_numbers(
    question_texts: Sequence[str] = (), today: date | None = None
) -> Callable[[str], bool]:
    """A test for the marker exemption of the citation check: does a sentence have numbers, each
    found in the question or its restored form (the same extraction and matching as
    check_numbers), or equal to today's full date? Today's year or month alone does not count, so
    "áp dụng từ năm 2026" still needs a marker; a sentence with no number mention is not exempt."""
    mentions, numbers = _question_sources(question_texts)
    today_value = (today.year, today.month, today.day) if today is not None else None

    def from_question(text: str) -> bool:
        found = extract_numbers(text)
        return bool(found) and all(
            (m.kind == "date" and m.value == today_value) or supported(m, mentions, numbers)
            for m in found
        )

    return from_question


def check_numbers(
    answer: str,
    context: Sequence[Any],
    question_texts: Sequence[str] = (),
    today: date | None = None,
) -> CheckReport:
    """`context`: chunks with n and text (the rendered block the model saw)."""
    by_n = {chunk.n: chunk for chunk in context}
    chunk_mentions = {n: extract_numbers(chunk.text) for n, chunk in by_n.items()}
    chunk_numbers = {n: numbers_in(chunk.text) for n, chunk in by_n.items()}
    extra_mentions, extra_numbers = _question_sources(question_texts, today)
    all_cited = [n for n in dict.fromkeys(parse_markers(answer)) if n in by_n]

    issues: list[Issue] = []
    stats = {"numbers": 0, "numbers_supported": 0}
    for sentence in split_sentences(answer):
        cited = [n for n in dict.fromkeys(sentence.markers) if n in by_n] or all_cited
        sources = [m for n in cited for m in chunk_mentions[n]] + extra_mentions
        numbers = set().union(*(chunk_numbers[n] for n in cited)) | extra_numbers
        for mention in extract_numbers(sentence.plain):
            stats["numbers"] += 1
            if supported(mention, sources, numbers):
                stats["numbers_supported"] += 1
                continue
            where = "".join(f"[{n}]" for n in cited) or "(không có đoạn nào được dẫn)"
            issues.append(
                Issue(
                    "number_not_found",
                    f'Con số "{mention.raw}" không có trong các đoạn được dẫn {where} hay trong'
                    f' câu hỏi: "{strip_markers(sentence.text)[:90]}".',
                    {
                        "kind": mention.kind,
                        "raw": mention.raw,
                        "value": mention.value,
                        "unit": mention.unit,
                        "cited": cited,
                    },
                )
            )
    return CheckReport("numbers", issues, stats)
