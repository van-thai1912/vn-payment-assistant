"""Legal references in Vietnamese text, shared by the citation check and the number check.

find_references(text) returns each reference phrase with the (article, clause) pairs it names:
- "khoản 1 Điều 26" -> [("26", "1")]; "Điều 26 khoản 3", "Điều 26, khoản 3" -> [("26", "3")];
- "khoản 2, 3 Điều 12", "khoản 2 và khoản 3 Điều 12" -> [("12", "2"), ("12", "3")];
- "Điều 21, 22", "các Điều 16, 17, 18" -> one pair per article; "Điều 16 đến Điều 18" is expanded;
- "điểm a, b khoản 2 Điều 26" -> [("26", "2")] (points are not checked);
- "khoản 3 Điều 26 và Điều 27" -> [("26", "3"), ("27", None)]: the clauses go with the first
  article;
- "khoản 3" or "điểm b" alone name no article: a reference with no pairs.
- "khoản" before an amount is a sum of money, not a clause (Task 9, checks c3): "khoản 20 triệu
  đồng", "khoản 2.000.000 đồng" and "khoản 5%" are not references.
Appendices ("Phụ lục 02", "Phụ lục 01 và 02") come back as appendix numbers.

mask_references(text) blanks every reference, plus "Chương II", "Mục 3", "Nhóm I.1" and document
numbers ("40/2024/TT-NHNN", "76/VBHN-NHNN", "Thông tư 41/2025"), so the number check does not read
their digits as amounts or counts. Matching ignores case; a span is replaced by spaces of the
same length.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

_SEP = r"\s*(?:,|;|\bvà\b|\bhoặc\b|\bđến\b|\btới\b|–|-)\s*"
_NUM = r"\d+[a-zđ]?"
_LETTER = r"[a-zđ]"
# "điểm" and "khoản" also end common words ("thời điểm", "tài khoản"); those are not references.
_DIEM = r"(?<!thời\s)(?<!địa\s)(?<!đặc\s)điểm"
_KHOAN = r"(?<!tài\s)khoản"
_POINTS = rf"{_DIEM}\s+{_LETTER}(?!\w)(?:{_SEP}(?:{_DIEM}\s+)?{_LETTER}(?!\w))*"
# A clause number is not one when an amount unit follows it ("khoản 20 triệu đồng").
_AMOUNT_UNIT = r"(?:triệu|nghìn|ngàn|tỷ|tỉ|đồng|tr(?!\w)|k(?!\w)|đ(?!\w)|vnd|vnđ|%|phần\s+trăm)"
_CLAUSE_NUM = rf"{_NUM}(?!\w)(?!(?:[.,]\d+)*\s*{_AMOUNT_UNIT})"
_CLAUSES = rf"{_KHOAN}\s+{_CLAUSE_NUM}(?:{_SEP}(?:{_KHOAN}\s+)?{_CLAUSE_NUM})*"
_ARTICLES = rf"điều\s+{_NUM}(?!\w)(?:{_SEP}(?:điều\s+)?{_NUM}(?!\w))*"
_OF = r"\s*,?\s*(?:của\s+)?"

REFERENCE_RE = re.compile(
    rf"(?:(?P<p1>{_POINTS}){_OF})?(?:(?P<c1>{_CLAUSES}){_OF})?(?P<a1>{_ARTICLES})"
    rf"(?:{_OF}(?P<c2>{_CLAUSES})(?!{_OF}điều(?!\w)))?"
    rf"|(?:(?P<p3>{_POINTS}){_OF})?(?P<c3>{_CLAUSES})"
    rf"|(?P<p4>{_POINTS})",
    re.IGNORECASE,
)
APPENDIX_RE = re.compile(
    rf"phụ\s+lục\s+(?:số\s+)?(?P<ids>\d+(?!\w)(?:{_SEP}(?:phụ\s+lục\s+(?:số\s+)?)?\d+(?!\w))*)",
    re.IGNORECASE,
)
STRUCTURE_RE = re.compile(
    r"\bchương\s+(?:[ivxlc]+|\d+)(?!\w)|\bmục\s+\d+(?!\w)|\bnhóm\s+[ivxlc]+(?:\.\d+)*(?!\w)",
    re.IGNORECASE,
)
DOC_NUMBER_RE = re.compile(
    r"(?<![\w/])\d{1,4}/(?:\d{4}/)?[A-ZĐ][A-ZĐ0-9]*(?:-[A-ZĐ0-9]+)*(?![\w/])"
    r"|\b(?:thông\s+tư|nghị\s+định|luật|quyết\s+định|văn\s+bản\s+hợp\s+nhất)"
    r"\s+(?:số\s+)?\d{1,4}/\d{4}(?![\d/])",
    re.IGNORECASE,
)
_RANGE_WORDS = {"đến", "tới", "–", "-"}
_ID_OR_SEP = re.compile(r"\d+[a-zđ]?|đến|tới|–|-", re.IGNORECASE)


@dataclass
class Reference:
    start: int
    end: int
    raw: str
    pairs: list[tuple[str, str | None]] = field(default_factory=list)
    appendices: list[str] = field(default_factory=list)

    @property
    def articles(self) -> list[str]:
        return list(dict.fromkeys(article for article, _ in self.pairs))


def _ids(group: str | None, keyword: str) -> list[str]:
    """The identifiers of a list ("khoản 2, 3", "Điều 16 đến Điều 18"), ranges expanded."""
    if not group:
        return []
    text = re.sub(keyword, " ", group, flags=re.IGNORECASE)
    out: list[str] = []
    pending_range = False
    for token in _ID_OR_SEP.findall(text):
        low = token.lower()
        if low in _RANGE_WORDS:
            pending_range = bool(out)
            continue
        if pending_range and out[-1].isdigit() and token.isdigit():
            first, last = int(out[-1]), int(token)
            if first < last <= first + 30:
                out.extend(str(i) for i in range(first + 1, last + 1))
                pending_range = False
                continue
        out.append(low)
        pending_range = False
    return list(dict.fromkeys(out))


def find_references(text: str) -> list[Reference]:
    """Article/clause/point references and appendix references, in text order."""
    refs: list[Reference] = []
    for m in REFERENCE_RE.finditer(text):
        articles = _ids(m.group("a1"), r"điều")
        clauses = _ids(m.group("c1") or m.group("c3"), r"khoản")
        trailing = _ids(m.group("c2"), r"khoản")
        pairs: list[tuple[str, str | None]] = []
        for i, article in enumerate(articles):
            own = (clauses if i == 0 else []) + (trailing if i == len(articles) - 1 else [])
            pairs += [(article, c) for c in own] if own else [(article, None)]
        refs.append(Reference(m.start(), m.end(), m.group(0), pairs))
    for m in APPENDIX_RE.finditer(text):
        ids = [str(int(i)).zfill(2) for i in re.findall(r"\d+", m.group("ids"))]
        refs.append(Reference(m.start(), m.end(), m.group(0), appendices=ids))
    return sorted(refs, key=lambda r: r.start)


def reference_spans(text: str) -> list[tuple[int, int]]:
    """Every span mask_references blanks."""
    spans = [(r.start, r.end) for r in find_references(text)]
    for pattern in (STRUCTURE_RE, DOC_NUMBER_RE):
        spans += [(m.start(), m.end()) for m in pattern.finditer(text)]
    return sorted(spans)


def blank(text: str, spans: list[tuple[int, int]]) -> str:
    """The text with each span replaced by spaces (offsets are kept)."""
    chars = list(text)
    for start, end in spans:
        chars[start:end] = " " * (end - start)
    return "".join(chars)


def mask_references(text: str) -> str:
    return blank(text, reference_spans(text))
