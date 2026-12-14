"""Parse the extracted legal texts into a structure tree: data/processed/parsed/{slug}.json.

Usage:
    uv run python -m ingestion.legal_parser              # every document with extracted text
    uv run python -m ingestion.legal_parser --only SLUG

Input is the extract format (see ingestion/extract.py): a "<<<PAGE n>>>" line per page, blocks
separated by blank lines, footnote numbers as "[^n]", and the page's footnote area after a
"<<<FOOTNOTES>>>" line. The output holds the preamble, the tree chương > mục > điều > khoản >
điểm (each unit's own text with the markers removed, its footnote numbers, a repealed flag and
its pages), the parsed footnotes, the kept appendices, the skipped (form) appendices, where the
body ends, and warnings. data/processed/parse_report.json summarises every document.

Rules, in the order they are applied:
- The run of page numbers and Công báo headers at the top of each page is removed, and so are
  lines that hold only punctuation.
- A paragraph is a block (lines between blank lines); a heading line (Chương, Mục, "Điều N.",
  appendix) or a khoản/điểm line can also start a paragraph inside a block. Lines are joined
  with a space, except inside a document number wrapped after "/" or "-".
- PyMuPDF often puts each wrapped line in its own block. A block continues the previous
  paragraph, on the same page or across a page break, when that paragraph is unfinished content
  (no . ; : ? ! or ” at the end), the block does not start a heading, khoản, điểm, "(i)" or a
  quote, and it starts with a lowercase letter or follows a full-width line (60 characters or
  more). A short unfinished line is a title ("1. Phạm vi điều chỉnh") and is not continued.
- Units must come in sequence (Điều N+1 or Na, khoản M+1 or Ma, the next điểm letter); a
  candidate out of sequence stays text and is reported. Text inside “ ” never starts a unit.
- The body ends at the first paragraph after Điều 1 that ends with "./." outside quotes, or at an
  appendix heading or a signature line, whichever comes first. The preamble (before Chương I or
  Điều 1) is kept as metadata.
- Appendices after the body are skipped when they are forms (a "CỘNG HÒA XÃ HỘI CHỦ NGHĨA VIỆT
  NAM" header or "Mẫu số" lines). The others are kept:
  - an appendix with TABLE blocks (see ingestion/extract.py) gets its rows rendered with their
    column labels, its intro and its legend as paragraphs, and a "table" entry holding them
    (ingestion/tables.py);
  - an appendix without one keeps its lines as they are.
  Each kept appendix has "text" (one rendered line per line) and "line_pages" (a [first, last]
  page pair per line).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import unicodedata
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Any

from ingestion.extract import FOOTNOTE_SEPARATOR, VN_TZ
from ingestion.metadata import ROOT, load_metadata
from ingestion.tables import parse_appendix

TEXT_DIR = ROOT / "data" / "processed" / "text"
PARSED_DIR = ROOT / "data" / "processed" / "parsed"
REPORT_PATH = ROOT / "data" / "processed" / "parse_report.json"


def _nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)


VN_LETTERS = _nfc("abcdđeghiklmnopqrstuvxy")  # điểm letters: no f, j, w, z
TERMINAL = tuple(".;:?!”")
WRAPPED_LINE_MIN = 60  # a body line this long runs to the right margin: the sentence wraps
CLOSING_PUNCT = (".", ";", ":")

PAGE_LINE = re.compile(r"^<<<PAGE (\d+)>>>$")
MARKER = re.compile(r"\[\^(\d+)\]")
MARKER_RUN = re.compile(r"\[\^\d+\](?:,\[\^\d+\])*")
SPACES = re.compile(r"\s+")
CONG_BAO_HEADER = re.compile(_nfc(r"^CÔNG BÁO/Số\s.*/Ngày\s+\d{1,2}-\d{1,2}-\d{4}$"))
DIGITS_LINE = re.compile(r"^\d{1,4}$")
PUNCT_ONLY = re.compile(r"^[\W_]+$")
DOC_NUMBER_END = re.compile(_nfc(r"\d+/[0-9A-Za-zĐđ/-]*[/-]$"))
DOC_NUMBER_NEXT = re.compile(_nfc(r"^[0-9A-ZĐ]"))

CHUONG = re.compile(_nfc(r"^Chương\s+([IVXLC]+)\b\.?\s*(.*)$"))
MUC = re.compile(_nfc(r"^Mục\s+(\d+)\b\.?\s*(.*)$"))
DIEU = re.compile(_nfc(r"^Điều\s+(\d+)([a-zđ]?)\.\s*(.*)$"))
KHOAN = re.compile(_nfc(r"^(\d{1,3})([a-zđ]?)\.\s+(\S.*)$"))
DIEM = re.compile(_nfc(rf"^([{VN_LETTERS}])\)\s+(\S.*)$"))
ROMAN_SUBPOINT = re.compile(r"^\((?:i{1,3}|iv|vi{0,3}|ix|x)\)")
APPENDIX = re.compile(_nfc(r"^(?:PHỤ LỤC|Phụ lục)(?:\s+(?:SỐ|số))?(?:\s+(\d+|[IVXLC]+))?$"))
VBHN_NUMBER = re.compile(_nfc(r"^Số:\s*[\d\s.]*/VBHN-"))
SIGNATURE_LINES = tuple(
    _nfc(s)
    for s in (
        "TM. CHÍNH PHỦ",
        "KT. THỦ TƯỚNG",
        "KT. THỐNG ĐỐC",
        "CHỦ TỊCH QUỐC HỘI",
        "XÁC THỰC VĂN BẢN HỢP NHẤT",
    )
)
SIGNATURE_PREFIX = _nfc("Nơi nhận")
VBHN_AUTH = _nfc("XÁC THỰC VĂN BẢN HỢP NHẤT")
REPEALED = re.compile(_nfc(r"^\(được bãi bỏ\)[.;]?$"))
LABEL = re.compile(_nfc(r"^(?:\d{1,3}[a-zđ]?\.|[a-zđ]\))\s*"))

FOOTNOTE_START = re.compile(r"^\[\^(\d+)\]\s*")
ACTION = re.compile(
    _nfc(
        r"^(Chương|Mục|Điều|Khoản|Điểm|Phụ lục)\s+này\s+được\s+"
        r"(sửa đổi, bổ sung|sửa đổi|bổ sung|bãi bỏ|thay thế)\b"
    ),
    re.IGNORECASE,
)
PROVISION = re.compile(
    _nfc(r"quy định tại\s+(.+?)\s+của\s+(?=(?:Thông tư|Nghị định|Luật|Quyết định|Nghị quyết)\b)")
)
DOC_REF = re.compile(
    _nfc(
        r"(Thông tư|Nghị định|Luật|Quyết định|Nghị quyết)\s+số\s+"
        r"(\d+/\d{4}/[A-ZĐ0-9]+(?:\s?-\s?[A-ZĐ0-9]+)*)"
    )
)
EFFECTIVE = re.compile(
    _nfc(
        r"hiệu lực(?:\s+thi hành)?\s+(?:kể\s+)?từ\s+ngày\s+"
        r"(?:(\d{1,2})/(\d{1,2})/(\d{4})|(\d{1,2})\s+tháng\s+(\d{1,2})\s+năm\s+(\d{4}))"
    )
)

# Old-style tone placement -> new style, for matching only (display text keeps the original).
_TONE_FOLD = {
    "oà": "òa", "oá": "óa", "oả": "ỏa", "oã": "õa", "oạ": "ọa",
    "oè": "òe", "oé": "óe", "oẻ": "ỏe", "oẽ": "õe", "oẹ": "ọe",
    "uỳ": "ùy", "uý": "úy", "uỷ": "ủy", "uỹ": "ũy", "uỵ": "ụy",
}  # fmt: skip
_TONE_FOLD_RE = re.compile("|".join(_nfc(k) for k in _TONE_FOLD))
FORM_HEADER = "cộng hòa xã hội chủ nghĩa việt nam"


# --- small text helpers -----------------------------------------------------------------------


def fold_for_matching(text: str) -> str:
    """NFC, lowercase and new-style tone placement ("hoà" -> "hòa"): for matching only."""
    text = _nfc(text).lower()
    return _TONE_FOLD_RE.sub(lambda m: _nfc(_TONE_FOLD[m.group(0)]), text)


def strip_markers(text: str) -> str:
    return MARKER_RUN.sub("", text).strip()


def clean_text(text: str) -> str:
    """Markers removed, runs of spaces collapsed."""
    return SPACES.sub(" ", MARKER_RUN.sub("", text)).strip()


def markers_in(text: str) -> list[int]:
    return [int(n) for n in MARKER.findall(text)]


def join_lines(lines: list[str]) -> str:
    """Join wrapped PDF lines with one space; no space inside a wrapped document number."""
    out = ""
    for raw in lines:
        line = raw.strip()
        if not line:
            continue
        if not out:
            out = line
        elif DOC_NUMBER_END.search(out) and DOC_NUMBER_NEXT.match(line):
            out += line
        else:
            out += " " + line
    return SPACES.sub(" ", out)


def is_upper_title(text: str) -> bool:
    letters = [ch for ch in strip_markers(text) if ch.isalpha()]
    return len(letters) >= 2 and all(ch.isupper() for ch in letters)


def roman_to_int(roman: str) -> int:
    values = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100}
    total = 0
    for i, ch in enumerate(roman):
        value = values[ch]
        if i + 1 < len(roman) and values[roman[i + 1]] > value:
            total -= value
        else:
            total += value
    return total


def letter_index(letter: str) -> int:
    """Position in the Vietnamese điểm alphabet; "" -> -1."""
    return VN_LETTERS.index(letter) if letter else -1


def is_next(prev: tuple[int, str] | None, cur: tuple[int, str]) -> bool:
    """Numbering continues: N after N-1, or Na/Nb after N/Na."""
    if prev is None:
        return cur == (1, "")
    (pn, ps), (cn, cs) = prev, cur
    if not cs:
        return cn == pn + 1
    return cn == pn and letter_index(cs) == letter_index(ps) + 1


def is_signature(bare: str) -> bool:
    return bare in SIGNATURE_LINES or bare.startswith(SIGNATURE_PREFIX)


def is_structural_start(bare: str) -> bool:
    """Patterns only (no sequence check): used to decide cross-page joins."""
    body = bare.lstrip()
    if body.startswith(("“", "- ", "+ ")) or ROMAN_SUBPOINT.match(body):
        return True
    if DIEU.match(body) or KHOAN.match(body) or DIEM.match(body) or APPENDIX.match(body):
        return True
    for pattern in (CHUONG, MUC):
        m = pattern.match(body)
        if m and (not m.group(2) or is_upper_title(m.group(2))):
            return True
    return False


def ends_closed(line: str, punctuation: tuple[str, ...] = TERMINAL) -> bool:
    return strip_markers(line).rstrip().endswith(punctuation)


# --- pages ------------------------------------------------------------------------------------


@dataclass
class Page:
    number: int
    body_lines: list[str] = field(default_factory=list)
    footnote_lines: list[str] = field(default_factory=list)
    in_footnotes: bool = False


def read_pages(text: str) -> list[Page]:
    pages: list[Page] = []
    current: Page | None = None
    for line in _nfc(text).replace("\r\n", "\n").split("\n"):
        m = PAGE_LINE.match(line)
        if m:
            current = Page(int(m.group(1)))
            pages.append(current)
            continue
        if current is None:  # a text without page lines (DOCX) is one page
            current = Page(1)
            pages.append(current)
        if line.strip() == FOOTNOTE_SEPARATOR:
            current.in_footnotes = True
        elif current.in_footnotes:
            current.footnote_lines.append(line)
        else:
            current.body_lines.append(line)
    return pages


def strip_edge_run(lines: list[str]) -> list[str]:
    """Remove the page numbers (all the same number) and Công báo headers at the top."""
    number: str | None = None
    i = 0
    while i < len(lines):
        s = lines[i].strip()
        if not s or CONG_BAO_HEADER.match(s):
            i += 1
        elif DIGITS_LINE.match(s) and (number is None or s == number):
            number = s
            i += 1
        else:
            break
    return lines[i:]


def clean_body_lines(lines: list[str]) -> list[str]:
    """Edge run removed; punctuation-only lines dropped; blank lines kept as block breaks."""
    out: list[str] = []
    for line in strip_edge_run(lines):
        s = line.strip()
        if s and PUNCT_ONLY.match(strip_markers(s) or s):
            continue
        out.append(line.rstrip())
    return out


def split_blocks(lines: list[str]) -> list[list[str]]:
    blocks: list[list[str]] = []
    current: list[str] = []
    for line in lines:
        if line.strip():
            current.append(line)
        elif current:
            blocks.append(current)
            current = []
    if current:
        blocks.append(current)
    return blocks


# --- structure --------------------------------------------------------------------------------


@dataclass
class Paragraph:
    lines: list[str] = field(default_factory=list)
    page_start: int = 0
    page_end: int = 0
    role: str = "content"  # "heading", "title" or "content"

    def add(self, line: str, page: int) -> None:
        if not self.lines:
            self.page_start = page
        self.lines.append(line)
        self.page_end = page

    @property
    def raw(self) -> str:
        return join_lines(self.lines)


@dataclass
class Unit:
    type: str  # preamble, chapter, section, article, clause, point
    number: str
    id: str
    heading: Paragraph | None = None
    title_paragraphs: list[Paragraph] = field(default_factory=list)
    paragraphs: list[Paragraph] = field(default_factory=list)
    children: list[Unit] = field(default_factory=list)
    chapter: str | None = None
    section: str | None = None
    article: str | None = None
    clause: str | None = None

    def own_paragraphs(self) -> list[Paragraph]:
        heading = [self.heading] if self.heading else []
        return heading + self.title_paragraphs + self.paragraphs

    def own_markers(self) -> list[int]:
        return sorted({n for p in self.own_paragraphs() for n in markers_in(p.raw)})

    def title(self) -> str:
        if self.heading is None:
            return ""
        head = clean_text(self.heading.raw)
        pattern = {"chapter": CHUONG, "section": MUC, "article": DIEU}.get(self.type)
        m = pattern.match(head) if pattern else None
        first = m.group(m.lastindex) if m else head
        parts = [first] + [clean_text(p.raw) for p in self.title_paragraphs]
        return " ".join(part for part in parts if part).strip()

    def text_paragraphs(self) -> list[tuple[str, Paragraph]]:
        return [(t, p) for t, p in ((clean_text(p.raw), p) for p in self.paragraphs) if t]

    def text(self) -> str:
        return "\n".join(t for t, _ in self.text_paragraphs())

    def repealed(self) -> bool:
        if self.type == "article" and REPEALED.match(self.title()):
            return True
        own = self.text()
        if self.type in ("clause", "point"):
            own = LABEL.sub("", own, count=1)
        return bool(own) and REPEALED.match(own) is not None and not self.children

    def pages(self) -> tuple[int | None, int | None]:
        numbers = [n for p in self.own_paragraphs() for n in (p.page_start, p.page_end) if n]
        for child in self.children:
            numbers += [n for n in child.pages() if n]
        return (min(numbers), max(numbers)) if numbers else (None, None)


@dataclass
class Candidate:
    kind: str  # chapter, section, article, clause, point
    number: tuple[int, str]
    label: str  # "II", "3", "27a", "1a", "đ"
    accepted: bool
    expected: str
    gap: str = ""  # điểm letters skipped by the text itself (Điều 37 of TT 40 goes g, i, k)


class StructureParser:
    """A state machine over the body lines of all pages (see the module docstring)."""

    def __init__(self) -> None:
        self.warnings: list[str] = []
        self.preamble = Unit("preamble", "", "preamble")
        self.roots: list[Unit] = []
        self.chapter: Unit | None = None
        self.section: Unit | None = None
        self.article: Unit | None = None
        self.clause: Unit | None = None
        self.point: Unit | None = None
        self.title_target: Unit | None = None
        self.para: Paragraph | None = None
        self.depth = 0
        self.mode = "preamble"  # preamble -> body -> tail
        self.tail: list[tuple[int, str]] = []
        self.body_end: dict[str, Any] | None = None
        self.capital_joins: list[dict[str, Any]] = []
        self.max_quote_paragraphs = 0
        self._quote_paragraphs = 0
        self.chapters_seen = 0
        self.sections_in_chapter = 0
        self.last_article: tuple[int, str] | None = None
        self.last_clause: tuple[int, str] | None = None
        self.last_point: str | None = None

    # -- candidates ---------------------------------------------------------------------------

    def heading_candidate(self, bare: str) -> Candidate | None:
        m = CHUONG.match(bare)
        if m and (not m.group(2) or is_upper_title(m.group(2))):
            value = roman_to_int(m.group(1))
            expected = self.chapters_seen + 1
            return Candidate("chapter", (value, ""), m.group(1), value == expected, str(expected))
        m = MUC.match(bare)
        if m and (not m.group(2) or is_upper_title(m.group(2))) and self.mode == "body":
            value = int(m.group(1))
            expected = self.sections_in_chapter + 1
            return Candidate("section", (value, ""), m.group(1), value == expected, str(expected))
        m = DIEU.match(bare)
        if m:
            number = (int(m.group(1)), m.group(2))
            ok = is_next(self.last_article, number)
            expected = "1" if self.last_article is None else f"{self.last_article[0] + 1}"
            return Candidate("article", number, m.group(1) + m.group(2), ok, expected)
        return None

    def unit_candidate(self, bare: str) -> Candidate | None:
        if self.mode != "body" or self.article is None:
            return None
        m = KHOAN.match(bare)
        if m:
            number = (int(m.group(1)), m.group(2))
            ok = is_next(self.last_clause, number)
            expected = "1" if self.last_clause is None else f"{self.last_clause[0] + 1}"
            return Candidate("clause", number, m.group(1) + m.group(2), ok, expected)
        m = DIEM.match(bare)
        if m:
            letter = m.group(1)
            index = letter_index(letter)
            want = 0 if self.last_point is None else letter_index(self.last_point) + 1
            # A gap of one or two letters is accepted and reported; anything else is text.
            ok = index == want or (self.last_point is not None and want < index <= want + 2)
            expected = VN_LETTERS[want] if want < len(VN_LETTERS) else "?"
            gap = VN_LETTERS[want:index] if ok and index > want else ""
            return Candidate("point", (index, ""), letter, ok, expected, gap)
        return None

    def _reject(self, cand: Candidate, bare: str, page: int) -> None:
        if self.mode != "body":
            return
        self.warnings.append(
            f"page {page}: {cand.kind} '{cand.label}' out of sequence (expected"
            f" {cand.expected}), kept as text: {bare[:60]!r}"
        )

    # -- feeding lines ------------------------------------------------------------------------

    def feed_page(self, page: Page) -> None:
        block_start = True
        for raw in clean_body_lines(page.body_lines):
            if not raw.strip():
                block_start = True
                continue
            line = raw.strip()
            if self.mode == "tail":
                self.tail.append((page.number, line))
            else:
                self.feed_line(line, page.number, block_start)
            block_start = False

    def feed_line(self, line: str, page: int, block_start: bool) -> None:
        bare = strip_markers(line)
        in_quote = self.depth > 0
        if self.mode == "body" and not in_quote:
            if is_signature(bare):
                self.end_body("signature", page, bare)
                self.tail.append((page, line))
                return
            if APPENDIX.match(bare) and (block_start or ends_closed(self.para.lines[-1])):
                self.end_body("appendix heading", page, bare)
                self.tail.append((page, line))
                return
        if block_start:
            if self.can_join(bare):
                self.join(line, bare, page)
            else:
                self.start_paragraph(line, bare, page, in_quote)
        elif not in_quote and self.starts_unit_mid_block(bare, page):
            self.start_paragraph(line, bare, page, in_quote=False)
        else:
            self.para.add(line, page)
        before = self.depth
        self.depth = max(0, self.depth + line.count("“") - line.count("”"))
        if before == 0 and self.depth > 0:
            self._quote_paragraphs = 0
        body_open = self.mode == "body" and self.last_article is not None
        if body_open and self.depth == 0 and bare.endswith("./."):
            self.end_body("./.", page, bare)

    def can_join(self, bare: str) -> bool:
        p = self.para
        if p is None or p.role != "content" or ends_closed(p.lines[-1]):
            return False
        if is_structural_start(bare):
            return False
        if bare[:1].islower():
            return True
        # Not in the preamble: its short title lines often run close to 60 characters.
        return self.mode == "body" and len(strip_markers(p.lines[-1])) >= WRAPPED_LINE_MIN

    def join(self, line: str, bare: str, page: int) -> None:
        if not bare[:1].islower():
            before = strip_markers(self.para.lines[-1])[-40:]
            self.capital_joins.append({"page": page, "before": before, "after": bare[:40]})
        self.para.add(line, page)

    def starts_unit_mid_block(self, bare: str, page: int) -> bool:
        prev = self.para.lines[-1]
        after_heading = self.para.role in ("heading", "title")
        cand = self.heading_candidate(bare)
        if cand is not None:
            if not (ends_closed(prev) or after_heading or is_upper_title(prev)):
                return False
            if not cand.accepted:
                self._reject(cand, bare, page)
            return cand.accepted
        cand = self.unit_candidate(bare)
        if cand is None or not (ends_closed(prev, CLOSING_PUNCT) or after_heading):
            return False
        if not cand.accepted:
            self._reject(cand, bare, page)
        return cand.accepted

    def start_paragraph(self, line: str, bare: str, page: int, in_quote: bool) -> None:
        para = Paragraph()
        para.add(line, page)
        if in_quote:
            self._quote_paragraphs += 1
            self.max_quote_paragraphs = max(self.max_quote_paragraphs, self._quote_paragraphs)
            self.attach_content(para)
            return
        cand = self.heading_candidate(bare)
        if cand is not None and cand.accepted:
            if self.mode == "preamble" and (cand.kind, cand.number) not in (
                ("chapter", (1, "")),
                ("article", (1, "")),
            ):
                cand = None
            else:
                self.mode = "body"
                self.open_heading(cand, para)
                return
        if cand is not None and self.mode == "body":
            self._reject(cand, bare, page)
        if self.mode == "preamble":
            self.preamble.paragraphs.append(para)
            self.para = para
            return
        if self.title_target is not None and is_upper_title(bare) and cand is None:
            para.role = "title"
            self.title_target.title_paragraphs.append(para)
            self.para = para
            return
        self.title_target = None
        article = self.article
        if (
            article is not None
            and self.para is article.heading
            and not article.paragraphs
            and not article.children
            and bare[:1].islower()
            and not ends_closed(article.heading.lines[-1])
        ):  # the article title wraps into a new block
            article.heading.add(line, page)
            return
        unit = self.unit_candidate(bare)
        if unit is not None and unit.accepted:
            self.open_unit(unit, para)
            return
        if unit is not None:
            self._reject(unit, bare, page)
        self.attach_content(para)

    def attach_content(self, para: Paragraph) -> None:
        para.role = "content"
        target = self.point or self.clause or self.article
        if target is None:
            target = self.section or self.chapter or self.preamble
            if target is not self.preamble:
                self.warnings.append(
                    f"page {para.page_start}: text outside an article: {para.raw[:60]!r}"
                )
        target.paragraphs.append(para)
        self.para = para

    def _context(self) -> dict[str, str | None]:
        return {
            "chapter": self.chapter.number if self.chapter else None,
            "section": self.section.number if self.section else None,
        }

    def open_heading(self, cand: Candidate, para: Paragraph) -> None:
        para.role = "heading"
        self.para = para
        self.clause = self.point = None
        self.last_clause = None
        self.last_point = None
        if cand.kind == "chapter":
            unit = Unit("chapter", cand.label, f"chuong-{cand.label}", heading=para)
            unit.chapter = cand.label
            self.roots.append(unit)
            self.chapter, self.section, self.article = unit, None, None
            self.chapters_seen += 1
            self.sections_in_chapter = 0
            self.title_target = unit
        elif cand.kind == "section":
            prefix = f"{self.chapter.id}-" if self.chapter else ""
            unit = Unit("section", cand.label, f"{prefix}muc-{cand.label}", heading=para)
            unit.chapter = self.chapter.number if self.chapter else None
            unit.section = cand.label
            (self.chapter.children if self.chapter else self.roots).append(unit)
            self.section, self.article = unit, None
            self.sections_in_chapter += 1
            self.title_target = unit
        else:
            unit = Unit("article", cand.label, f"d{cand.label}", heading=para, **self._context())
            unit.article = cand.label
            parent = self.section or self.chapter
            (parent.children if parent else self.roots).append(unit)
            self.article = unit
            self.last_article = cand.number
            self.title_target = None

    def open_unit(self, cand: Candidate, para: Paragraph) -> None:
        para.role = "content"
        self.para = para
        self.title_target = None
        article = self.article
        if cand.kind == "clause":
            unit = Unit("clause", cand.label, f"{article.id}-k{cand.label}", **self._context())
            unit.article, unit.clause = article.number, cand.label
            article.children.append(unit)
            self.clause, self.point = unit, None
            self.last_clause = cand.number
            self.last_point = None
        else:
            parent = self.clause or article
            if cand.gap:
                self.warnings.append(
                    f"page {para.page_start}: note: in {parent.id} điểm {cand.label} follows"
                    f" {self.last_point}; the text has no điểm {', '.join(cand.gap)}"
                )
            unit = Unit("point", cand.label, f"{parent.id}-{cand.label}", **self._context())
            unit.article = article.number
            unit.clause = self.clause.number if self.clause else None
            parent.children.append(unit)
            self.point = unit
            self.last_point = cand.label
        unit.paragraphs.append(para)

    def end_body(self, reason: str, page: int, bare: str) -> None:
        self.mode = "tail"
        self.body_end = {"reason": reason, "page": page, "text": bare[-60:]}
        self.para = None


# --- footnotes --------------------------------------------------------------------------------


def split_footnote_block(lines: list[str]) -> list[list[str]]:
    """Paragraphs inside a footnote block: quoted "Điều N." headings, khoản and điểm lines."""
    paras: list[list[str]] = []
    for line in lines:
        bare = strip_markers(line).lstrip("“ ")
        if paras:
            prev = paras[-1][-1]
            heading_line = len(paras[-1]) == 1 and DIEU.match(
                strip_markers(paras[-1][0]).lstrip("“ ")
            )
            new = (DIEU.match(bare) and ends_closed(prev)) or (
                (KHOAN.match(bare) or DIEM.match(bare))
                and (ends_closed(prev, CLOSING_PUNCT) or heading_line)
            )
            if not new and heading_line and bare[:1].isupper():
                new = True  # the quoted article's title is one line
            if not new:
                paras[-1].append(line)
                continue
        paras.append([line])
    return paras


def parse_date(groups: tuple[str | None, ...]) -> str | None:
    d, m, y = (groups[0], groups[1], groups[2]) if groups[0] else (groups[3], groups[4], groups[5])
    try:
        return date(int(y), int(m), int(d)).isoformat()
    except (TypeError, ValueError):
        return None


def parse_footnote_head(head: str) -> dict[str, Any]:
    """Action, scope, amending provision and document, and effective date of a footnote."""
    action = ACTION.match(head)
    provision = PROVISION.search(head)
    doc = DOC_REF.search(head)
    effective = EFFECTIVE.search(head)
    source_provision = None
    if provision:
        source_provision = provision.group(1).strip()
        if source_provision[:1].isupper() and not source_provision.startswith(_nfc("Điều")):
            source_provision = source_provision[0].lower() + source_provision[1:]
    scope = None
    if action:
        scope = action.group(1)
        scope = scope[0].upper() + scope[1:].lower()
    return {
        "action": action.group(2).lower() if action else None,
        "scope": scope,
        "source_doc": SPACES.sub("", doc.group(2)) if doc else None,
        "source_doc_type": doc.group(1) if doc else None,
        "source_provision": source_provision,
        "effective_date": parse_date(effective.groups()) if effective else None,
    }


# A quoted clause that sets when some provisions of the amending text start to apply, e.g.
# "2. Đối với các đơn vị …, thời gian áp dụng các quy định tại Điều 3, Điều 10 Thông tư này kể
# từ ngày 01 tháng 7 năm 2026." (khoản 2, 3 Điều 12 of TT 77/2025, quoted in 50-vbhn footnotes).
APPLICATION = re.compile(
    _nfc(
        r"(\d+)\.\s*Đối với\s+(.+?),\s*thời gian áp dụng các quy định tại\s+(.+?)\s+"
        r"(?:Thông tư|Nghị định|Luật)\s+này\s+(?:kể\s+)?từ\s+ngày\s+"
        r"(\d{1,2})\s+tháng\s+(\d{1,2})\s+năm\s+(\d{4})"
    )
)
QUOTING_ARTICLE = re.compile(
    _nfc(r"Điều\s+(\d+)\s+của\s+(?:Thông tư|Nghị định|Luật)\s+số\s+\S+\s+quy định")
)
ARTICLE_NUMBER = re.compile(_nfc(r"Điều\s+(\d+[a-zđ]?)"))


def parse_application_dates(text: str, source_provision: str | None) -> list[dict[str, str]]:
    """Application dates that a footnote quotes for the provision that made the amendment.

    A quoted clause counts only when it lists that provision's article ("Điều 10" in
    "các quy định tại Điều 3, Điều 10"). Each result: {"date", "applies_to" (who it applies
    to, without parentheses), "provision" ("khoản 2 Điều 12")}, in text order.
    """
    if not source_provision:
        return []
    own = ARTICLE_NUMBER.findall(_nfc(source_provision))
    if not own:
        return []
    text = SPACES.sub(" ", _nfc(text))
    quoting = QUOTING_ARTICLE.search(text)
    dates = []
    for match in APPLICATION.finditer(text):
        clause, who, provisions = match.group(1), match.group(2), match.group(3)
        if own[-1] not in ARTICLE_NUMBER.findall(provisions):
            continue
        day = parse_date(match.groups()[3:6])
        if day is None:
            continue
        who = SPACES.sub(" ", re.sub(r"\s*\([^)]*\)", "", who)).strip()
        provision = f"khoản {clause}" + (f" Điều {quoting.group(1)}" if quoting else "")
        dates.append({"date": day, "applies_to": who, "provision": provision})
    return dates


@dataclass
class Footnote:
    number: int
    paragraphs: list[list[str]] = field(default_factory=list)
    pages: list[int] = field(default_factory=list)
    continued: bool = False

    def texts(self) -> list[str]:
        return [clean_text(join_lines(p)) for p in self.paragraphs]


def parse_footnote_areas(pages: list[Page], warnings: list[str]) -> list[Footnote]:
    notes: list[Footnote] = []
    for page in pages:
        for i, block in enumerate(split_blocks(page.footnote_lines)):
            first = block[0].strip()
            m = FOOTNOTE_START.match(first)
            if m:
                note = Footnote(int(m.group(1)), pages=[page.number])
                block = [first[m.end() :], *block[1:]]
                note.paragraphs.extend(split_footnote_block(block))
                notes.append(note)
                continue
            if not notes:
                warnings.append(f"page {page.number}: footnote text before any footnote number")
                continue
            note = notes[-1]
            if i == 0:
                note.continued = True
            if page.number not in note.pages:
                note.pages.append(page.number)
            note.paragraphs.extend(split_footnote_block(block))
    return notes


# --- appendices -------------------------------------------------------------------------------


@dataclass
class Appendix:
    heading: str
    number: str | None
    page_start: int
    lines: list[tuple[int, str]] = field(default_factory=list)
    title_lines: list[str] = field(default_factory=list)
    heading_line: str = ""

    def is_form(self) -> str | None:
        folded = [fold_for_matching(strip_markers(line)) for _, line in self.lines]
        if any(FORM_HEADER in line for line in folded):
            return "form: CỘNG HÒA XÃ HỘI CHỦ NGHĨA VIỆT NAM header"
        if any(line.startswith(fold_for_matching("Mẫu số")) for line in folded):
            return "form: Mẫu số"
        return None


BOILERPLATE_TITLES = tuple(fold_for_matching(s) for s in ("ĐƠN VỊ", FORM_HEADER, "Độc lập"))


def collect_appendices(tail: list[tuple[int, str]]) -> list[Appendix]:
    appendices: list[Appendix] = []
    current: Appendix | None = None
    closed_by_vbhn = False
    for page, line in tail:
        bare = strip_markers(line)
        if VBHN_NUMBER.match(bare) or bare.startswith(VBHN_AUTH):
            closed_by_vbhn = True  # the VBHN authentication block closes the last appendix
            break
        m = APPENDIX.match(bare)
        if m:
            number = m.group(1)
            current = Appendix(bare, number.zfill(2) if number else None, page, heading_line=line)
            appendices.append(current)
        elif current is not None:
            current.lines.append((page, line))
    if appendices and closed_by_vbhn:  # issuer lines ("NGÂN HÀNG NHÀ NƯỚC", "VIỆT NAM")
        last = appendices[-1]
        while last.lines and is_upper_title(last.lines[-1][1]) and len(last.lines[-1][1]) <= 40:
            last.lines.pop()
    for appendix in appendices:
        title: list[str] = []
        for _, line in appendix.lines:
            bare = strip_markers(line)
            boilerplate = fold_for_matching(bare).startswith(BOILERPLATE_TITLES)
            if not is_upper_title(bare) or bare.startswith("(") or len(bare.split()) < 2:
                break
            if boilerplate:
                break
            title.append(line)
        appendix.title_lines = title
    return appendices


def appendix_title(appendix: Appendix) -> str:
    if appendix.title_lines:
        return clean_text(" ".join(appendix.title_lines))
    lines = [strip_markers(line) for _, line in appendix.lines]
    for i, line in enumerate(lines):  # forms: the first heading that is not boilerplate
        folded = fold_for_matching(line)
        if is_upper_title(line) and not folded.startswith(BOILERPLATE_TITLES):
            title = [line]
            for nxt in lines[i + 1 :]:
                if not is_upper_title(nxt):
                    break
                title.append(nxt)
            return clean_text(" ".join(title))
    return ""


# --- document ---------------------------------------------------------------------------------

NO_OWNER: dict[str, Any] = dict.fromkeys(
    ("unit", "chapter", "section", "article", "clause", "point")
)


def _node(unit: Unit) -> dict[str, Any]:
    page_start, page_end = unit.pages()
    return {
        "type": unit.type,
        "id": unit.id,
        "number": unit.number,
        "title": unit.title() if unit.type in ("chapter", "section", "article") else "",
        "text": unit.text(),
        "paragraph_pages": [[p.page_start, p.page_end] for _, p in unit.text_paragraphs()],
        "footnotes": unit.own_markers(),
        "repealed": unit.repealed(),
        "page_start": page_start,
        "page_end": page_end,
        "children": [_node(child) for child in unit.children],
    }


def _walk(units: list[Unit]):
    for unit in units:
        yield unit
        yield from _walk(unit.children)


def parse_document(text: str, doc: dict[str, Any] | None = None) -> dict[str, Any]:
    """Parse one extracted text; `doc` is its metadata entry (slug, doc_id, title)."""
    doc = doc or {}
    pages = read_pages(text)
    parser = StructureParser()
    for page in pages:
        parser.feed_page(page)
    warnings = parser.warnings
    if parser.mode == "preamble":
        warnings.append("no Chương I or Điều 1 found: everything is preamble")
    if parser.body_end is None:
        last = pages[-1].number if pages else None
        parser.body_end = {"reason": "end of text", "page": last, "text": ""}
        warnings.append("the body has no closing './.', appendix heading or signature")
    if parser.depth:
        warnings.append(f"a quote is still open at the end of the body (depth {parser.depth})")

    notes = parse_footnote_areas(pages, warnings)
    appendices = collect_appendices(parser.tail)

    # Link every footnote number to the unit whose own text holds the marker.
    owners: dict[int, dict[str, Any]] = {}
    units = list(_walk(parser.roots))
    for unit in [parser.preamble, *units]:
        for number in unit.own_markers():
            ref = {
                "unit": unit.id,
                "chapter": unit.chapter,
                "section": unit.section,
                "article": unit.article,
                "clause": unit.clause,
                "point": unit.number if unit.type == "point" else None,
            }
            if number in owners:
                warnings.append(f"footnote [^{number}] is referenced twice; kept the first")
                continue
            owners[number] = ref
    kept, skipped = [], []
    for index, appendix in enumerate(appendices, start=1):
        number = appendix.number or str(index).zfill(2)
        heading_markers = markers_in(appendix.heading_line) + [
            n for line in appendix.title_lines for n in markers_in(line)
        ]
        for n in heading_markers:
            owners.setdefault(n, {**NO_OWNER, "unit": f"pl{number}"})
        reason = appendix.is_form()
        title = appendix_title(appendix)
        pages_used = [appendix.page_start] + [p for p, _ in appendix.lines]
        entry = {
            "number": number,
            "heading": appendix.heading,
            "title": title,
            "footnotes": sorted(set(heading_markers)),
            "page_start": min(pages_used),
            "page_end": max(pages_used),
        }
        if reason:
            skipped.append({**entry, "reason": reason})
            continue
        lines = [(page, line) for page, line in appendix.lines[len(appendix.title_lines) :]]
        table = parse_appendix([(page, line) for page, line in lines if line.strip()])
        if table is not None:  # rows rendered with their column labels (ingestion/tables.py)
            rendered = table.lines()
            warnings += [f"Phụ lục {number}: {w}" for w in table.warnings]
            kept.append(
                {
                    **entry,
                    "text": "\n".join(text for text, _ in rendered),
                    "line_pages": [pair for _, pair in rendered],
                    "table": table.to_dict(),
                }
            )
            continue
        # Table superscripts in the body are the table's own notes: "[^1]" -> "(1)".
        body = [
            (page, SPACES.sub(" ", MARKER.sub(lambda m: f"({m.group(1)})", line)).strip())
            for page, line in lines
            if line.strip()
        ]
        kept.append(
            {
                **entry,
                "text": "\n".join(t for _, t in body),
                "line_pages": [[p, p] for p, _ in body],
            }
        )

    footnotes = []
    numbers = [note.number for note in notes]
    for note in notes:
        texts = note.texts()
        ref = owners.get(note.number)
        if ref is None:
            warnings.append(f"footnote [^{note.number}] has no marker in the text")
        footnotes.append(
            {
                "number": note.number,
                "text": "\n".join(texts),
                "head": texts[0] if texts else "",
                **parse_footnote_head(texts[0] if texts else ""),
                **(ref or NO_OWNER),
                "pages": note.pages,
                "continued": note.continued,
            }
        )
    for number in sorted(set(owners) - set(numbers)):
        warnings.append(f"marker [^{number}] has no footnote text")

    preamble_start, preamble_end = parser.preamble.pages()
    return {
        "slug": doc.get("slug"),
        "doc_id": doc.get("doc_id"),
        "title": doc.get("title"),
        "preamble": {
            "text": parser.preamble.text(),
            "footnotes": parser.preamble.own_markers(),
            "page_start": preamble_start,
            "page_end": preamble_end,
        },
        "tree": [_node(unit) for unit in parser.roots],
        "footnotes": footnotes,
        "appendices": kept,
        "skipped_appendices": skipped,
        "body_end": parser.body_end,
        "capital_joins": parser.capital_joins,
        "max_quote_paragraphs": parser.max_quote_paragraphs,
        "warnings": warnings,
    }


# --- report and CLI ---------------------------------------------------------------------------


def iter_nodes(nodes: list[dict[str, Any]]):
    for node in nodes:
        yield node
        yield from iter_nodes(node["children"])


def summarize(parsed: dict[str, Any]) -> dict[str, Any]:
    nodes = list(iter_nodes(parsed["tree"]))
    kinds = ("chapter", "section", "article", "clause", "point")
    count = {kind: sum(1 for n in nodes if n["type"] == kind) for kind in kinds}
    notes = parsed["footnotes"]
    return {
        "slug": parsed["slug"],
        "status": "ok",
        "counts": count,
        "article_numbers": [n["number"] for n in nodes if n["type"] == "article"],
        "footnotes": {
            "total": len(notes),
            "linked_to_unit": sum(1 for f in notes if f["unit"] not in (None, "preamble")),
            "linked_to_preamble": sum(1 for f in notes if f["unit"] == "preamble"),
            "unlinked": [f["number"] for f in notes if f["unit"] is None],
            "continued": [f["number"] for f in notes if f["continued"]],
            "without_action": [f["number"] for f in notes if f["action"] is None],
            "without_date": [f["number"] for f in notes if f["effective_date"] is None],
        },
        "repealed": [n["id"] for n in nodes if n["repealed"]],
        "appendices_kept": [
            {"number": a["number"], "title": a["title"], "pages": [a["page_start"], a["page_end"]]}
            for a in parsed["appendices"]
        ],
        "appendices_skipped": [
            {"number": a["number"], "title": a["title"], "reason": a["reason"]}
            for a in parsed["skipped_appendices"]
        ],
        "body_end": parsed["body_end"],
        "capital_joins": parsed["capital_joins"],
        "max_quote_paragraphs": parsed["max_quote_paragraphs"],
        "warnings": parsed["warnings"],
    }


def print_summary(rows: list[dict[str, Any]]) -> None:
    head = f"{'slug':<24} | chương | mục | điều | khoản | điểm | footnotes | appendices kept/skip"
    print(head)
    print("-" * len(head))
    for r in rows:
        if r["status"] != "ok":
            print(f"{r['slug']:<24} | {r['status']}")
            continue
        c, f = r["counts"], r["footnotes"]
        print(
            f"{r['slug']:<24} | {c['chapter']:>6} | {c['section']:>3} | {c['article']:>4} |"
            f" {c['clause']:>5} | {c['point']:>4} | {f['total']:>9} |"
            f" {len(r['appendices_kept'])}/{len(r['appendices_skipped'])}"
        )
    for r in rows:
        if r["status"] != "ok":
            continue
        f = r["footnotes"]
        print(f"\n== {r['slug']}")
        print(f"  body ends: {r['body_end']['reason']} on page {r['body_end']['page']}")
        print(
            f"  footnotes: {f['total']} total, {f['linked_to_unit']} linked to a unit,"
            f" {f['linked_to_preamble']} to the preamble, unlinked {f['unlinked']},"
            f" continued {f['continued']}, no action {f['without_action']},"
            f" no date {f['without_date']}"
        )
        print(f"  repealed units: {r['repealed']}")
        for a in r["appendices_kept"]:
            print(f"  appendix kept: {a['number']} {a['title']!r} pages {a['pages']}")
        for a in r["appendices_skipped"]:
            print(f"  appendix skipped: {a['number']} {a['title']!r} ({a['reason']})")
        joins = r["capital_joins"]
        print(f"  blocks joined after a full-width line (capital start): {len(joins)}")
        for j in joins[:3]:
            print(f"    page {j['page']}: ...{j['before']!r} + {j['after']!r}...")
        for w in r["warnings"]:
            print(f"  WARNING {w}")


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--only", nargs="+", metavar="SLUG", help="parse only these slugs")
    args = parser.parse_args(argv)

    docs = load_metadata()
    if args.only:
        unknown = set(args.only) - {d["slug"] for d in docs}
        if unknown:
            print(f"Unknown slug(s): {', '.join(sorted(unknown))}")
            return 1
        docs = [d for d in docs if d["slug"] in args.only]

    PARSED_DIR.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    for doc in docs:
        path = TEXT_DIR / f"{doc['slug']}.txt"
        if not path.exists():
            rows.append({"slug": doc["slug"], "status": "skipped: no extracted text"})
            continue
        parsed = parse_document(path.read_text(encoding="utf-8"), doc)
        out = PARSED_DIR / f"{doc['slug']}.json"
        with out.open("w", encoding="utf-8", newline="\n") as fh:
            json.dump(parsed, fh, ensure_ascii=False, indent=2)
        rows.append(summarize(parsed))

    print_summary(rows)
    payload = {"generated_at": datetime.now(VN_TZ).isoformat(timespec="seconds"), "documents": rows}
    with REPORT_PATH.open("w", encoding="utf-8", newline="\n") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)
    parsed_dir, report = PARSED_DIR.relative_to(ROOT), REPORT_PATH.relative_to(ROOT)
    print(f"\nParsed files in {parsed_dir}; report in {report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
