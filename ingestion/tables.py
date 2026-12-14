"""Appendix tables: the TABLE blocks of the extract format, merged and rendered row by row.

ingestion/extract.py writes each ruled table it finds (header starting with "STT") as a block:

    <<<TABLE>>>
    <the column labels, joined with " | ">
    <one line per row: its cells joined with " | "; an empty cell is empty>
    <<<END TABLE>>>

A table that runs over several pages has one block per page, each with the same labels. For a
kept appendix, ingestion/legal_parser.py calls parse_appendix(), which:
- merges the blocks. A row whose first cell (STT) is empty continues the row above it, cell by
  cell: that is a cell running over a page break;
- reads each row:
  - a roman-numeral STT with no values is a section (the customer type, "I. Khách hàng cá nhân");
  - a description cell that starts "Nhóm I.3:" names group I.3;
  - a cell "Giao dịch loại C" names type C;
  - any other row is named by its STT;
- renders a row as one line per labelled cell, each naming its row: "Nhóm I.3 – Giao dịch loại C:
  …". An empty cell reads "(để trống)";
- joins the lines outside the table into paragraphs: the intro before the table ("(Ban hành kèm
  theo …)") and the legend after it ("Ghi chú:", "G: …", "(1) …", "- …"). A line continues the
  paragraph before it unless that one ends with . ; : ! ? or the line starts a symbol definition,
  a note "(n)", a list item "- " or "+ ", or "Ghi chú:";
- classifies the legend paragraphs: the "Ghi chú:" header, a symbol definition ("G: …",
  "Tksth: …"), a numbered note ("(1) …") or a general note (any other paragraph).

Footnote marks [^n] inside an appendix are the table's own notes and become (n).

legend_entries(table, row) gives the legend a row's chunk carries:
- the definitions of the symbols its cells use;
- the numbered notes its marks, or its section's marks, point to;
- every general note;
- the "Ghi chú:" header in front when anything is carried.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import asdict, dataclass, field
from typing import Any


def _nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)


TABLE_START = "<<<TABLE>>>"
TABLE_END = "<<<END TABLE>>>"
CELL_SEPARATOR = " | "
EMPTY_CELL = _nfc("(để trống)")
LABEL_SEPARATOR = " – "
LEGEND_HEADER = _nfc("Ghi chú:")

MARKER = re.compile(r"\[\^(\d+)\]")
NOTE_MARK = re.compile(r"\((\d+)\)")
SPACES = re.compile(r"\s+")
ROMAN = re.compile(r"^[IVXLC]+$")
GROUP = re.compile(_nfc(r"^Nhóm\s+([IVXLC]+\.\d+)\s*:\s*(.*)$"))
TYPE = re.compile(_nfc(r"^Giao dịch loại\s+([A-Z]\d?)$"))
SYMBOL = re.compile(r"^([A-Za-z][A-Za-z0-9]{0,7}):\s")
NOTE = re.compile(r"^\((\d+)\)\s")
LIST_ITEM = re.compile(r"^[-+]\s")
TERMINAL = (".", ";", ":", "!", "?")
DOC_NUMBER_END = re.compile(_nfc(r"\d+/[0-9A-Za-zĐđ/-]*[/-]$"))
DOC_NUMBER_NEXT = re.compile(_nfc(r"^[0-9A-ZĐ]"))


def clean(text: str) -> str:
    """Footnote marks [^n] become (n); runs of spaces collapse."""
    return SPACES.sub(" ", MARKER.sub(lambda m: f"({m.group(1)})", text)).strip()


def split_cells(line: str) -> list[str]:
    return [cell.strip() for cell in line.split("|")]


@dataclass
class Row:
    kind: str  # "section", "nhom" (a group), "loai" (a type) or "dong" (any other row)
    key: str  # "I", "I.3", "C", "1"
    name: str | None  # "I. Khách hàng cá nhân", "Nhóm I.3", "Giao dịch loại C"; None for "dong"
    section: str | None  # the section a row sits under, as rendered ("II. Khách hàng tổ chức(3)")
    cells: list[str]
    pages: list[int]  # [first, last]
    lines: list[str] = field(default_factory=list)


@dataclass
class Entry:
    kind: str  # "header", "symbol", "note" or "general"
    key: str | None  # the symbol ("Tksth") or the note number ("1")
    text: str
    pages: list[int]


@dataclass
class AppendixTable:
    labels: list[str]
    intro: list[Entry]
    rows: list[Row]
    legend: list[Entry]
    warnings: list[str] = field(default_factory=list)

    def lines(self) -> list[tuple[str, list[int]]]:
        """Every rendered line in reading order: intro, rows (sections included), legend."""
        out = [(e.text, list(e.pages)) for e in self.intro]
        for row in self.rows:
            out += [(line, list(row.pages)) for line in row.lines]
        out += [(e.text, list(e.pages)) for e in self.legend]
        return out

    def to_dict(self) -> dict[str, Any]:
        return {
            "labels": self.labels,
            "intro": [asdict(e) for e in self.intro],
            "rows": [asdict(r) for r in self.rows],
            "legend": [asdict(e) for e in self.legend],
        }


# --- paragraphs outside the table -------------------------------------------------------------


def entry_kind(text: str) -> tuple[str, str | None]:
    if text == LEGEND_HEADER:
        return "header", None
    m = SYMBOL.match(text)
    if m:
        return "symbol", m.group(1)
    m = NOTE.match(text)
    if m:
        return "note", m.group(1)
    return "general", None


def starts_entry(text: str) -> bool:
    return bool(
        text.startswith(LEGEND_HEADER)
        or SYMBOL.match(text)
        or NOTE.match(text)
        or LIST_ITEM.match(text)
    )


def paragraphs(lines: list[tuple[int, str]]) -> list[Entry]:
    """Lines joined into paragraphs (see the module docstring)."""
    out: list[Entry] = []
    for page, raw in lines:
        text = clean(raw)
        if not text:
            continue
        if out and not out[-1].text.endswith(TERMINAL) and not starts_entry(text):
            wrapped_number = DOC_NUMBER_END.search(out[-1].text) and DOC_NUMBER_NEXT.match(text)
            glue = "" if wrapped_number else " "
            out[-1].text += glue + text
            out[-1].pages[1] = page
            continue
        kind, key = entry_kind(text)
        out.append(Entry(kind, key, text, [page, page]))
    return out


# --- rows -------------------------------------------------------------------------------------


def render_row(row: Row, labels: list[str], description: str | None) -> list[str]:
    """One line per labelled cell; each line names its row."""
    prefix = f"{row.name}{LABEL_SEPARATOR}" if row.name else ""
    lines = []
    if description is not None and len(labels) > 1:
        lines.append(f"{prefix}{labels[1]}: {description or EMPTY_CELL}")
    for label, value in zip(labels[2:], row.cells[2:], strict=False):
        lines.append(f"{prefix}{label}: {value or EMPTY_CELL}")
    return lines


def read_rows(merged: list[Row], labels: list[str]) -> list[Row]:
    """Name and render each merged row (see the module docstring)."""
    section: str | None = None
    for index, row in enumerate(merged, start=1):
        stt = row.cells[0]
        desc = row.cells[1] if len(row.cells) > 1 else ""
        values = row.cells[2:]
        if ROMAN.match(stt) and not any(values):
            row.kind, row.key, row.name = "section", stt, f"{stt}. {desc}".strip()
            section = row.name
            row.lines = [row.name]
            continue
        row.section = section
        group, kind_c = GROUP.match(desc), TYPE.match(desc)
        if group:
            row.kind, row.key, row.name = "nhom", group.group(1), _nfc(f"Nhóm {group.group(1)}")
            description: str | None = group.group(2)
        elif kind_c:
            row.kind, row.key, row.name = "loai", kind_c.group(1), desc
            description = None
        else:
            row.kind, row.key, row.name = "dong", stt or str(index), None
            description = desc
        row.lines = render_row(row, labels, description)
    return merged


def merge_rows(
    blocks: list[tuple[list[str], list[tuple[int, list[str]]]]], warnings: list[str]
) -> tuple[list[str], list[Row]]:
    """The labels of the first block and the rows of all blocks, continuations merged."""
    labels = blocks[0][0]
    merged: list[Row] = []
    for block_labels, rows in blocks:
        if block_labels != labels:
            warnings.append(f"table labels differ between pages: {block_labels!r}")
        for page, cells in rows:
            if len(cells) != len(labels):
                warnings.append(
                    f"page {page}: a table row has {len(cells)} cells, not {len(labels)}"
                )
                cells = (cells + [""] * len(labels))[: len(labels)]
            cells = [clean(c) for c in cells]
            if not any(cells):
                continue
            if cells[0] == "" and merged:
                prev = merged[-1]
                prev.cells = [
                    f"{a} {b}".strip() if b else a for a, b in zip(prev.cells, cells, strict=True)
                ]
                prev.pages[1] = page
                continue
            merged.append(Row("", "", None, None, cells, [page, page]))
    return labels, merged


def parse_appendix(lines: list[tuple[int, str]]) -> AppendixTable | None:
    """The appendix's table, intro and legend; None when its lines hold no TABLE block."""
    if not any(line.strip() == TABLE_START for _, line in lines):
        return None
    warnings: list[str] = []
    before: list[tuple[int, str]] = []
    after: list[tuple[int, str]] = []
    blocks: list[tuple[list[str], list[tuple[int, list[str]]]]] = []
    current: tuple[list[str], list[tuple[int, list[str]]]] | None = None
    for page, raw in lines:
        line = raw.strip()
        if line == TABLE_START:
            if after:
                warnings.append(f"page {page}: text between table blocks, kept with the legend")
            current = ([], [])
            continue
        if line == TABLE_END:
            if current is not None and current[0]:
                blocks.append(current)
            current = None
            continue
        if current is not None:
            cells = split_cells(line)
            if not current[0]:
                current[0].extend(cells)
            else:
                current[1].append((page, cells))
            continue
        (after if blocks else before).append((page, line))
    if current is not None:
        warnings.append("a table block has no end line")
        if current[0]:
            blocks.append(current)
    if not blocks:
        return None
    labels, merged = merge_rows(blocks, warnings)
    rows = read_rows(merged, labels)
    keys = [r.key for r in rows if r.kind != "section"]
    for key in sorted({k for k in keys if keys.count(k) > 1}):
        warnings.append(f"two table rows share the key {key!r}")
    return AppendixTable(labels, paragraphs(before), rows, paragraphs(after), warnings)


# --- what a row's chunk carries ---------------------------------------------------------------


def uses_symbol(text: str, symbol: str) -> bool:
    return re.search(rf"(?<!\w){re.escape(symbol)}(?!\w)", text) is not None


def legend_entries(table: dict[str, Any], row: dict[str, Any]) -> list[dict[str, Any]]:
    """The legend entries a row's chunk carries (see the module docstring)."""
    text = "\n".join([*row["lines"], row.get("section") or ""])
    marks = set(NOTE_MARK.findall(text))
    picked = []
    for entry in table["legend"]:
        kind = entry["kind"]
        if (
            kind == "general"
            or (kind == "symbol" and uses_symbol(text, entry["key"]))
            or (kind == "note" and entry["key"] in marks)
        ):
            picked.append(entry)
    header = next((e for e in table["legend"] if e["kind"] == "header"), None)
    return [header, *picked] if picked and header is not None else picked


def section_label(section: str | None) -> str | None:
    """'II. Khách hàng tổ chức(3)' -> 'II. Khách hàng tổ chức' (note marks off)."""
    if not section:
        return None
    return SPACES.sub(" ", NOTE_MARK.sub("", section)).strip()


def section_name(section: str | None) -> str | None:
    """'II. Khách hàng tổ chức(3)' -> 'Khách hàng tổ chức'."""
    label = section_label(section)
    return label.split(". ", 1)[1] if label and ". " in label else label


def row_chunk_suffix(row: dict[str, Any]) -> str:
    """'nhom-i-3', 'loai-c' or 'dong-1': the chunk id part after 'pl{NN}-'."""
    key = row["key"].lower().replace(".", "-")
    return f"{row['kind']}-{key}"
