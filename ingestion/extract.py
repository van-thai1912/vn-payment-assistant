"""Extract plain text from the raw documents into data/processed/text/{slug}.txt.

Usage:
    uv run python -m ingestion.extract              # every document in data/metadata.yaml
    uv run python -m ingestion.extract --only SLUG

PDF text is rebuilt from PyMuPDF spans: one output line per PDF line, a blank line between
blocks, and a "<<<PAGE n>>>" line at the start of every page. Footnote reference numbers
(digit-only spans that are superscript or clearly smaller than the text around them) become
"[^n]", both in the body ("ví điện tử[^2]") and at the start of the footnote itself, so the
two can be matched later. Word merges adjacent references into one span such as "1,2"; that
becomes "[^1],[^2]". DOCX text comes from python-docx in document order. All output is
Unicode NFC. This step does not remove headers, footers or other noise: the parser does that.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import unicodedata
from collections import Counter
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import docx
import pymupdf
from docx.table import Table

from ingestion.metadata import ROOT, load_metadata

TEXT_DIR = ROOT / "data" / "processed" / "text"
REPORT_PATH = ROOT / "data" / "processed" / "extract_report.json"
VN_TZ = timezone(timedelta(hours=7))

PAGE_MARKER = "<<<PAGE {n}>>>"
TEXT_FLAGS = pymupdf.TEXTFLAGS_DICT & ~pymupdf.TEXT_PRESERVE_IMAGES
SUPERSCRIPT_FLAG = pymupdf.TEXT_FONT_SUPERSCRIPT
SMALL_FONT_RATIO = 0.8  # a number span below 0.8 x the line's main font size is a marker
MIN_PAGE_CHARS = 100  # fewer non-whitespace characters than this = "almost no text"
MAX_EMPTY_RATIO = 0.5  # more than this share of near-empty pages = "likely scanned"

DIEU_PREFIX = unicodedata.normalize("NFC", "Điều ")
_DIGITS = re.compile(r"[0-9]+")
_NUMBER_LIST = re.compile(r"[0-9]+(?:,[0-9]+)*")  # "2" or adjacent references "1,2"
_MARKER = re.compile(r"\[\^([0-9]+)\]")
_SPACES = re.compile(r"\s+")


# --- normalization --------------------------------------------------------------------------


def normalize_text(text: str) -> str:
    """Unicode NFC and LF line endings. Tone-mark placement and case are left as they are."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    return unicodedata.normalize("NFC", text)


def visible_chars(text: str) -> int:
    return sum(1 for ch in text if not ch.isspace())


# --- PDF: spans -> lines -> blocks -> pages ---------------------------------------------------


def _is_number_span(span: dict[str, Any]) -> bool:
    return _NUMBER_LIST.fullmatch(span["text"].strip()) is not None


def main_font_size(spans: Iterable[dict[str, Any]]) -> float | None:
    """The font size that carries the most non-whitespace characters (ties: the larger)."""
    weights: Counter[float] = Counter()
    for span in spans:
        count = visible_chars(span["text"])
        if count:
            weights[round(span["size"], 1)] += count
    if not weights:
        return None
    return max(weights.items(), key=lambda item: (item[1], item[0]))[0]


def is_footnote_marker(span: dict[str, Any], ref_size: float | None) -> bool:
    """A digits-only span ("2", or "1,2") that is superscript or under 0.8 x the reference size."""
    if not _is_number_span(span):
        return False
    if span["flags"] & SUPERSCRIPT_FLAG:
        return True
    return ref_size is not None and span["size"] < SMALL_FONT_RATIO * ref_size


def _render_span(span: dict[str, Any], ref_size: float | None) -> str:
    text = span["text"]
    if not is_footnote_marker(span, ref_size):
        return text
    core = text.strip()
    start = text.index(core)
    markers = ",".join(f"[^{number}]" for number in core.split(","))
    return f"{text[:start]}{markers}{text[start + len(core) :]}"


def render_line(line: dict[str, Any], block_ref: float | None) -> str:
    """Join a line's spans as they are (no added spaces); footnote numbers become [^n]."""
    spans = line["spans"]
    ref = main_font_size(s for s in spans if not _is_number_span(s)) or block_ref
    return "".join(_render_span(span, ref) for span in spans).rstrip()


def render_page(page_dict: dict[str, Any]) -> str:
    """One output line per PDF line, a blank line between blocks; image blocks are skipped."""
    blocks_out: list[str] = []
    for block in page_dict["blocks"]:
        if block.get("type", 0) != 0:
            continue
        spans = [span for line in block["lines"] for span in line["spans"]]
        block_ref = main_font_size(s for s in spans if not _is_number_span(s))
        if block_ref is None:  # e.g. a page number alone in its block
            block_ref = main_font_size(spans)
        lines = [render_line(line, block_ref) for line in block["lines"]]
        lines = [line for line in lines if line.strip()]
        if lines:
            blocks_out.append("\n".join(lines))
    return "\n\n".join(blocks_out)


def extract_pdf_pages(path: Path) -> list[str]:
    with pymupdf.open(path) as pdf:
        return [
            normalize_text(render_page(page.get_text("dict", flags=TEXT_FLAGS))) for page in pdf
        ]


def join_pages(pages: list[str]) -> str:
    parts: list[str] = []
    for number, text in enumerate(pages, start=1):
        parts.append(PAGE_MARKER.format(n=number))
        if text:
            parts.append(text)
    return "\n".join(parts) + "\n"


# --- DOCX -----------------------------------------------------------------------------------


def extract_docx_text(path: Path) -> str:
    """Paragraphs and table rows in document order; table cells joined with " | "."""
    document = docx.Document(str(path))
    lines: list[str] = []
    for item in document.iter_inner_content():
        if isinstance(item, Table):
            for row in item.rows:
                cells: list[str] = []
                seen: set[int] = set()
                for cell in row.cells:  # merged cells repeat: keep each one once
                    if id(cell._tc) in seen:
                        continue
                    seen.add(id(cell._tc))
                    cells.append(cell.text.strip())
                if any(cells):
                    lines.append(" | ".join(cells))
        elif item.text.strip():
            lines.append(item.text.strip())
    return normalize_text("\n".join(lines) + "\n")


# --- checks and diagnostics -----------------------------------------------------------------


def is_likely_scanned(
    char_counts: list[int],
    min_chars: int = MIN_PAGE_CHARS,
    max_empty_ratio: float = MAX_EMPTY_RATIO,
) -> bool:
    """True when more than `max_empty_ratio` of the pages have fewer than `min_chars` chars."""
    if not char_counts:
        return True
    near_empty = sum(1 for count in char_counts if count < min_chars)
    return near_empty / len(char_counts) > max_empty_ratio


def footnote_marker_stats(text: str) -> dict[str, Any]:
    """Count [^n] markers in the body and footnote lines that start with [^n], and pair them."""
    inline: Counter[str] = Counter()
    notes: Counter[str] = Counter()
    for line in text.splitlines():
        rest = line.lstrip()
        match = _MARKER.match(rest)
        if match:
            notes[match.group(1)] += 1
            rest = rest[match.end() :]
        for marker in _MARKER.finditer(rest):
            inline[marker.group(1)] += 1
    return {
        "inline_markers": sum(inline.values()),
        "footnote_lines": sum(notes.values()),
        "inline_without_footnote": sorted(set(inline) - set(notes), key=int),
        "footnote_without_inline": sorted(set(notes) - set(inline), key=int),
    }


def dieu_line_stats(text: str, samples: int = 3) -> dict[str, Any]:
    """Lines that start with "Điều ": real Unicode text has many, legacy-font text has none."""
    lines = [line.strip() for line in text.splitlines() if line.lstrip().startswith(DIEU_PREFIX)]
    return {"count": len(lines), "samples": lines[:samples]}


def find_repeated_edge_lines(
    pages: list[str], edge: int = 2, min_ratio: float = 0.3
) -> list[dict[str, Any]]:
    """Header/footer candidates: first and last `edge` lines of each page, digits as "#",
    that appear on at least `min_ratio` of the pages (and on at least 2 pages)."""
    if len(pages) < 2:
        return []
    counts: Counter[str] = Counter()
    examples: dict[str, str] = {}
    for page in pages:
        lines = [line.strip() for line in page.splitlines() if line.strip()]
        forms = set()
        for line in lines[:edge] + lines[edge:][-edge:]:
            form = _SPACES.sub(" ", _DIGITS.sub("#", line))
            forms.add(form)
            examples.setdefault(form, line)
        counts.update(forms)
    threshold = max(2, math.ceil(min_ratio * len(pages)))
    ranked = sorted(counts.items(), key=lambda item: (-item[1], item[0]))  # stable across runs
    return [
        {"form": form, "pages": count, "example": examples[form]}
        for form, count in ranked
        if count >= threshold
    ]


# --- per document ---------------------------------------------------------------------------


@dataclass
class DocReport:
    slug: str
    file_type: str
    pages: int | None
    characters: int
    likely_scanned: bool
    status: str
    near_empty_pages: list[int] = field(default_factory=list)
    dieu_lines: dict[str, Any] = field(default_factory=dict)
    footnotes: dict[str, Any] = field(default_factory=dict)
    repeated_edge_lines: list[dict[str, Any]] = field(default_factory=list)


def extract_document(doc: dict[str, Any], root: Path = ROOT, out_dir: Path = TEXT_DIR) -> DocReport:
    slug = doc["slug"]
    path = root / doc["local_path"]
    ext = path.suffix.lower().lstrip(".")
    if not path.exists():
        return DocReport(slug, ext, None, 0, False, "manual download needed")
    if ext == "doc":
        return DocReport(slug, ext, None, 0, False, "skipped: legacy .doc, convert it to .docx")

    if ext == "pdf":
        pages = extract_pdf_pages(path)
        text = join_pages(pages)
        counts = [visible_chars(page) for page in pages]
        report = DocReport(
            slug,
            ext,
            len(pages),
            sum(len(page) for page in pages),
            is_likely_scanned(counts),
            "ok",
            near_empty_pages=[n for n, c in enumerate(counts, start=1) if c < MIN_PAGE_CHARS],
            repeated_edge_lines=find_repeated_edge_lines(pages),
        )
    elif ext == "docx":
        text = extract_docx_text(path)
        report = DocReport(
            slug, ext, None, len(text), is_likely_scanned([visible_chars(text)]), "ok"
        )
    else:
        return DocReport(slug, ext, None, 0, False, f"skipped: unsupported file type .{ext}")

    report.dieu_lines = dieu_line_stats(text)
    report.footnotes = footnote_marker_stats(text)
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / f"{slug}.txt").open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
    return report


# --- CLI ------------------------------------------------------------------------------------


def print_summary(reports: list[DocReport]) -> None:
    print(f"{'slug':<24} | type | pages | characters | likely scanned | status")
    print(f"{'-' * 24}-|------|-------|------------|----------------|-------")
    for r in reports:
        pages = "-" if r.pages is None else str(r.pages)
        scanned = "YES" if r.likely_scanned else "no"
        row = f"{r.slug:<24} | {r.file_type:<4} | {pages:>5} | {r.characters:>10} | {scanned:<14}"
        print(f"{row} | {r.status}")
    for r in reports:
        if r.status != "ok":
            continue
        print(f"\n== {r.slug}")
        if r.near_empty_pages:
            print(f"  near-empty pages: {r.near_empty_pages}")
        print(f"  lines starting with 'Điều ': {r.dieu_lines['count']}")
        for sample in r.dieu_lines["samples"]:
            print(f"    {sample}")
        f = r.footnotes
        print(
            f"  footnote markers: {f['inline_markers']} in the body, {f['footnote_lines']} footnote"
            f" lines; body without footnote: {f['inline_without_footnote']};"
            f" footnote without body marker: {f['footnote_without_inline']}"
        )
        if r.pages:
            print(f"  repeated first/last lines (on >= 30% of {r.pages} pages):")
            for item in r.repeated_edge_lines or [{"form": "(none)", "pages": 0, "example": ""}]:
                print(f"    {item['pages']:>3}x  {item['form']!r}  e.g. {item['example']!r}")


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--only", nargs="+", metavar="SLUG", help="extract only these slugs")
    args = parser.parse_args(argv)

    docs = load_metadata()
    if args.only:
        unknown = set(args.only) - {d["slug"] for d in docs}
        if unknown:
            print(f"Unknown slug(s): {', '.join(sorted(unknown))}")
            return 1
        docs = [d for d in docs if d["slug"] in args.only]

    reports = [extract_document(doc) for doc in docs]
    print_summary(reports)

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "generated_at": datetime.now(VN_TZ).isoformat(timespec="seconds"),
        "pymupdf_version": pymupdf.__version__,
        "settings": {
            "small_font_ratio": SMALL_FONT_RATIO,
            "min_page_chars": MIN_PAGE_CHARS,
            "max_empty_ratio": MAX_EMPTY_RATIO,
        },
        "documents": [asdict(r) for r in reports],
    }
    with REPORT_PATH.open("w", encoding="utf-8", newline="\n") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)
    text_dir, report = TEXT_DIR.relative_to(ROOT), REPORT_PATH.relative_to(ROOT)
    print(f"\nText files in {text_dir}; report in {report}")
    return 0 if all(r.status == "ok" for r in reports) else 1


if __name__ == "__main__":
    raise SystemExit(main())
