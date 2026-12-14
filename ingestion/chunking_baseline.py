"""Fixed-size baseline chunks for the chunking ablation: data/processed/chunks_fixed.jsonl.

Usage:
    uv run python -m ingestion.chunking_baseline [--size 1200] [--overlap 200]

Reads data/processed/parsed/{slug}.json (from ingestion.legal_parser) and data/metadata.yaml.

- One text stream per document:
  - the body in reading order: Chương, Mục and "Điều N. title" heading lines, then each unit's
    own text;
  - then the kept appendices: "Phụ lục NN. title" and their lines, which for a table are the
    rendered lines: intro, sections, one line per labelled cell, legend; each line once.
- Windows of about `size` characters run over the stream.
  - A window ends at whitespace.
  - The next one starts at the beginning of the word that holds the character `overlap`
    characters before that end, so consecutive windows share at least `overlap` characters.
  - A tail of fewer than 300 new characters is added to the last window.
- Each note chunk that ingestion.chunking builds (footnote notes, pending-amendment notes) is
  windowed on its own, without its breadcrumb line.
- Windows have no breadcrumb and no "Ghi chú" amendment lines: that is the structure-aware part
  the ablation measures.
- Each record lists the units it covers, meaning at least one non-whitespace character of the
  unit is in the window:
  - {"article", "clause"}: clause is null for an article heading or intro;
  - {"appendix"};
  - {"note"}: the note chunk's id suffix, e.g. "fn50".
- Records: chunk id `{slug}#w{K}`, kind "fixed", source "body" or "note".
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

from ingestion.chunking import DocContext, note_chunks, page_pair
from ingestion.legal_parser import PARSED_DIR
from ingestion.metadata import ROOT, load_metadata

FIXED_PATH = ROOT / "data" / "processed" / "chunks_fixed.jsonl"
SIZE = 1200
OVERLAP = 200
MIN_TAIL = 300  # a tail with fewer new characters than this joins the last window
SNAP = 100  # how far back from the size limit to look for whitespace


@dataclass
class Span:
    start: int
    end: int
    unit: dict[str, str | None] | None
    page_start: int | None
    page_end: int | None


@dataclass
class Stream:
    """Lines joined with newlines; each line keeps its character span, unit and pages."""

    lines: list[str] = field(default_factory=list)
    spans: list[Span] = field(default_factory=list)
    length: int = 0

    def add(self, line: str, unit: dict[str, str | None] | None, pages: tuple[Any, Any]) -> None:
        line = line.strip()
        if not line:
            return
        if self.lines:
            self.length += 1  # the newline before this line
        start = self.length
        self.lines.append(line)
        self.length += len(line)
        self.spans.append(Span(start, self.length, unit, pages[0], pages[1]))

    @property
    def text(self) -> str:
        return "\n".join(self.lines)


def heading(prefix: str, node: dict[str, Any]) -> str:
    label = f"{prefix} {node['number']}"
    return f"{label}. {node['title']}" if node.get("title") else label


def own_lines(node: dict[str, Any]) -> Iterator[tuple[str, tuple[Any, Any]]]:
    lines = [line for line in node["text"].split("\n") if line]
    pages = node.get("paragraph_pages") or [[node["page_start"], node["page_end"]]] * len(lines)
    for line, pair in zip(lines, pages, strict=True):
        yield line, (pair[0], pair[1])


def document_stream(parsed: dict[str, Any]) -> Stream:
    """The body in reading order, then the kept appendices."""
    stream = Stream()

    def walk(nodes: list[dict[str, Any]], article: str | None, clause: str | None) -> None:
        for node in nodes:
            first_page = (node["page_start"], node["page_start"])
            kind = node["type"]
            if kind in ("chapter", "section"):
                stream.add(
                    heading("Chương" if kind == "chapter" else "Mục", node), None, first_page
                )
                walk(node["children"], None, None)
                continue
            if kind == "article":
                article, clause = node["number"], None
                unit: dict[str, str | None] = {"article": article, "clause": None}
                stream.add(heading("Điều", node), unit, first_page)
            elif kind == "clause":
                unit = {"article": article, "clause": node["number"]}
            else:  # point: belongs to its clause, or to the article when it has no clause
                unit = {"article": article, "clause": clause}
            for line, pages in own_lines(node):
                stream.add(line, unit, pages)
            next_clause = node["number"] if kind == "clause" else clause
            walk(node["children"], article, next_clause)

    walk(parsed["tree"], None, None)
    for appendix in parsed["appendices"]:
        unit = {"appendix": appendix["number"]}
        title = f"Phụ lục {appendix['number']}"
        if appendix["title"]:
            title += f". {appendix['title']}"
        stream.add(title, unit, (appendix["page_start"], appendix["page_start"]))
        lines = [line for line in appendix["text"].split("\n") if line]
        pages = appendix.get("line_pages") or [appendix["page_start"]] * len(lines)
        for line, page in zip(lines, pages, strict=True):
            first, last = page_pair(page)
            stream.add(line, unit, (first, last))
    return stream


def _last_space(text: str, hi: int, lo: int) -> int | None:
    for i in range(hi, lo - 1, -1):
        if text[i].isspace():
            return i
    return None


def _word_start(text: str, pos: int) -> int:
    """The start of the word at pos (stepping back off whitespace first)."""
    pos = max(pos, 0)
    while pos > 0 and text[pos].isspace():
        pos -= 1
    while pos > 0 and not text[pos - 1].isspace():
        pos -= 1
    return pos


def _trim(text: str, start: int, end: int) -> tuple[int, int]:
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return start, end


def window_bounds(
    text: str,
    size: int = SIZE,
    overlap: int = OVERLAP,
    min_tail: int = MIN_TAIL,
    snap: int = SNAP,
) -> list[tuple[int, int]]:
    """[start, end) character bounds of the windows over `text`."""
    if overlap >= size - snap:
        raise ValueError("overlap must be smaller than size - snap")
    n = len(text)
    bounds: list[tuple[int, int]] = []
    start = _trim(text, 0, n)[0]
    while start < n:
        limit = start + size
        if limit >= n:
            bounds.append((start, n))
            break
        cut = _last_space(text, limit, max(start + 1, limit - snap))
        end = cut if cut is not None else limit
        if n - end < min_tail:
            bounds.append((start, n))
            break
        bounds.append((start, end))
        start = max(_word_start(text, end - overlap), start + 1)
    return [b for b in (_trim(text, s, e) for s, e in bounds) if b[1] > b[0]]


def covered(stream: Stream, start: int, end: int) -> tuple[list[dict[str, Any]], list[int]]:
    """Units with at least one non-whitespace character in [start, end), and their pages."""
    text = stream.text
    units: list[dict[str, Any]] = []
    pages: list[int] = []
    for span in stream.spans:
        lo, hi = max(start, span.start), min(end, span.end)
        if lo >= hi or not text[lo:hi].strip():
            continue
        pages += [p for p in (span.page_start, span.page_end) if p]
        if span.unit is not None and span.unit not in units:
            units.append(span.unit)
    return units, pages


def fixed_record(
    doc: dict[str, Any],
    number: int,
    text: str,
    units: list[dict[str, Any]],
    pages: list[int],
    source: str,
    bounds: tuple[int, int],
) -> dict[str, Any]:
    return {
        "chunk_id": f"{doc['slug']}#w{number}",
        "slug": doc["slug"],
        "doc_id": doc["doc_id"],
        "doc_title": doc["title"],
        "doc_type": doc["doc_type"],
        "doc_status": doc["status"],
        "consolidated": bool(doc["consolidated"]),
        "chapter": None,
        "section": None,
        "article": None,
        "article_title": None,
        "clause": None,
        "part": None,
        "appendix": None,
        "kind": "fixed",
        "source": source,
        "text": text,
        "char_count": len(text),
        "repealed": False,
        "amendments": [],
        "effective_from": None,
        "page_start": min(pages) if pages else None,
        "page_end": max(pages) if pages else None,
        "units": units,
        "char_start": bounds[0],
        "char_end": bounds[1],
    }


def document_windows(
    doc: dict[str, Any],
    parsed: dict[str, Any],
    metadata: list[dict[str, Any]],
    parsed_docs: dict[str, Any],
    size: int = SIZE,
    overlap: int = OVERLAP,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    stream = document_stream(parsed)
    text = stream.text
    for start, end in window_bounds(text, size, overlap):
        units, pages = covered(stream, start, end)
        records.append(
            fixed_record(doc, len(records) + 1, text[start:end], units, pages, "body", (start, end))
        )
    for note in note_chunks(DocContext(doc, parsed), parsed, metadata, parsed_docs):
        content = "\n".join(note["text"].split("\n")[1:])  # without the breadcrumb line
        unit = {"note": note["chunk_id"].split("#", 1)[1]}
        pages = [p for p in (note["page_start"], note["page_end"]) if p]
        for start, end in window_bounds(content, size, overlap):
            records.append(
                fixed_record(
                    doc, len(records) + 1, content[start:end], [unit], pages, "note", (start, end)
                )
            )
    return records


def build_fixed_chunks(
    parsed_docs: dict[str, dict[str, Any]],
    metadata: list[dict[str, Any]],
    size: int = SIZE,
    overlap: int = OVERLAP,
) -> list[dict[str, Any]]:
    """All windows, document by document in metadata order."""
    records: list[dict[str, Any]] = []
    for doc in metadata:
        parsed = parsed_docs.get(doc["slug"])
        if parsed is not None:
            records += document_windows(doc, parsed, metadata, parsed_docs, size, overlap)
    return records


def uncovered_units(parsed: dict[str, Any], records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Body and appendix units that no window covers (should be none)."""
    units = {json.dumps(s.unit, sort_keys=True) for s in document_stream(parsed).spans if s.unit}
    seen = {json.dumps(u, sort_keys=True) for r in records for u in r["units"]}
    return [json.loads(u) for u in sorted(units - seen)]


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--size", type=int, default=SIZE)
    parser.add_argument("--overlap", type=int, default=OVERLAP)
    args = parser.parse_args(argv)

    metadata = load_metadata()
    parsed_docs = {}
    for doc in metadata:
        path = PARSED_DIR / f"{doc['slug']}.json"
        if path.exists():
            parsed_docs[doc["slug"]] = json.loads(path.read_text(encoding="utf-8"))
    records = build_fixed_chunks(parsed_docs, metadata, args.size, args.overlap)

    FIXED_PATH.parent.mkdir(parents=True, exist_ok=True)
    with FIXED_PATH.open("w", encoding="utf-8", newline="\n") as fh:
        for record in records:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"{'slug':<24} | windows | body note |  min | median |  max | uncovered units")
    print("-" * 80)
    problems = 0
    for doc in metadata:
        doc_records = [r for r in records if r["slug"] == doc["slug"]]
        if not doc_records:
            print(f"{doc['slug']:<24} | no parsed text")
            continue
        sizes = [r["char_count"] for r in doc_records]
        notes = sum(1 for r in doc_records if r["source"] == "note")
        missing = uncovered_units(parsed_docs[doc["slug"]], doc_records)
        problems += len(missing)
        print(
            f"{doc['slug']:<24} | {len(doc_records):>7} | {len(doc_records) - notes:>4}"
            f" {notes:>4} | {min(sizes):>4} | {int(statistics.median(sizes)):>6} |"
            f" {max(sizes):>4} | {missing or 'none'}"
        )
    print(f"\n{len(records)} windows in {FIXED_PATH.relative_to(ROOT)}")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
