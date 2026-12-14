"""Build retrieval chunks from the parsed documents: data/processed/chunks.jsonl.

Usage:
    uv run python -m ingestion.chunking

Reads data/processed/parsed/{slug}.json (from ingestion.legal_parser) and data/metadata.yaml.

- One chunk per Điều (`{slug}#d{N}`). An article over 1,800 characters becomes one chunk per
  khoản (`#d{N}-k{M}`); a khoản over 2,500 characters is split between điểm into parts of about
  1,500 characters (`#d{N}-k{M}-p{K}`). A khoản without điểm, or an article without khoản, over
  2,500 characters is split between paragraphs (`#d{N}-k{M}-p{K}`, `#d{N}-p{K}`). A lead-in of
  400 characters or less (the article intro, the khoản's first sentence) is repeated in every
  chunk or part of its unit.
- A kept appendix with a table (ingestion/tables.py) gets one chunk per table row:
  - Chunk ids:
    - `#pl{NN}-nhom-{group}`: a group, e.g. `#pl01-nhom-i-3` for Nhóm I.3;
    - `#pl{NN}-loai-{type}`: a type, e.g. `#pl02-loai-c`;
    - `#pl{NN}-dong-{stt}`: a row with neither name, e.g. `#pl03-dong-1`.
  - Breadcrumb: "… > Phụ lục NN. <title> > <section, e.g. I. Khách hàng cá nhân> > <row name>".
  - Content, in this order:
    1. the row's rendered lines;
    2. the appendix intro ("(Ban hành kèm theo …)");
    3. the dated note line;
    4. the legend entries the row uses (ingestion.tables.legend_entries).
    So only legend text can fall past the embedder's token limit. `legend_line` is the index of
    the first legend line (null without one).
  - Fields: appendix_row ("I.3", "C", "1"), appendix_row_name ("Nhóm I.3", "Giao dịch loại C",
    null) and appendix_section ("Khách hàng cá nhân" or null).
  A kept appendix without a table is split at line boundaries into parts of about 1,500
  characters (`#pl{NN}-p{K}`).
- Footnotes with no action that are not in the preamble (they quote the amending texts' final
  articles, with staged effective dates) become note chunks (`#fn{n}`). Each amended_by entry
  whose document is in the metadata but not in the corpus gets a note chunk built from the
  metadata (`#amended-by-{slug}`), unless the corpus already holds that amending document's
  text through a consolidated text (ingestion.metadata.text_holder).
- Text = a breadcrumb line "{doc_id} – {title} > Chương … > Mục … > Điều …", the content with
  [^n] markers removed, then one "Ghi chú: …" line per amendment footnote in the chunk.
  "(được bãi bỏ)" becomes "(được bãi bỏ theo <document>, từ <date>)".
- Articles listed in the document's `repealed_parts` (metadata) keep their text; every chunk of
  such an article is flagged repealed and ends with a "Ghi chú: Điều N được bãi bỏ theo …" line,
  also recorded in its amendments (footnote null).
- A footnote that quotes when the amending provision starts to apply ("thời gian áp dụng các quy
  định tại Điều 3, Điều 10 … kể từ ngày …", khoản 2, 3 Điều 12 of TT 77/2025) adds those dates
  to its note line ("áp dụng từ 01/07/2026 đối với …; từ 01/10/2026 đối với …") and to its
  amendment record (application_dates); the earliest one counts as that amendment's date.
- effective_from: the latest amendment date in the chunk; an amended chunk without dates uses
  the document's effective_date; an unamended chunk of a consolidated text uses
  base_effective_date; otherwise effective_date. Note chunks use their own date. A repeal from
  repealed_parts does not change effective_from: the date the text took effect.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import Counter, defaultdict
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from datetime import date, datetime
from typing import Any

from ingestion.extract import VN_TZ
from ingestion.legal_parser import PARSED_DIR, iter_nodes, parse_application_dates
from ingestion.metadata import ROOT, corpus_holds_text, load_metadata
from ingestion.tables import legend_entries, row_chunk_suffix, section_label, section_name

CHUNKS_PATH = ROOT / "data" / "processed" / "chunks.jsonl"
REPORT_PATH = ROOT / "data" / "processed" / "chunk_report.json"

ARTICLE_MAX = 1800  # an article longer than this is split by khoản
CLAUSE_MAX = 2500  # a khoản (or an article without khoản) longer than this is split into parts
PART_TARGET = 1500  # parts are packed up to about this many characters
LEAD_IN_MAX = 400  # a lead-in this short is repeated in every chunk or part of its unit
CHUNK_MAX = 3000  # check: no chunk should be longer
LEFTOVERS = ("[^", "CÔNG BÁO/Số", "<<<PAGE", "<<<FOOTNOTES")
REPEALED_TEXT = "(được bãi bỏ)"

STATUS_VI = {
    "in_force": "còn hiệu lực",
    "amended": "còn hiệu lực, đã được sửa đổi, bổ sung",
    "partially_repealed": "hết hiệu lực một phần",
    "repealed": "hết hiệu lực",
    "not_yet_effective": "chưa có hiệu lực",
}
DOC_TYPE_VI = {"luat": "Luật", "nghi_dinh": "Nghị định", "thong_tu": "Thông tư"}


def vn_date(value: Any) -> str:
    """ISO date (str or date) -> dd/mm/yyyy."""
    day = value if isinstance(value, date) else date.fromisoformat(str(value))
    return day.strftime("%d/%m/%Y")


def iso(value: Any) -> str | None:
    if value in (None, ""):
        return None
    return value.isoformat() if isinstance(value, date) else str(value)


def page_pair(value: Any) -> list[int | None]:
    """A line's pages: a [first, last] pair, or a single page number (older parsed files)."""
    if isinstance(value, (list, tuple)):
        return [value[0], value[-1]]
    return [value, value]


def doc_ref(fn: dict[str, Any]) -> str:
    """'Thông tư 41/2025/TT-NHNN' from a parsed footnote."""
    return " ".join(x for x in (fn.get("source_doc_type"), fn.get("source_doc")) if x)


def unit_label(fn: dict[str, Any]) -> str:
    """How a note names the unit a footnote sits on: Điều 26, Khoản 1, Điểm a khoản 2 …"""
    if fn.get("point"):
        return f"Điểm {fn['point']}" + (f" khoản {fn['clause']}" if fn.get("clause") else "")
    if fn.get("clause"):
        return f"Khoản {fn['clause']}"
    if fn.get("article"):
        return f"Điều {fn['article']}"
    unit = fn.get("unit") or ""
    if unit.startswith("pl"):
        return f"Phụ lục {unit[2:]}"
    if fn.get("section"):
        return f"Mục {fn['section']}"
    if fn.get("chapter"):
        return f"Chương {fn['chapter']}"
    return fn.get("scope") or "Nội dung"


def provisions_label(provisions: list[str]) -> str:
    """["khoản 2 Điều 12", "khoản 3 Điều 12"] -> "khoản 2, khoản 3 Điều 12"."""
    parts = [p.rsplit(" Điều ", 1) for p in provisions]
    if len(parts) > 1 and all(len(x) == 2 for x in parts) and len({x[1] for x in parts}) == 1:
        return ", ".join(x[0] for x in parts) + f" Điều {parts[0][1]}"
    return ", ".join(provisions)


def note_line(fn: dict[str, Any]) -> str:
    """'Ghi chú: Khoản 1 được sửa đổi theo khoản 1 Điều 10 Thông tư …, hiệu lực từ 05/11/2025.'
    Application dates the footnote quotes follow: ', áp dụng từ 01/07/2026 đối với …; từ
    01/10/2026 đối với … (khoản 2, khoản 3 Điều 12 Thông tư …)'."""
    line = f"Ghi chú: {unit_label(fn)} được {fn['action']}"
    source = " ".join(x for x in (fn.get("source_provision"), doc_ref(fn)) if x)
    if source:
        line += f" theo {source}"
    if fn.get("effective_date"):
        line += f", hiệu lực từ {vn_date(fn['effective_date'])}"
    applies = fn.get("application_dates") or []
    if applies:
        parts = "; ".join(f"từ {vn_date(a['date'])} đối với {a['applies_to']}" for a in applies)
        where = " ".join(
            x for x in (provisions_label([a["provision"] for a in applies]), doc_ref(fn)) if x
        )
        line += f", áp dụng {parts} ({where})"
    return line + "."


def first_application(fn: dict[str, Any]) -> str | None:
    """The earliest application date a footnote quotes, if any."""
    dates = [a["date"] for a in fn.get("application_dates") or []]
    return min(dates) if dates else None


def amendment_record(fn: dict[str, Any]) -> dict[str, Any]:
    record = {
        "footnote": fn["number"],
        "action": fn["action"],
        "scope": fn["scope"],
        "source_doc": fn["source_doc"],
        "source_provision": fn["source_provision"],
        "effective_date": fn["effective_date"],
        "raw": fn["text"],
    }
    if fn.get("application_dates"):
        record["application_dates"] = fn["application_dates"]
    return record


class DocContext:
    """One document's metadata, footnotes and labels. `metadata` (all entries) gives the type of
    the document that repealed an article listed in repealed_parts."""

    def __init__(
        self,
        doc: dict[str, Any],
        parsed: dict[str, Any],
        metadata: list[dict[str, Any]] | None = None,
    ) -> None:
        self.doc = doc
        self.slug = doc["slug"]
        self.label = f"{doc['doc_id']} – {doc['title']}"
        self.footnotes = {
            fn["number"]: {
                **fn,
                "application_dates": parse_application_dates(
                    fn.get("text") or "", fn.get("source_provision")
                ),
            }
            for fn in parsed["footnotes"]
        }
        nodes = list(iter_nodes(parsed["tree"]))
        self.chapters = {n["number"]: n for n in nodes if n["type"] == "chapter"}
        self.articles = {n["number"]: n for n in nodes if n["type"] == "article"}
        self.doc_types = {d["doc_id"]: d["doc_type"] for d in metadata or []}
        self.repealed_articles = {
            str(article): part
            for part in doc.get("repealed_parts") or []
            for article in part["articles"]
        }

    def repeal(self, article: str) -> dict[str, Any] | None:
        """The repeal of an article recorded in repealed_parts, shaped like a parsed footnote (no
        number, no text) so note_line() and amendment_record() can use it; None when the
        article was not repealed."""
        part = self.repealed_articles.get(str(article))
        if part is None:
            return None
        source = part["repealed_by"]
        return {
            "number": None,
            "article": str(article),
            "clause": None,
            "point": None,
            "action": "bãi bỏ",
            "scope": "Điều",
            "source_doc": source,
            "source_doc_type": DOC_TYPE_VI.get(self.doc_types.get(source, "")),
            "source_provision": part["provision"],
            "effective_date": iso(part["effective_date"]),
            "text": None,
        }

    def amendments(self, numbers: list[int]) -> list[dict[str, Any]]:
        found = (self.footnotes.get(n) for n in sorted(set(numbers)))
        return [fn for fn in found if fn is not None and fn["action"] is not None]

    def repeal_text(self, text: str, numbers: list[int]) -> str:
        """'(được bãi bỏ)' -> '(được bãi bỏ theo <document>, từ <date>)' when a footnote says so."""
        if REPEALED_TEXT not in text:
            return text
        for fn in self.amendments(numbers):
            if fn["action"] == "bãi bỏ" and fn["source_doc"]:
                detail = f"theo {doc_ref(fn)}"
                if fn["effective_date"]:
                    detail += f", từ {vn_date(fn['effective_date'])}"
                return text.replace(REPEALED_TEXT, f"(được bãi bỏ {detail})")
        return text

    def effective_from(self, amendments: list[dict[str, Any]]) -> str | None:
        """The latest amendment date; an amendment that quotes application dates counts from
        the earliest of them."""
        dated = (first_application(a) or a["effective_date"] for a in amendments)
        dates = [d for d in dated if d]
        if dates:
            return max(dates)
        if amendments:
            return iso(self.doc["effective_date"])
        if self.doc.get("consolidated") and self.doc.get("base_effective_date"):
            return iso(self.doc["base_effective_date"])
        return iso(self.doc["effective_date"])

    def chunk(
        self,
        chunk_id: str,
        kind: str,
        breadcrumb: str,
        content: list[str],
        footnotes: list[int],
        pages: list[int | None],
        after_notes: list[str] | None = None,
        **fields: Any,
    ) -> dict[str, Any]:
        """`after_notes`: lines placed after the note lines (an appendix row's legend)."""
        amendments = self.amendments(footnotes)
        lines = [breadcrumb, *content, *(note_line(fn) for fn in amendments)]
        legend_line = len(lines) if after_notes else None
        text = "\n".join([*lines, *(after_notes or [])])
        pages = [p for p in pages if p]
        record = {
            "chunk_id": f"{self.slug}#{chunk_id}",
            "slug": self.slug,
            "doc_id": self.doc["doc_id"],
            "doc_title": self.doc["title"],
            "doc_type": self.doc["doc_type"],
            "doc_status": self.doc["status"],
            "consolidated": bool(self.doc["consolidated"]),
            "chapter": None,
            "section": None,
            "article": None,
            "article_title": None,
            "clause": None,
            "part": None,
            "appendix": None,
            "appendix_row": None,
            "appendix_row_name": None,
            "appendix_section": None,
            "kind": kind,
            "text": text,
            "char_count": len(text),
            "repealed": False,
            "amendments": [amendment_record(fn) for fn in amendments],
            "effective_from": self.effective_from(amendments),
            "page_start": min(pages) if pages else None,
            "page_end": max(pages) if pages else None,
            "legend_line": legend_line,
        }
        record.update(fields)
        return record


# --- units -> lines ---------------------------------------------------------------------------


@dataclass
class Piece:
    """Lines of text from one unit, with their footnotes and a [start, end] page pair per line."""

    lines: list[str]
    footnotes: list[int]
    pages: list[list[int | None]]

    @property
    def size(self) -> int:
        return len("\n".join(self.lines))

    def page_numbers(self) -> list[int]:
        return [n for pair in self.pages for n in pair if n]

    def repeated(self) -> Piece:
        """The same text and footnotes as context in a later chunk: its pages do not count."""
        return Piece(self.lines, self.footnotes, [])


def own_piece(ctx: DocContext, node: dict[str, Any]) -> Piece:
    """The unit's own paragraphs (no children)."""
    lines = [ctx.repeal_text(line, node["footnotes"]) for line in node["text"].split("\n") if line]
    pages = node.get("paragraph_pages") or [[node["page_start"], node["page_end"]]] * len(lines)
    return Piece(lines, list(node["footnotes"]), [list(pair) for pair in pages])


def whole_piece(ctx: DocContext, node: dict[str, Any]) -> Piece:
    """The unit with all its children."""
    return merge([own_piece(ctx, n) for n in iter_nodes([node])])


def merge(pieces: list[Piece]) -> Piece:
    return Piece(
        [line for p in pieces for line in p.lines],
        [n for p in pieces for n in p.footnotes],
        [pair for p in pieces for pair in p.pages],
    )


def pack(pieces: list[Piece], target: int) -> list[list[Piece]]:
    """Greedy packing: start a new part when the next piece would pass `target` characters."""
    parts: list[list[Piece]] = []
    current: list[Piece] = []
    size = 0
    for piece in pieces:
        if current and size + 1 + piece.size > target:
            parts.append(current)
            current, size = [], 0
        size += piece.size + (1 if current else 0)
        current.append(piece)
    if current:
        parts.append(current)
    return parts


def split_lead(piece: Piece) -> tuple[Piece | None, list[Piece]]:
    """Paragraphs of a unit without sub-units; the first is a lead-in when it ends with ':'.
    The unit's footnotes stay with the lead-in, or with a text-less piece when there is none."""
    pairs = zip(piece.lines, piece.pages, strict=True)
    paragraphs = [Piece([line], [], [pair]) for line, pair in pairs]
    if len(paragraphs) > 1 and piece.lines[0].rstrip().endswith(":"):
        lead = paragraphs[0]
        lead.footnotes = piece.footnotes
        return lead, paragraphs[1:]
    return Piece([], piece.footnotes, []), paragraphs


# --- chunks -----------------------------------------------------------------------------------


def breadcrumb(
    ctx: DocContext,
    chapter: dict[str, Any] | None,
    section: dict[str, Any] | None,
    last: str,
) -> str:
    parts = [ctx.label]
    for prefix, node in (("Chương", chapter), ("Mục", section)):
        if node is not None:
            label = f"{prefix} {node['number']}"
            parts.append(f"{label}. {node['title']}" if node["title"] else label)
    parts.append(last)
    return " > ".join(parts)


def article_label(ctx: DocContext, article: dict[str, Any]) -> str:
    title = ctx.repeal_text(article["title"], article["footnotes"])
    return f"Điều {article['number']}. {title}" if title else f"Điều {article['number']}"


def in_parts(
    base_id: str,
    lead: Piece | None,
    items: list[Piece],
    outer: list[Piece],
    make: Callable[[str, int, list[Piece]], dict[str, Any]],
) -> list[dict[str, Any]]:
    """Pack `items` into parts of about PART_TARGET characters. `outer` (lead-ins and footnotes
    of the enclosing units) goes into every part; `lead` too when it is short, else only into
    the first part."""
    lead = lead if lead is not None and lead.lines else None
    repeat = lead is not None and lead.size <= LEAD_IN_MAX
    budget = PART_TARGET - (lead.size + 1 if repeat else 0)
    chunks = []
    for k, part in enumerate(pack(items, budget), start=1):
        context = outer if k == 1 else [p.repeated() for p in outer]
        if lead is not None and k == 1:
            context = [*context, lead]
        elif lead is not None and repeat:
            context = [*context, lead.repeated()]
        chunks.append(make(f"{base_id}-p{k}", k, [*context, *part]))
    return chunks


def article_chunks(
    ctx: DocContext,
    article: dict[str, Any],
    chapter: dict[str, Any] | None,
    section: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    crumb = breadcrumb(ctx, chapter, section, article_label(ctx, article))
    fields = {
        "chapter": chapter["number"] if chapter else None,
        "section": section["number"] if section else None,
        "article": article["number"],
        "article_title": article["title"],
    }
    n = article["number"]
    # The article's own footnotes (heading and intro) apply to every chunk of the article.
    heading = Piece([], list(article["footnotes"]), [[article["page_start"]] * 2])
    intro = own_piece(ctx, article)
    clauses = [c for c in article["children"] if c["type"] == "clause"]
    loose = [whole_piece(ctx, c) for c in article["children"] if c["type"] == "point"]
    whole = merge([heading, intro, *(whole_piece(ctx, c) for c in article["children"])])
    repeal = ctx.repeal(n)

    def make(chunk_id: str, kind: str, pieces: list[Piece], **more: Any) -> dict[str, Any]:
        content = merge(pieces)
        record = ctx.chunk(
            chunk_id,
            kind,
            crumb,
            content.lines,
            content.footnotes,
            content.page_numbers(),
            **{**fields, **more},
        )
        if repeal is not None:  # repealed by a later document (metadata: repealed_parts)
            record["text"] += "\n" + note_line(repeal)
            record["char_count"] = len(record["text"])
            record["repealed"] = True
            record["amendments"].append(amendment_record(repeal))
        return record

    if whole.size <= ARTICLE_MAX or (not clauses and whole.size <= CLAUSE_MAX):
        return [make(f"d{n}", "article", [whole], repealed=article["repealed"])]

    if not clauses:  # split between the điểm directly under the article, or between paragraphs
        lead, items = (intro, loose) if loose else split_lead(intro)
        return in_parts(
            f"d{n}",
            lead,
            items,
            [heading],
            lambda cid, k, pieces: make(cid, "article", pieces, part=k),
        )

    lead = merge([intro, *loose]) if intro.lines or loose else None
    repeat_intro = lead is not None and lead.size <= LEAD_IN_MAX
    chunks: list[dict[str, Any]] = []
    for i, clause in enumerate(clauses):
        outer = [heading if i == 0 else heading.repeated()]
        if lead is not None and i == 0:
            outer.append(lead)
        elif lead is not None and repeat_intro:
            outer.append(lead.repeated())
        clause_whole = whole_piece(ctx, clause)
        more = {"clause": clause["number"], "repealed": clause["repealed"]}
        base_id = f"d{n}-k{clause['number']}"
        if clause_whole.size <= CLAUSE_MAX:
            chunks.append(make(base_id, "clause", [*outer, clause_whole], **more))
            continue
        points = [whole_piece(ctx, p) for p in clause["children"]]
        own = own_piece(ctx, clause)
        part_lead, items = (own, points) if points else split_lead(own)
        chunks += in_parts(
            base_id,
            part_lead,
            items,
            outer,
            lambda cid, k, pieces, more=more: make(cid, "clause", pieces, part=k, **more),
        )
    return chunks


def table_row_chunks(ctx: DocContext, appendix: dict[str, Any]) -> list[dict[str, Any]]:
    """One chunk per table row (see the module docstring)."""
    number = appendix["number"]
    label = f"Phụ lục {number}" + (f". {appendix['title']}" if appendix["title"] else "")
    table = appendix["table"]
    intro = [entry["text"] for entry in table["intro"]]
    chunks = []
    for row in table["rows"]:
        if row["kind"] == "section":
            continue
        parts = [label, section_label(row["section"]), row["name"]]
        crumb = breadcrumb(ctx, None, None, " > ".join(p for p in parts if p))
        legend = [entry["text"] for entry in legend_entries(table, row)]
        chunks.append(
            ctx.chunk(
                f"pl{number}-{row_chunk_suffix(row)}",
                "appendix",
                crumb,
                [*row["lines"], *intro],
                appendix["footnotes"],
                row["pages"],
                after_notes=legend,
                appendix=number,
                appendix_row=row["key"],
                appendix_row_name=row["name"],
                appendix_section=section_name(row["section"]),
            )
        )
    return chunks


def appendix_chunks(ctx: DocContext, appendix: dict[str, Any]) -> list[dict[str, Any]]:
    if appendix.get("table"):
        return table_row_chunks(ctx, appendix)
    number = appendix["number"]
    label = f"Phụ lục {number}" + (f". {appendix['title']}" if appendix["title"] else "")
    lines = [line for line in appendix["text"].split("\n") if line]
    pages = appendix.get("line_pages") or [appendix["page_start"]] * len(lines)
    pieces = [Piece([line], [], [page_pair(p)]) for line, p in zip(lines, pages, strict=True)]
    chunks = []
    for k, part in enumerate(pack(pieces, PART_TARGET), start=1):
        content = merge(part)
        chunks.append(
            ctx.chunk(
                f"pl{number}-p{k}",
                "appendix",
                breadcrumb(ctx, None, None, label),
                content.lines,
                appendix["footnotes"],
                content.page_numbers(),
                appendix=number,
                part=k,
            )
        )
    return chunks


def footnote_note_chunk(ctx: DocContext, fn: dict[str, Any]) -> dict[str, Any]:
    chapter = ctx.chapters.get(fn["chapter"]) if fn["chapter"] else None
    crumb = breadcrumb(ctx, chapter, None, f"Ghi chú [{fn['number']}]")
    article = ctx.articles.get(fn["article"]) if fn["article"] else None
    unit = fn["unit"] or ""
    record = ctx.chunk(
        f"fn{fn['number']}",
        "note",
        crumb,
        [line for line in fn["text"].split("\n") if line],
        [],
        fn["pages"],
        chapter=fn["chapter"],
        section=fn["section"],
        article=fn["article"],
        article_title=article["title"] if article else None,
        appendix=unit[2:] if unit.startswith("pl") else None,
    )
    record["effective_from"] = fn["effective_date"]
    return record


def pending_amendment_chunks(
    ctx: DocContext, metadata: list[dict[str, Any]], parsed_docs: dict[str, Any]
) -> list[dict[str, Any]]:
    """A note for each amending document that is in the metadata but not in the corpus. The
    check is on the amending document: none when the corpus already holds its text through a
    consolidated text."""
    by_doc_id: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for entry in metadata:
        by_doc_id[entry["doc_id"]].append(entry)
    chunks = []
    for amending_id in ctx.doc.get("amended_by") or []:
        entries = by_doc_id.get(amending_id, [])
        if not entries or any(e["slug"] in parsed_docs for e in entries):
            continue
        if any(corpus_holds_text(e, metadata, parsed_docs) for e in entries):
            continue
        other = entries[0]
        status = STATUS_VI.get(other["status"], other["status"])
        content = [
            f"Văn bản sửa đổi, bổ sung: {other['doc_id']} – {other['title']}.",
            f"Ngày ban hành: {vn_date(other['issued_date'])}. Ngày có hiệu lực:"
            f" {vn_date(other['effective_date'])}. Tình trạng: {status}.",
            "Toàn văn chưa có trong kho dữ liệu.",
        ]
        crumb = breadcrumb(ctx, None, None, f"Được sửa đổi, bổ sung bởi {other['doc_id']}")
        record = ctx.chunk(f"amended-by-{other['slug']}", "note", crumb, content, [], [])
        record["effective_from"] = iso(other["effective_date"])
        chunks.append(record)
    return chunks


def note_chunks(
    ctx: DocContext,
    parsed: dict[str, Any],
    metadata: list[dict[str, Any]],
    parsed_docs: dict[str, Any],
) -> list[dict[str, Any]]:
    """Footnotes with no action outside the preamble, then the pending-amendment notes."""
    chunks = [
        footnote_note_chunk(ctx, fn)
        for fn in parsed["footnotes"]
        if fn["action"] is None and fn["unit"] not in (None, "preamble")
    ]
    return chunks + pending_amendment_chunks(ctx, metadata, parsed_docs)


def walk_articles(
    nodes: list[dict[str, Any]],
    chapter: dict[str, Any] | None = None,
    section: dict[str, Any] | None = None,
) -> Iterator[tuple[dict[str, Any], dict[str, Any] | None, dict[str, Any] | None]]:
    for node in nodes:
        if node["type"] == "chapter":
            yield from walk_articles(node["children"], node, None)
        elif node["type"] == "section":
            yield from walk_articles(node["children"], chapter, node)
        elif node["type"] == "article":
            yield node, chapter, section


def document_chunks(
    doc: dict[str, Any],
    parsed: dict[str, Any],
    metadata: list[dict[str, Any]],
    parsed_docs: dict[str, Any],
) -> list[dict[str, Any]]:
    ctx = DocContext(doc, parsed, metadata)
    chunks: list[dict[str, Any]] = []
    for article, chapter, section in walk_articles(parsed["tree"]):
        chunks += article_chunks(ctx, article, chapter, section)
    for appendix in parsed["appendices"]:
        chunks += appendix_chunks(ctx, appendix)
    chunks += note_chunks(ctx, parsed, metadata, parsed_docs)
    return chunks


def build_chunks(
    parsed_docs: dict[str, dict[str, Any]], metadata: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """All chunks, document by document in metadata order."""
    chunks: list[dict[str, Any]] = []
    for doc in metadata:
        parsed = parsed_docs.get(doc["slug"])
        if parsed is not None:
            chunks += document_chunks(doc, parsed, metadata, parsed_docs)
    return chunks


# --- checks, report, CLI ----------------------------------------------------------------------


def check_chunks(chunks: list[dict[str, Any]], max_chars: int = CHUNK_MAX) -> dict[str, Any]:
    ids = Counter(c["chunk_id"] for c in chunks)
    checks: dict[str, Any] = {
        "leftovers": [],
        "empty": [],
        "title_only": [],
        "over_max": [],
        "duplicate_ids": sorted(i for i, n in ids.items() if n > 1),
    }
    for c in chunks:
        found = [s for s in LEFTOVERS if s in c["text"]]
        if found:
            checks["leftovers"].append({"chunk_id": c["chunk_id"], "found": found})
        if "\n" not in c["text"].strip():
            if c["kind"] == "article" and c["article_title"]:
                checks["title_only"].append(c["chunk_id"])
            else:
                checks["empty"].append(c["chunk_id"])
        if c["char_count"] > max_chars:
            checks["over_max"].append({"chunk_id": c["chunk_id"], "char_count": c["char_count"]})
    return checks


def document_stats(chunks: list[dict[str, Any]]) -> dict[str, Any]:
    sizes = [c["char_count"] for c in chunks]
    return {
        "chunks": len(chunks),
        "by_kind": dict(Counter(c["kind"] for c in chunks)),
        "min_chars": min(sizes),
        "median_chars": int(statistics.median(sizes)),
        "max_chars": max(sizes),
    }


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    argparse.ArgumentParser(description=__doc__.splitlines()[0]).parse_args(argv)

    metadata = load_metadata()
    parsed_docs = {}
    for doc in metadata:
        path = PARSED_DIR / f"{doc['slug']}.json"
        if path.exists():
            parsed_docs[doc["slug"]] = json.loads(path.read_text(encoding="utf-8"))
    chunks = build_chunks(parsed_docs, metadata)

    CHUNKS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with CHUNKS_PATH.open("w", encoding="utf-8", newline="\n") as fh:
        for chunk in chunks:
            fh.write(json.dumps(chunk, ensure_ascii=False) + "\n")

    rows = []
    for doc in metadata:
        doc_chunks = [c for c in chunks if c["slug"] == doc["slug"]]
        if doc_chunks:
            rows.append({"slug": doc["slug"], **document_stats(doc_chunks)})
        else:
            rows.append({"slug": doc["slug"], "chunks": 0, "status": "no parsed text"})
    checks = check_chunks(chunks)

    print(f"{'slug':<24} | chunks | article clause appendix note | min | median |  max")
    print("-" * 82)
    for r in rows:
        if not r["chunks"]:
            print(f"{r['slug']:<24} | {r['status']}")
            continue
        k = r["by_kind"]
        kinds = " ".join(f"{k.get(x, 0):>{len(x)}}" for x in ("article", "clause", "appendix"))
        print(
            f"{r['slug']:<24} | {r['chunks']:>6} | {kinds} {k.get('note', 0):>4} |"
            f" {r['min_chars']:>3} | {r['median_chars']:>6} | {r['max_chars']:>4}"
        )
    print(f"\n{len(chunks)} chunks in {CHUNKS_PATH.relative_to(ROOT)}")
    print(f"leftover markers or headers: {checks['leftovers'] or 'none'}")
    print(f"empty chunks: {checks['empty'] or 'none'}")
    print(f"title-only article chunks: {checks['title_only'] or 'none'}")
    print(f"duplicate chunk ids: {checks['duplicate_ids'] or 'none'}")
    print(f"chunks over {CHUNK_MAX} characters: {checks['over_max'] or 'none'}")

    payload = {
        "generated_at": datetime.now(VN_TZ).isoformat(timespec="seconds"),
        "settings": {
            "article_max": ARTICLE_MAX,
            "clause_max": CLAUSE_MAX,
            "part_target": PART_TARGET,
            "lead_in_max": LEAD_IN_MAX,
            "chunk_max": CHUNK_MAX,
        },
        "documents": rows,
        "checks": checks,
    }
    with REPORT_PATH.open("w", encoding="utf-8", newline="\n") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)
    failed = checks["leftovers"] or checks["empty"] or checks["duplicate_ids"]
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
