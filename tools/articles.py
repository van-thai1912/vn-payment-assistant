"""get_article: the text, status and dates of an article or clause in the corpus (docs/tools.md).

ArticleStore reads the parsed trees (data/processed/parsed/{slug}.json) and data/metadata.yaml once.
The text and dates come from the chunker's own functions (ingestion.chunking.DocContext,
own_piece / whole_piece), so they equal what the chunks show: NFC, footnote markers removed,
"(được bãi bỏ)" with its source, no breadcrumb, no "Ghi chú" lines (those are `amendments`).
effective_from is the chunker's rule applied to the unit's footnotes (its own, its sub-units' and
the article's heading), the same value its chunks carry.

Documents and versions:
- a corpus slug names one text;
- a doc_id with version "current" (default) names the consolidated text when the corpus has one,
  else the document's own text; "original" names the document's own text (40/2024 →
  40-2024-tt-nhnn-goc). 50/2024 has only its consolidated text: version_not_in_corpus;
- a document in the metadata without text in the corpus (22/2026, 436/2026): text_not_in_corpus,
  with its dates in the message.

Status: repealed (the unit reads "(được bãi bỏ)" or the document's repealed_parts cover its
article), not_yet_effective (effective_from after today), superseded (the corpus holds the
document's text through a consolidated text: current_document names it), else in_force.
"""

from __future__ import annotations

import json
import unicodedata
from datetime import date
from pathlib import Path
from typing import Any

from ingestion.chunking import (
    DocContext,
    iso,
    merge,
    own_piece,
    walk_articles,
    whole_piece,
)
from ingestion.legal_parser import PARSED_DIR
from ingestion.metadata import load_metadata, text_holder
from tools.errors import ToolError, today_vn

VERSIONS = ("current", "original")
DOC_TYPES = {"thong_tu": "Thông tư", "nghi_dinh": "Nghị định", "luat": "Luật"}


def _nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)


def _key(doc_id: str) -> str:
    """A doc_id for matching: NFC, no spaces, upper case ('52/2024/nđ-cp' -> '52/2024/NĐ-CP')."""
    return "".join(_nfc(doc_id).split()).upper()


def _vn(day: Any) -> str:
    return date.fromisoformat(str(day)[:10]).strftime("%d/%m/%Y")


def document_name(doc: dict[str, Any]) -> str:
    """'Thông tư 40/2024/TT-NHNN (văn bản hợp nhất)'; a law by its name (as
    generation.prompts.document_label writes it)."""
    if doc.get("doc_type") == "luat" and doc.get("title"):
        return f"{doc['title']} ({doc['doc_id']})"
    label = f"{DOC_TYPES.get(doc.get('doc_type') or '', 'Văn bản')} {doc['doc_id']}"
    if doc.get("consolidated"):
        label += " (văn bản hợp nhất)"
    elif doc.get("status") == "amended":
        label += " (bản gốc)"
    return label


def _unit_text(argument: Any, name: str) -> str | None:
    if argument is None:
        return None
    if isinstance(argument, bool) or not isinstance(argument, str | int):
        raise ToolError("invalid_input", f'Tham số {name} phải là chuỗi, ví dụ "26".')
    text = _nfc(str(argument)).strip().lower()
    for prefix in ("điều", "khoản"):
        text = text.removeprefix(prefix).strip()
    if not text:
        raise ToolError("invalid_input", f"Tham số {name} không được để trống.")
    return text


class ArticleStore:
    """The parsed corpus, indexed for get_article."""

    def __init__(self, metadata: list[dict[str, Any]], parsed: dict[str, dict[str, Any]]) -> None:
        self.metadata = list(metadata)
        self.parsed = dict(parsed)
        self.docs = {d["slug"]: d for d in self.metadata}
        self.contexts = {
            slug: DocContext(self.docs[slug], tree, self.metadata)
            for slug, tree in self.parsed.items()
            if slug in self.docs
        }
        self.articles: dict[str, dict[str, tuple[dict, dict | None, dict | None]]] = {}
        for slug, tree in self.parsed.items():
            found = {}
            for article, chapter, section in walk_articles(tree["tree"]):
                found[str(article["number"]).lower()] = (article, chapter, section)
            self.articles[slug] = found

    @classmethod
    def load(
        cls, parsed_dir: Path = PARSED_DIR, metadata: list[dict[str, Any]] | None = None
    ) -> ArticleStore:
        metadata = metadata if metadata is not None else load_metadata()
        parsed = {}
        for doc in metadata:
            path = Path(parsed_dir) / f"{doc['slug']}.json"
            if path.exists():
                parsed[doc["slug"]] = json.loads(path.read_text(encoding="utf-8"))
        return cls(metadata, parsed)

    # --- documents ----------------------------------------------------------------------------

    def resolve(self, document: Any, version: Any = "current") -> tuple[dict[str, Any], str]:
        """The metadata entry of the text to read, and the version it stands for."""
        if not isinstance(document, str) or not document.strip():
            raise ToolError("invalid_input", "Tham số document phải là số hiệu hoặc mã văn bản.")
        if version is None:
            version = "current"
        if version not in VERSIONS:
            raise ToolError("invalid_input", "Tham số version phải là current hoặc original.")
        slug = _nfc(document).strip().lower()
        if slug in self.contexts:
            doc = self.docs[slug]
            return doc, "current" if doc.get("consolidated") else "original"
        entries = [d for d in self.metadata if _key(d["doc_id"]) == _key(document)]
        if not entries:
            raise ToolError(
                "unknown_document", f"Không có văn bản {document.strip()} trong kho dữ liệu."
            )
        held = [d for d in entries if d["slug"] in self.contexts]
        if not held:
            doc = entries[0]
            message = (
                f"Toàn văn {document_name(doc)} chưa có trong kho dữ liệu (ban hành ngày"
                f" {_vn(doc['issued_date'])}, có hiệu lực từ {_vn(doc['effective_date'])})."
            )
            amends = [d for d in self.metadata if doc["doc_id"] in (d.get("amended_by") or [])]
            if amends:
                names = ", ".join(document_name(d) for d in amends)
                message = message[:-1] + f"; văn bản này sửa đổi, bổ sung {names}."
            raise ToolError("text_not_in_corpus", message)
        consolidated = [d for d in held if d.get("consolidated")]
        own = [d for d in held if not d.get("consolidated")]
        if version == "current":
            return (consolidated or own)[0], "current"
        if own:
            return own[0], "original"
        raise ToolError(
            "version_not_in_corpus",
            f"Kho dữ liệu chỉ có văn bản hợp nhất của {held[0]['doc_id']}, không có bản gốc.",
        )

    # --- units --------------------------------------------------------------------------------

    def _status(
        self, doc: dict[str, Any], repealed: bool, effective_from: str | None, today: date
    ) -> tuple[str, str | None]:
        if repealed:
            return "repealed", None
        if effective_from and date.fromisoformat(effective_from[:10]) > today:
            return "not_yet_effective", None
        holder = text_holder(doc, self.metadata, self.contexts)
        if holder is not None:
            return "superseded", holder
        return "in_force", None

    def _application_dates(
        self, doc: dict[str, Any], amendments: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        """The dates the unit's amendments quote, else the document's application_dates whose
        amending provisions (by article) amended the unit."""
        found = [dict(a) for fn in amendments for a in fn.get("application_dates") or []]
        if found:
            return list({json.dumps(a, sort_keys=True): a for a in found}.values())
        out = []
        for entry in doc.get("application_dates") or []:
            for fn in amendments:
                provision = fn.get("source_provision") or ""
                article = provision.rsplit("Điều", 1)[-1].strip() if "Điều" in provision else ""
                listed = [p.strip() for p in str(entry.get("provisions") or "").split(",")]
                if fn.get("source_doc") == entry.get("amended_by") and f"Điều {article}" in listed:
                    out.append(
                        {
                            "date": iso(entry.get("date")),
                            "applies_to": entry.get("applies_to"),
                            "provision": entry.get("provisions"),
                        }
                    )
                    break
        return out

    def get_article(
        self,
        document: Any,
        article: Any,
        clause: Any = None,
        version: Any = "current",
        today: date | None = None,
    ) -> dict[str, Any]:
        """docs/tools.md, get_article. Raises ToolError."""
        doc, read_as = self.resolve(document, version)
        number = _unit_text(article, "article")
        if number is None:
            raise ToolError("invalid_input", "Thiếu tham số article.")
        clause_number = _unit_text(clause, "clause")
        ctx = self.contexts[doc["slug"]]
        found = self.articles[doc["slug"]].get(number)
        if found is None:
            raise ToolError("article_not_found", f"{document_name(doc)} không có Điều {number}.")
        node, _chapter, _section = found
        today = today or today_vn()
        clauses = [c for c in node["children"] if c["type"] == "clause"]
        heading = list(node["footnotes"])
        repeal = ctx.repeal(node["number"])

        def unit_facts(unit: dict[str, Any]) -> tuple[list[dict[str, Any]], str | None, bool]:
            piece = whole_piece(ctx, unit)
            amendments = ctx.amendments(heading + piece.footnotes)
            repealed = bool(unit.get("repealed")) or repeal is not None
            return amendments, ctx.effective_from(amendments), repealed

        if clause_number is None:
            piece = merge(
                [own_piece(ctx, node), *(whole_piece(ctx, child) for child in node["children"])]
            )
            amendments = ctx.amendments(heading + piece.footnotes)
            effective_from = ctx.effective_from(amendments)
            repealed = bool(node.get("repealed")) or repeal is not None
            parts = []
            for child in clauses:
                _, child_from, child_repealed = unit_facts(child)
                child_status, _ = self._status(doc, child_repealed, child_from, today)
                parts.append(
                    {
                        "clause": child["number"],
                        "effective_from": child_from,
                        "status": child_status,
                    }
                )
        else:
            unit = next((c for c in clauses if str(c["number"]).lower() == clause_number), None)
            if unit is None:
                raise ToolError(
                    "clause_not_found",
                    f"Điều {node['number']} {document_name(doc)} không có khoản {clause_number}.",
                )
            piece = whole_piece(ctx, unit)
            amendments, effective_from, repealed = unit_facts(unit)
            parts = None
        status, current = self._status(doc, repealed, effective_from, today)
        records = [
            {
                "action": fn["action"],
                "source_doc": fn["source_doc"],
                "source_provision": fn["source_provision"],
                "effective_date": iso(fn["effective_date"]),
            }
            for fn in amendments
        ]
        if repeal is not None:
            records.append(
                {
                    "action": repeal["action"],
                    "source_doc": repeal["source_doc"],
                    "source_provision": repeal["source_provision"],
                    "effective_date": repeal["effective_date"],
                }
            )
        unit_label = f"Điều {node['number']}"
        if clause_number is not None:
            unit_label = f"khoản {unit['number']} {unit_label}"
        document_info = {
            "doc_id": doc["doc_id"],
            "slug": doc["slug"],
            "title": doc["title"],
            "version": read_as,
            "status": doc["status"],
            "effective_date": iso(doc["effective_date"]),
        }
        if doc.get("consolidated"):
            document_info["base_effective_date"] = iso(doc.get("base_effective_date"))
        result: dict[str, Any] = {
            "document": document_info,
            "article": str(node["number"]),
            "article_title": node["title"],
            "clause": str(unit["number"]) if clause_number is not None else None,
            "text": _nfc("\n".join(piece.lines)),
            "status": status,
            "effective_from": effective_from,
            "amendments": records,
            "application_dates": self._application_dates(doc, amendments),
            "citation": f"{unit_label} {document_name(doc)}",
        }
        if current is not None:
            result["current_document"] = current
        if parts is not None:
            result["parts"] = parts
        return result


_DEFAULT: ArticleStore | None = None


def default_store() -> ArticleStore:
    """The store over data/processed/parsed, loaded on first use."""
    global _DEFAULT
    if _DEFAULT is None:
        _DEFAULT = ArticleStore.load()
    return _DEFAULT


def get_article(
    document: Any,
    article: Any,
    clause: Any = None,
    version: Any = "current",
    *,
    store: ArticleStore | None = None,
    today: date | None = None,
) -> dict[str, Any]:
    return (store or default_store()).get_article(document, article, clause, version, today)
