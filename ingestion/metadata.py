"""Load, save and validate data/metadata.yaml, the register of source legal documents."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable
from datetime import date, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import yaml

ROOT = Path(__file__).resolve().parents[1]
METADATA_PATH = ROOT / "data" / "metadata.yaml"

REQUIRED_FIELDS = (
    "doc_id",
    "slug",
    "title",
    "doc_type",
    "issuer",
    "issued_date",
    "effective_date",
    "status",
    "consolidated",
    "consolidates",
    "amended_by",
    "source_url",
    "local_path",
    "sha256",
    "retrieved_at",
    "notes",
)
# Optional fields:
# - base_effective_date: the effective date of the base text. Required when consolidated is true,
#   because effective_date of a consolidated text (VBHN) is the date of the latest amendment it
#   includes.
# - repealed_parts: articles of this document that a later document repealed, as a list of
#   {articles: ["16", ...], repealed_by: <doc_id in amended_by>, provision: "khoản 2 Điều 6",
#   effective_date: YYYY-MM-DD}. The chunker marks those articles as repealed.
# - application_dates: provisions of an amending document (one of consolidates or
#   amended_by) that apply later than the document takes effect, as a list of
#   {amended_by: <doc_id>, provisions: "Điều 3, Điều 10", date: YYYY-MM-DD,
#   applies_to: "<who>"}. The demo's welcome message lists them.
REPEALED_PART_FIELDS = ("articles", "repealed_by", "provision", "effective_date")
APPLICATION_DATE_FIELDS = ("amended_by", "provisions", "date", "applies_to")
NON_EMPTY_FIELDS = (
    "doc_id",
    "slug",
    "title",
    "doc_type",
    "issuer",
    "issued_date",
    "effective_date",
    "status",
    "local_path",
)
DOC_TYPES = frozenset({"luat", "nghi_dinh", "thong_tu"})
STATUSES = frozenset({"in_force", "amended", "partially_repealed", "repealed", "not_yet_effective"})
# Official sources only (see CLAUDE.md, "Data rules"). Subdomains are allowed too.
ALLOWED_DOMAINS = frozenset(
    {
        "vbpl.vn",
        "vbpl.moj.gov.vn",
        "datafiles.chinhphu.vn",
        "congbao.chinhphu.vn",
        "congbaocdn.chinhphu.vn",
        "sbv.gov.vn",
    }
)
RAW_EXTENSIONS = frozenset({"pdf", "docx", "doc"})

SLUG_RE = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def slugify_doc_id(doc_id: str) -> str:
    """Turn a document number into a slug: "52/2024/NĐ-CP" -> "52-2024-nd-cp"."""
    text = unicodedata.normalize("NFC", doc_id).lower().replace("đ", "d")
    text = "".join(ch for ch in unicodedata.normalize("NFD", text) if not unicodedata.combining(ch))
    return re.sub(r"[^a-z0-9]+", "-", text).strip("-")


def is_allowed_url(url: str) -> bool:
    """True if the URL is http(s) and its host is one of ALLOWED_DOMAINS (or a subdomain)."""
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    if parsed.scheme not in ("http", "https") or not host:
        return False
    return any(host == domain or host.endswith("." + domain) for domain in ALLOWED_DOMAINS)


def load_metadata(path: Path = METADATA_PATH) -> list[dict[str, Any]]:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("documents"), list):
        raise ValueError(f"{path}: expected a mapping with a 'documents' list")
    return data["documents"]


def save_metadata(docs: list[dict[str, Any]], path: Path = METADATA_PATH) -> None:
    text = yaml.safe_dump(
        {"documents": docs},
        allow_unicode=True,
        sort_keys=False,
        default_flow_style=False,
        width=4096,
    )
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)


def _is_iso_date(value: Any) -> bool:
    if isinstance(value, date) and not isinstance(value, datetime):
        return True
    if not isinstance(value, str) or not ISO_DATE_RE.match(value):
        return False
    try:
        date.fromisoformat(value)
    except ValueError:
        return False
    return True


def _is_iso_datetime_with_tz(value: Any) -> bool:
    if isinstance(value, datetime):
        return value.tzinfo is not None
    if not isinstance(value, str):
        return False
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        return False
    return parsed.tzinfo is not None


def _is_str_list(value: Any) -> bool:
    return isinstance(value, list) and all(isinstance(item, str) and item for item in value)


def _repealed_parts_errors(doc: dict[str, Any], label: str) -> list[str]:
    parts = doc.get("repealed_parts")
    if parts in (None, []):
        return []
    if not isinstance(parts, list):
        return [f"{label}: repealed_parts must be a list"]
    errors = []
    for i, part in enumerate(parts, start=1):
        where = f"{label}: repealed_parts[{i}]"
        if not isinstance(part, dict):
            errors.append(f"{where} is not a mapping")
            continue
        unknown = sorted(set(part) - set(REPEALED_PART_FIELDS))
        if unknown:
            errors.append(f"{where}: unknown field(s) {unknown}")
        if not (_is_str_list(part.get("articles")) and part["articles"]):
            errors.append(f"{where}: 'articles' must be a non-empty list of article numbers")
        if part.get("repealed_by") not in (doc.get("amended_by") or []):
            errors.append(f"{where}: 'repealed_by' must be one of amended_by")
        provision = part.get("provision")
        if not (isinstance(provision, str) and provision.strip()):
            errors.append(f"{where}: 'provision' must not be empty")
        if not _is_iso_date(part.get("effective_date")):
            errors.append(f"{where}: 'effective_date' must be an ISO date (YYYY-MM-DD)")
    if doc.get("status") not in ("partially_repealed", "repealed"):
        errors.append(
            f"{label}: a document with repealed_parts must be partially_repealed or repealed"
        )
    return errors


def _application_dates_errors(doc: dict[str, Any], label: str) -> list[str]:
    items = doc.get("application_dates")
    if items in (None, []):
        return []
    if not isinstance(items, list):
        return [f"{label}: application_dates must be a list"]
    amending = set(doc.get("consolidates") or []) | set(doc.get("amended_by") or [])
    amending.discard(doc.get("doc_id"))
    errors = []
    for i, item in enumerate(items, start=1):
        where = f"{label}: application_dates[{i}]"
        if not isinstance(item, dict):
            errors.append(f"{where} is not a mapping")
            continue
        unknown = sorted(set(item) - set(APPLICATION_DATE_FIELDS))
        if unknown:
            errors.append(f"{where}: unknown field(s) {unknown}")
        if item.get("amended_by") not in amending:
            errors.append(f"{where}: 'amended_by' must be one of consolidates or amended_by")
        for field in ("provisions", "applies_to"):
            value = item.get(field)
            if not (isinstance(value, str) and value.strip()):
                errors.append(f"{where}: '{field}' must not be empty")
        if not _is_iso_date(item.get("date")):
            errors.append(f"{where}: 'date' must be an ISO date (YYYY-MM-DD)")
    return errors


# --- the corpus already holds a document's text ------------------------------------------------


def text_holder(
    doc: dict[str, Any], metadata: list[dict[str, Any]], corpus_slugs: Iterable[str]
) -> str | None:
    """The slug of the consolidated text (VBHN) in the corpus that already holds this document's
    text, or None.

    The corpus already holds a document's text when the document is in the `consolidates` list
    of a consolidated text in the corpus. A consolidated text is never held: it is the holder.
    Each caller passes its own corpus: the indexed documents, the parsed ones, or the ones with a
    file or a download URL.
    """
    if doc.get("consolidated"):
        return None
    corpus = set(corpus_slugs)
    for other in metadata:
        if (
            other.get("consolidated")
            and other.get("slug") in corpus
            and doc.get("doc_id") in (other.get("consolidates") or [])
        ):
            return other["slug"]
    return None


def corpus_holds_text(
    doc: dict[str, Any], metadata: list[dict[str, Any]], corpus_slugs: Iterable[str]
) -> bool:
    return text_holder(doc, metadata, corpus_slugs) is not None


def raw_corpus_slugs(docs: list[dict[str, Any]], root: Path = ROOT) -> set[str]:
    """The corpus as the download and extract steps see it: entries with a download URL or a
    file in data/raw/."""
    return {d["slug"] for d in docs if d.get("source_url") or (root / d["local_path"]).exists()}


def validate_entry(doc: Any) -> list[str]:
    """Return the problems found in one metadata entry (an empty list means it is valid)."""
    if not isinstance(doc, dict):
        return ["entry is not a mapping"]
    label = doc.get("slug") or doc.get("doc_id") or "?"
    errors = [f"{label}: missing field '{f}'" for f in REQUIRED_FIELDS if f not in doc]
    if errors:
        return errors

    for field in NON_EMPTY_FIELDS:
        if doc[field] in (None, ""):
            errors.append(f"{label}: '{field}' must not be empty")
    if doc["doc_type"] not in DOC_TYPES:
        errors.append(f"{label}: doc_type '{doc['doc_type']}' not in {sorted(DOC_TYPES)}")
    if doc["status"] not in STATUSES:
        errors.append(f"{label}: status '{doc['status']}' not in {sorted(STATUSES)}")
    for field in ("issued_date", "effective_date"):
        if doc[field] not in (None, "") and not _is_iso_date(doc[field]):
            errors.append(f"{label}: {field} '{doc[field]}' is not an ISO date (YYYY-MM-DD)")

    if not isinstance(doc["consolidated"], bool):
        errors.append(f"{label}: 'consolidated' must be true or false")
    for field in ("consolidates", "amended_by"):
        if not _is_str_list(doc[field]):
            errors.append(f"{label}: '{field}' must be a list of document numbers")
    if doc["consolidated"] is True and doc["doc_id"] not in (doc["consolidates"] or []):
        errors.append(f"{label}: a consolidated text must list its doc_id in 'consolidates'")
    if doc["consolidated"] is False and doc["consolidates"]:
        errors.append(f"{label}: 'consolidates' must be empty when consolidated is false")
    base_date = doc.get("base_effective_date")
    if base_date not in (None, "") and not _is_iso_date(base_date):
        errors.append(f"{label}: base_effective_date '{base_date}' is not an ISO date (YYYY-MM-DD)")
    if doc["consolidated"] is True and base_date in (None, ""):
        errors.append(f"{label}: 'base_effective_date' is required when consolidated is true")
    errors.extend(_repealed_parts_errors(doc, label))
    errors.extend(_application_dates_errors(doc, label))

    slug = doc["slug"]
    if not isinstance(slug, str) or not SLUG_RE.match(slug):
        errors.append(f"{label}: slug '{slug}' is not lowercase-ascii-with-hyphens")
    elif isinstance(doc["doc_id"], str):
        base = slugify_doc_id(doc["doc_id"])
        if slug != base and not slug.startswith(base + "-"):
            errors.append(f"{label}: slug must be '{base}' or '{base}-<suffix>'")

    local_path = doc["local_path"]
    ext = str(local_path).rsplit(".", 1)[-1] if "." in str(local_path) else ""
    if ext not in RAW_EXTENSIONS or local_path != f"data/raw/{slug}.{ext}":
        errors.append(f"{label}: local_path must be data/raw/{slug}.<pdf|docx|doc>")

    url = doc["source_url"]
    if url not in (None, "") and not (isinstance(url, str) and is_allowed_url(url)):
        errors.append(f"{label}: source_url host is not an allowed official site: {url}")
    sha = doc["sha256"]
    if sha not in (None, "") and not (isinstance(sha, str) and SHA256_RE.match(sha)):
        errors.append(f"{label}: sha256 must be empty or 64 lowercase hex characters")
    retrieved = doc["retrieved_at"]
    if retrieved not in (None, "") and not _is_iso_datetime_with_tz(retrieved):
        errors.append(f"{label}: retrieved_at must be an ISO datetime with a UTC offset")
    if doc["notes"] is not None and not isinstance(doc["notes"], str):
        errors.append(f"{label}: notes must be text")
    return errors


def validate_documents(docs: Any) -> list[str]:
    """Validate all entries and check that slugs are unique."""
    if not isinstance(docs, list):
        return ["documents must be a list"]
    errors: list[str] = []
    seen: set[str] = set()
    for doc in docs:
        errors.extend(validate_entry(doc))
        slug = doc.get("slug") if isinstance(doc, dict) else None
        if isinstance(slug, str):
            if slug in seen:
                errors.append(f"{slug}: duplicate slug")
            seen.add(slug)
    return errors
