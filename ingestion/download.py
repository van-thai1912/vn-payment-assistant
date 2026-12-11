"""Download the source documents listed in data/metadata.yaml into data/raw/.

Usage:
    uv run python -m ingestion.download              # all documents
    uv run python -m ingestion.download --only SLUG  # one or more slugs

Each file is saved as its `local_path` (data/raw/{slug}.{ext}). Files that already exist are
never downloaded again or modified; only their sha256 is filled in. The script fetches every URL
once, one at a time, and never retries: on a block (403, login page, CAPTCHA, wrong content) it
saves nothing and prints the URL and the exact filename to save by hand. Exit code 1 means
something needs manual attention.

An entry without a source_url whose text the corpus already holds (it is in the `consolidates`
list of a consolidated text that has a file or a URL; ingestion.metadata.text_holder) is
skipped: there is nothing to download by hand.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from itertools import chain
from pathlib import Path
from typing import Any

import httpx

from ingestion.metadata import (
    ROOT,
    is_allowed_url,
    load_metadata,
    raw_corpus_slugs,
    save_metadata,
    text_holder,
    validate_documents,
)

USER_AGENT = "vn-payment-assistant/0.1 (legal-text research; python-httpx)"
TIMEOUT = httpx.Timeout(60.0)
VN_TZ = timezone(timedelta(hours=7))
BLOCK_STATUSES = frozenset({401, 403, 407, 429, 451})
MAGIC_BYTES = {"pdf": b"%PDF-", "docx": b"PK\x03\x04", "doc": b"\xd0\xcf\x11\xe0"}
BLOCK_WORDS = ("captcha", "login", "log in", "sign in", "đăng nhập")
HEAD_BYTES = 8192


@dataclass
class Outcome:
    slug: str
    status: str  # "downloaded", "exists", "skipped", "manual" or "changed"
    detail: str = ""


def check_response(status_code: int, content_type: str, head: bytes, ext: str) -> str | None:
    """Return why a response cannot be saved as a .{ext} file, or None if it looks right."""
    if status_code in BLOCK_STATUSES:
        return f"HTTP {status_code}: access blocked"
    if status_code >= 400:
        return f"HTTP {status_code}"
    text = head[:HEAD_BYTES].decode("utf-8", errors="ignore").lower()
    if "html" in content_type.lower() or text.lstrip().startswith("<"):
        for word in BLOCK_WORDS:
            if word in text:
                return f"got an HTML page mentioning '{word}' (login or CAPTCHA page)"
        return "got an HTML page instead of the file"
    magic = MAGIC_BYTES.get(ext)
    if magic is None:
        return f"unsupported file extension .{ext}"
    if not head.startswith(magic):
        return f"content is not a .{ext} file (unexpected first bytes {head[:8]!r})"
    return None


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def now_iso() -> str:
    return datetime.now(VN_TZ).isoformat(timespec="seconds")


def _record_existing(doc: dict[str, Any], target: Path) -> Outcome:
    digest = sha256_file(target)
    if doc["sha256"] and doc["sha256"] != digest:
        return Outcome(
            doc["slug"],
            "changed",
            f"{doc['local_path']} no longer matches the sha256 in metadata.yaml "
            "(files in data/raw/ must not be edited); metadata left unchanged",
        )
    doc["sha256"] = digest
    if not doc["retrieved_at"]:
        mtime = datetime.fromtimestamp(target.stat().st_mtime, VN_TZ)
        doc["retrieved_at"] = mtime.isoformat(timespec="seconds")
    return Outcome(doc["slug"], "exists", "already in data/raw/, not downloaded again")


def download_one(
    client: httpx.Client,
    doc: dict[str, Any],
    root: Path = ROOT,
    held_by: str | None = None,
) -> Outcome:
    """Fetch one document if needed and update its sha256 / retrieved_at in `doc`. `held_by` is
    the consolidated text that already holds this document's text (text_holder), if any."""
    slug = doc["slug"]
    target = root / doc["local_path"]
    if target.exists():
        return _record_existing(doc, target)

    url = doc["source_url"]
    if not url and held_by:
        return Outcome(slug, "skipped", f"its text is already in the corpus through {held_by}")
    if not url:
        return Outcome(slug, "manual", "source_url is empty: no usable official file yet")
    if not is_allowed_url(url):
        return Outcome(slug, "manual", "the URL is not on an allowed official site")

    ext = target.suffix.lstrip(".").lower()
    part = target.with_name(target.name + ".part")
    try:
        with client.stream("GET", url) as response:
            final_url = str(response.url)
            if not is_allowed_url(final_url):
                return Outcome(slug, "manual", f"redirected to a non-official host: {final_url}")
            chunks = response.iter_bytes(chunk_size=1 << 16)
            buffered: list[bytes] = []
            head = b""
            for chunk in chunks:
                buffered.append(chunk)
                head += chunk
                if len(head) >= HEAD_BYTES:
                    break
            reason = check_response(
                response.status_code, response.headers.get("content-type", ""), head, ext
            )
            if reason:
                return Outcome(slug, "manual", reason)

            target.parent.mkdir(parents=True, exist_ok=True)
            digest = hashlib.sha256()
            size = 0
            with part.open("wb") as fh:
                for chunk in chain(buffered, chunks):
                    fh.write(chunk)
                    digest.update(chunk)
                    size += len(chunk)
        os.replace(part, target)
    except httpx.HTTPError as exc:
        return Outcome(slug, "manual", f"request failed: {type(exc).__name__}: {exc}")
    finally:
        part.unlink(missing_ok=True)

    doc["sha256"] = digest.hexdigest()
    doc["retrieved_at"] = now_iso()
    return Outcome(slug, "downloaded", f"{size / 1_048_576:.2f} MB")


def manual_instructions(doc: dict[str, Any], reason: str) -> str:
    url = doc["source_url"] or "(not set; see this document's notes in data/metadata.yaml)"
    return (
        f"- {doc['doc_id']}: {doc['title']}\n"
        f"    URL:     {url}\n"
        f"    Reason:  {reason}\n"
        f"    Save as: {doc['local_path']}"
    )


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--only", nargs="+", metavar="SLUG", help="download only these slugs")
    args = parser.parse_args(argv)

    docs = load_metadata()
    errors = validate_documents(docs)
    if errors:
        print("data/metadata.yaml is invalid; fix it first:", *errors, sep="\n  ")
        return 1
    selected = docs
    if args.only:
        unknown = set(args.only) - {d["slug"] for d in docs}
        if unknown:
            print(f"Unknown slug(s): {', '.join(sorted(unknown))}")
            return 1
        selected = [d for d in docs if d["slug"] in args.only]

    outcomes: list[tuple[dict[str, Any], Outcome]] = []
    headers = {"User-Agent": USER_AGENT}
    corpus = raw_corpus_slugs(docs)
    with httpx.Client(headers=headers, timeout=TIMEOUT, follow_redirects=True) as client:
        for doc in selected:
            outcome = download_one(client, doc, held_by=text_holder(doc, docs, corpus))
            outcomes.append((doc, outcome))
            print(f"[{outcome.status:<10}] {outcome.slug:<24} {outcome.detail}")

    save_metadata(docs)
    print("\nUpdated sha256 / retrieved_at in data/metadata.yaml")
    return print_summary(outcomes)


def print_summary(outcomes: list[tuple[dict[str, Any], Outcome]]) -> int:
    """Print the warnings, the skipped entries and the manual-download list; return the exit
    code (1 when a file needs a manual download or changed)."""
    changed = [(d, o) for d, o in outcomes if o.status == "changed"]
    manual = [(d, o) for d, o in outcomes if o.status == "manual"]
    skipped = [(d, o) for d, o in outcomes if o.status == "skipped"]
    for doc, outcome in changed:
        print(f"\nWARNING {doc['slug']}: {outcome.detail}")
    if skipped:
        print("\nSkipped, nothing to download (the corpus already holds the text):")
        for doc, outcome in skipped:
            print(f"- {doc['doc_id']}: {outcome.detail}")
    if manual:
        print("\nMANUAL DOWNLOAD NEEDED (no automatic retry). Save each file under the exact name,")
        print("then run this command again to fill in sha256 and retrieved_at:")
        for doc, outcome in manual:
            print(manual_instructions(doc, outcome.detail))
    else:
        print("Manual downloads needed: none")
    return 1 if manual or changed else 0


if __name__ == "__main__":
    raise SystemExit(main())
