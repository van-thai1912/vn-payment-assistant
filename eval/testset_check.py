"""Deterministic checks of a test set before its review (Task 8), and helpers the review sheet
shares. No retrieval, no model and no API call: a data check, so it is allowed on the held-out
test set v3.

Usage (files in eval/testset/):
    uv run python -m eval.testset_check <questions_v3.jsonl> <questions_p2.jsonl>
    uv run python -m eval.testset_check --fill <questions_p2.jsonl>
    uv run python -m eval.testset_check --shared-units <questions_v3.jsonl> <questions_p2.jsonl>

`--fill` first writes each calculation question's expected_result from eval.reference_calc.
`--shared-units` also lists the gold units p2 shares with v3 (only on request).

Checks for each file given (a failure makes the exit code 1; a warning does not):
1. schema (eval.retrieval.validate_question); ids unique across every test set;
2. every gold unit exists: an article or clause in the parsed tree and matched by a chunk; an
   appendix or note chunk;
3. evidence, after normalization (NFC, footnote marks removed, whitespace collapsed): in a
   matching chunk and, for a clause, inside that clause's own text; an appendix phrase comes from
   the row body, is under 200 characters, is held whole by a fixed window, and matches one row or
   every row;
4. expected_result equals eval.reference_calc's for expected_args, and gold_answer states the
   headline amounts written "1.234.567";
5. modes: R1, every gold unit is searchable in its question's mode (40-goc and 41-2025 are
   superseded inside the corpus, so only in "all"; notes in both); R2, a temporal question with
   gold in 40-goc also has gold in 40-vbhn (a before/after question on 40/2024);
6. the out_of_scope questions of v3 and p2 have oos_probes; a probe found accent-free in a chunk
   text is a warning for the review (a review aid, not proof);
7. near-duplicates, by text only: character 4-gram Jaccard >= 0.50, or syllable-bigram
   containment >= 0.70, against any question of v1, v2, v3 or p2 (text folded: lowercase, no
   diacritics, digit runs -> 0);
8. coverage: questions by document (of their gold) and type.

Output: eval/reports/testset_check_{ts}.json (thresholds, git commit, timestamp, the sha256 of each
file, results by question id). Held-out (v3) questions appear by id only: no question text, gold
excerpt or probe phrase, on the console or in the report.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import unicodedata
from collections import Counter
from functools import cache
from pathlib import Path
from typing import Any

from eval.metrics import flat, gold_form, matches
from eval.reference_calc import CalcError, expected_result, format_dong, headline_amounts
from eval.retrieval import (
    DEV_TESTSETS,
    HELD_OUT_SOURCE,
    QUESTION_TYPES,
    REPORTS_DIR,
    TESTSET_V3_PATH,
    held_out_ids,
    load_questions,
)
from ingestion.build_index import CHUNKS_PATH, read_chunks
from ingestion.chunking_baseline import OVERLAP
from ingestion.metadata import load_metadata
from retrieval.hybrid import superseded_slugs
from retrieval.runtime import ROOT, git_info, now_vn, stamp
from retrieval.text_norm import nfc

PARSED_DIR = ROOT / "data" / "processed" / "parsed"
FIXED_PATH = CHUNKS_PATH.with_name("chunks_fixed.jsonl")
ALL_TESTSETS = (*DEV_TESTSETS, TESTSET_V3_PATH)
NEW_SOURCES = ("drafted-p2", HELD_OUT_SOURCE)
# Fixed on v1+v2 (digit-folded) before the first new question was written. Only two pairs reach
# 0.50: seed-01 / seed-11 (0.54 / 0.58: one question, accented and not) and q23 / v2-06 (0.52 /
# 0.69: one template, other amounts). The next is 0.43 (seed-01 / q42: same topic, another
# question); the highest containment of two different questions is 0.60 (q50 / v2-20).
NEAR_DUP_JACCARD = 0.50
NEAR_DUP_CONTAINMENT = 0.70
LIST_SIMILAR = 0.35
GOC, VBHN = "40-2024-tt-nhnn-goc", "40-2024-tt-nhnn-vbhn"
MARK = re.compile(r"\[\^\d+\]")
DIGITS = re.compile(r"\d+(?:[.,]\d+)*")
SYLLABLE = re.compile(r"[^\W_]+")
PROBE_HITS_SHOWN = 5


# --- text forms -------------------------------------------------------------------------------


def norm(text: str) -> str:
    """The form evidence is matched in: NFC, footnote marks removed, whitespace collapsed."""
    return flat(MARK.sub("", nfc(text)))


def _fold_char(ch: str) -> str:
    low = ch.lower()
    if not low:
        return ch
    if low == "đ":
        return "d"
    return unicodedata.normalize("NFD", low)[0]


def fold(text: str) -> str:
    """Lowercase without diacritics, one character for each character of nfc(text), so that a
    match in the folded text maps back to the same span of the original."""
    return "".join(_fold_char(ch) for ch in nfc(text))


@cache
def similarity_form(text: str) -> str:
    """Folded syllables with every digit run as 0: '3tr' and '50 triệu' compare like '0tr' and
    '0 trieu', so two questions that differ only in their numbers look alike."""
    return " ".join(SYLLABLE.findall(DIGITS.sub("0", fold(text))))


def _grams(form: str, n: int = 4) -> frozenset[str]:
    if len(form) <= n:
        return frozenset({form}) if form else frozenset()
    return frozenset(form[i : i + n] for i in range(len(form) - n + 1))


def _pairs(form: str) -> frozenset[tuple[str, str]]:
    words = form.split()
    return frozenset(zip(words, words[1:], strict=False))


def jaccard(a: frozenset[Any], b: frozenset[Any]) -> float:
    return len(a & b) / len(a | b) if a | b else 0.0


def containment(a: frozenset[Any], b: frozenset[Any]) -> float:
    return len(a & b) / min(len(a), len(b)) if a and b else 0.0


@cache
def _text_form(text: str) -> tuple[frozenset[str], frozenset[tuple[str, str]]]:
    form = similarity_form(text)
    return _grams(form), _pairs(form)


def question_forms(q: dict[str, Any]) -> list[tuple[frozenset[str], frozenset[tuple[str, str]]]]:
    texts = [q["question"]] + ([q["question_accented"]] if q.get("question_accented") else [])
    return [_text_form(text) for text in texts]


def similarity(a: dict[str, Any], b: dict[str, Any]) -> tuple[float, float]:
    """(character 4-gram Jaccard, syllable-bigram containment), each the highest over the forms
    of the two questions (a no_diacritics question also has its accented form)."""
    best_j = best_c = 0.0
    for grams_a, pairs_a in question_forms(a):
        for grams_b, pairs_b in question_forms(b):
            best_j = max(best_j, jaccard(grams_a, grams_b))
            best_c = max(best_c, containment(pairs_a, pairs_b))
    return round(best_j, 3), round(best_c, 3)


def near_duplicate(score: tuple[float, float]) -> bool:
    return score[0] >= NEAR_DUP_JACCARD or score[1] >= NEAR_DUP_CONTAINMENT


def load_pool(paths: tuple[Path, ...] = ALL_TESTSETS) -> list[dict[str, Any]]:
    """Every question of the test sets that exist (v3 included: a data check), each with the file
    name it comes from under "_file"."""
    pool = []
    for path in paths:
        if Path(path).exists():
            for q in load_questions(path, allow_held_out=True):
                pool.append({**q, "_file": Path(path).name})
    return pool


def nearest(
    q: dict[str, Any], pool: list[dict[str, Any]], k: int = 3
) -> list[tuple[dict[str, Any], tuple[float, float]]]:
    """The k most similar other questions of the pool, by Jaccard then containment."""
    scored = [(other, similarity(q, other)) for other in pool if other["id"] != q["id"]]
    scored.sort(key=lambda pair: (pair[1][0], pair[1][1]), reverse=True)
    return scored[:k]


# --- the corpus -------------------------------------------------------------------------------


@cache
def parsed_units(slug: str) -> dict[tuple[str, str | None], str]:
    """(article, clause) -> that unit's text in the parsed tree (a clause with its points;
    (article, None) -> the whole article). Empty when the document has no parsed file."""
    path = PARSED_DIR / f"{slug}.json"
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    units: dict[tuple[str, str | None], str] = {}

    def subtree(node: dict[str, Any]) -> str:
        parts = [node.get("text") or ""] + [subtree(c) for c in node.get("children", [])]
        return "\n".join(p for p in parts if p)

    def walk(node: dict[str, Any], article: str | None) -> None:
        kind = node.get("type")
        if kind == "article":
            article = str(node["number"])
            units[(article, None)] = subtree(node)
        elif kind == "clause" and article is not None:
            units[(article, str(node["number"]))] = subtree(node)
        for child in node.get("children", []):
            walk(child, article)

    for top in data["tree"]:
        walk(top, None)
    return units


def appendix_body(chunk: dict[str, Any]) -> str:
    """An appendix row chunk without its breadcrumb, the note lines the chunker adds (one per
    amendment record) and the legend after them."""
    lines = chunk["text"].split("\n")
    end = chunk.get("legend_line") or len(lines)
    return "\n".join(lines[1 : end - len(chunk.get("amendments") or [])])


def _without_evidence(item: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in item.items() if k != "evidence"}


def unit_label(item: dict[str, Any]) -> str:
    form = gold_form(item)
    if form == "note":
        return f"{item['slug']} ghi chú {item['note']}"
    if form == "appendix":
        return f"{item['slug']} Phụ lục {item['appendix']}"
    clause = f" khoản {item['clause']}" if item.get("clause") else ""
    return f"{item['slug']} Điều {item['article']}{clause}"


def gold_chunks(item: dict[str, Any], chunks: list[dict[str, Any]]) -> list[str]:
    """The ids of the chunks a gold unit matches (an appendix unit: the rows its evidence picks)."""
    return [c["chunk_id"] for c in chunks if matches(c, item)]


# --- checks -----------------------------------------------------------------------------------


def unit_problems(item: dict[str, Any], chunks: list[dict[str, Any]]) -> list[str]:
    """Does the gold unit exist? An article or clause must be in the parsed tree and matched by a
    chunk; an appendix or note by a chunk (evidence aside)."""
    form = gold_form(item)
    if form == "article":
        units = parsed_units(item["slug"])
        article = str(item["article"])
        clause = str(item["clause"]) if item.get("clause") else None
        if (article, None) not in units:
            return [f"{unit_label(item)}: no such article in the parsed text"]
        if clause is not None and (article, clause) not in units:
            return [f"{unit_label(item)}: no such clause in the parsed text"]
    base = _without_evidence(item)
    if not any(matches(c, base) for c in chunks):
        return [f"{unit_label(item)}: no chunk matches this unit"]
    return []


def evidence_problems(
    item: dict[str, Any],
    chunks: list[dict[str, Any]],
    windows: list[dict[str, Any]] | None = None,
) -> list[str]:
    label = unit_label(item)
    phrase = norm(item.get("evidence") or "")
    if not phrase:
        return [f"{label}: no evidence phrase"]
    base = _without_evidence(item)
    candidates = [c for c in chunks if matches(c, base)]
    problems = []
    if not any(phrase in norm(c["text"]) for c in candidates):
        problems.append(f"{label}: evidence is not in a matching chunk")
    form = gold_form(item)
    if form == "article" and item.get("clause"):
        text = parsed_units(item["slug"]).get((str(item["article"]), str(item["clause"])))
        if text is None or phrase not in norm(text):
            problems.append(f"{label}: evidence is not inside the clause's own text")
    if form == "appendix":
        rows = [c for c in candidates if c.get("kind") == "appendix"]
        if len(phrase) >= OVERLAP:
            problems.append(f"{label}: evidence is {len(phrase)} characters (under {OVERLAP})")
        if not any(phrase in norm(appendix_body(c)) for c in rows):
            problems.append(f"{label}: evidence is not in a row body (legend or note line?)")
        hit = [c for c in rows if phrase in norm(c["text"])]
        if hit and len(hit) != 1 and len(hit) != len(rows):
            problems.append(f"{label}: evidence matches {len(hit)} of {len(rows)} rows")
        if windows is not None:
            held = [w for w in windows if matches(w, item) and phrase in norm(w["text"])]
            if not held:
                problems.append(f"{label}: no fixed window holds the evidence whole")
    return problems


def calculation_problems(q: dict[str, Any]) -> list[str]:
    if "expected_tool" not in q:
        return []
    tool = q["expected_tool"]
    try:
        want = expected_result(tool, q["expected_args"])
    except (CalcError, TypeError) as exc:
        return [f"expected_args rejected: {exc}"]
    problems = []
    if q.get("expected_result") != want:
        problems.append("expected_result differs from eval.reference_calc's (run with --fill)")
    amounts = [format_dong(a) for a in headline_amounts(tool, want)]
    missing = [a for a in amounts if a not in q["gold_answer"]]
    if missing:
        problems.append(f"gold_answer does not state {', '.join(missing)}")
    return problems


def mode_problems(q: dict[str, Any], superseded: set[str]) -> list[str]:
    problems = []
    for i, item in enumerate(q["gold"], 1):
        if gold_form(item) != "note" and item["slug"] in superseded and q["mode"] != "all":
            problems.append(f"gold [{i}] is in {item['slug']}, searchable only in mode 'all' (R1)")
    slugs = {item["slug"] for item in q["gold"]}
    if q["type"] == "temporal" and GOC in slugs and VBHN not in slugs:
        problems.append(f"a before/after question on 40/2024 needs gold in {VBHN} too (R2)")
    return problems


@cache
def folded_text(text: str) -> tuple[str, str]:
    """A chunk text flattened (NFC, whitespace collapsed) and its fold, cached per text."""
    flattened = flat(nfc(text))
    return flattened, fold(flattened)


def probe_hits(q: dict[str, Any], chunks: list[dict[str, Any]]) -> list[dict[str, str]]:
    """Each oos_probe found accent-free, on syllable boundaries, in a chunk text: the probe, the
    chunk id, the matched phrase with its accents and a little context. One hit per probe and
    chunk."""
    hits = []
    for probe in q.get("oos_probes") or []:
        pattern = re.compile(r"(?<!\w)" + re.escape(" ".join(fold(probe).split())) + r"(?!\w)")
        for chunk in chunks:
            text, folded = folded_text(chunk["text"])
            found = pattern.search(folded)
            if found:
                start, end = found.span()
                context = text[max(start - 30, 0) : end + 30]
                hits.append(
                    {
                        "probe": probe,
                        "chunk_id": chunk["chunk_id"],
                        "phrase": text[start:end],
                        "context": context,
                    }
                )
    return hits


def format_hits(hits: list[dict[str, str]], shown: int = PROBE_HITS_SHOWN) -> str:
    """'tỷ giá → 40-2024-tt-nhnn-vbhn#d7 «tỷ giá» (…context…)', a line per hit, the first
    `shown` of each probe, then a count of the rest."""
    lines, per_probe = [], Counter()
    for hit in hits:
        per_probe[hit["probe"]] += 1
        if per_probe[hit["probe"]] <= shown:
            lines.append(
                f"{hit['probe']} → {hit['chunk_id']} «{hit['phrase']}» (…{hit['context']}…)"
            )
    for probe, count in per_probe.items():
        if count > shown:
            lines.append(f"{probe}: {count - shown} more chunk(s)")
    return "\n".join(lines)


# --- coverage and shared units ----------------------------------------------------------------


def coverage_table(questions: list[dict[str, Any]], slugs: list[str]) -> dict[str, dict[str, int]]:
    """Questions per document (each document of a question's gold counts it once) and type; the
    row "(no gold)" holds out-of-scope and tool-only questions."""
    table: dict[str, Counter[str]] = {slug: Counter() for slug in slugs}
    table["(no gold)"] = Counter()
    for q in questions:
        docs = {g["slug"] for g in q["gold"]} or {"(no gold)"}
        for doc in docs:
            table.setdefault(doc, Counter())[q["type"]] += 1
    return {doc: dict(counts) for doc, counts in table.items()}


def format_coverage(table: dict[str, dict[str, int]], questions: list[dict[str, Any]]) -> str:
    types = [t for t in QUESTION_TYPES if any(t in row for row in table.values())]
    width = max(len(doc) for doc in table)
    head = f"{'document':<{width}} " + " ".join(f"{t[:13]:>13}" for t in types) + "  total"
    lines = [head, "-" * len(head)]
    for doc, row in table.items():
        cells = " ".join(f"{row.get(t, 0):>13}" for t in types)
        lines.append(f"{doc:<{width}} {cells}  {sum(row.values()):>5}")
    by_type = Counter(q["type"] for q in questions)
    cells = " ".join(f"{by_type.get(t, 0):>13}" for t in types)
    lines.append(f"{'questions':<{width}} {cells}  {len(questions):>5}")
    return "\n".join(lines)


def unit_keys(item: dict[str, Any], chunks: list[dict[str, Any]]) -> set[tuple[Any, ...]]:
    form = gold_form(item)
    if form == "note":
        return {("note", item["slug"], item["note"])}
    if form == "appendix":
        return {("row", chunk_id) for chunk_id in gold_chunks(item, chunks)}
    clause = str(item["clause"]) if item.get("clause") else None
    return {("article", item["slug"], str(item["article"]), clause)}


def _overlap(a: tuple[Any, ...], b: tuple[Any, ...]) -> bool:
    if a[0] != b[0]:
        return False
    if a[0] == "article":
        return a[1:3] == b[1:3] and (a[3] == b[3] or a[3] is None or b[3] is None)
    return a == b


def key_label(key: tuple[Any, ...]) -> str:
    if key[0] == "article":
        clause = f" khoản {key[3]}" if key[3] else ""
        return f"{key[1]} Điều {key[2]}{clause}"
    if key[0] == "note":
        return f"{key[1]} ghi chú {key[2]}"
    return key[1]


def shared_units(
    held_out: list[dict[str, Any]], development: list[dict[str, Any]], chunks: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """The gold units of the development questions that a held-out question also uses as gold
    (same article and clause, or one side the whole article; the same appendix row; the same
    note), with the ids on each side."""
    v3_keys = [(key, q["id"]) for q in held_out for g in q["gold"] for key in unit_keys(g, chunks)]
    shared: dict[str, dict[str, set[str]]] = {}
    for q in development:
        for g in q["gold"]:
            for key in unit_keys(g, chunks):
                v3_ids = {qid for other, qid in v3_keys if _overlap(key, other)}
                if v3_ids:
                    entry = shared.setdefault(key_label(key), {"dev": set(), "v3": set()})
                    entry["dev"].add(q["id"])
                    entry["v3"] |= v3_ids
    return [
        {"unit": unit, "development": sorted(ids["dev"]), "v3": sorted(ids["v3"])}
        for unit, ids in sorted(shared.items())
    ]


# --- one file ---------------------------------------------------------------------------------


def fill_results(path: Path) -> int:
    """Write each calculation question's expected_result from eval.reference_calc; returns how
    many changed. Reads the file without validation (an unfilled question is not valid yet)."""
    from eval.review import save_questions

    lines = Path(path).read_text(encoding="utf-8").splitlines()
    questions = [json.loads(line) for line in lines if line.strip()]
    changed = 0
    for q in questions:
        if "expected_tool" in q and isinstance(q.get("expected_args"), dict):
            try:
                want = expected_result(q["expected_tool"], q["expected_args"])
            except (CalcError, TypeError):
                continue  # the schema check reports it
            if q.get("expected_result") != want:
                q["expected_result"] = want
                changed += 1
    save_questions(questions, path)
    return changed


def _safe(error: str, held_out: bool) -> str:
    """A schema error of a held-out file without the repr of its gold item or text."""
    if not held_out:
        return error
    return re.split(r": [\[{'\"]", error, maxsplit=1)[0]


def check_file(
    path: Path,
    chunks: list[dict[str, Any]],
    windows: list[dict[str, Any]] | None,
    pool: list[dict[str, Any]],
    superseded: set[str],
    other_ids: dict[str, str],
) -> dict[str, Any]:
    raw = Path(path).read_bytes()
    lines = [json.loads(line) for line in raw.decode("utf-8").splitlines() if line.strip()]
    held_out = bool(held_out_ids(lines, raw))
    result: dict[str, Any] = {
        "path": Path(path).name,
        "sha256": hashlib.sha256(raw).hexdigest(),
        "questions": len(lines),
        "held_out": held_out,
        "failures": [],
        "warnings": [],
    }
    try:
        questions = load_questions(path, allow_held_out=True)
    except ValueError as exc:
        errors = str(exc).splitlines()[1:] or [str(exc)]
        result["failures"] = [
            {"id": None, "check": "schema", "detail": _safe(e, held_out)} for e in errors
        ]
        return result

    def fail(q: dict[str, Any], check: str, detail: str) -> None:
        result["failures"].append({"id": q["id"], "check": check, "detail": detail})

    for q in questions:
        if q["id"] in other_ids:
            fail(q, "ids", f"id also used in {other_ids[q['id']]}")
        for item in q["gold"]:
            for problem in unit_problems(item, chunks):
                fail(q, "gold", problem)
            for problem in evidence_problems(item, chunks, windows):
                fail(q, "evidence", problem)
        for problem in calculation_problems(q):
            fail(q, "calculation", problem)
        for problem in mode_problems(q, superseded):
            fail(q, "mode", problem)
        if q["type"] == "out_of_scope":
            hits = probe_hits(q, chunks)
            if hits:
                result["warnings"].append(
                    {
                        "id": q["id"],
                        "check": "oos_probes",
                        "hits": len(hits),
                        **({} if held_out else {"detail": format_hits(hits)}),
                    }
                )
    nearest_by_id = {}
    for q in questions:
        if q["source"] not in NEW_SOURCES:
            continue
        top = nearest(q, pool, k=1)
        if not top:
            continue
        other, score = top[0]
        nearest_by_id[q["id"]] = {"id": other["id"], "jaccard": score[0], "containment": score[1]}
        if near_duplicate(score):
            fail(q, "near_duplicate", f"{other['id']}: Jaccard {score[0]}, containment {score[1]}")
    slugs = sorted({c["slug"] for c in chunks})
    result["types"] = dict(Counter(q["type"] for q in questions))
    result["coverage"] = coverage_table(questions, slugs)
    result["nearest"] = nearest_by_id
    return result


def _ids_elsewhere(paths: list[Path]) -> dict[Path, dict[str, str]]:
    """For each checked file, the ids that another test set file also uses."""
    files = {Path(p).resolve() for p in (*ALL_TESTSETS, *paths) if Path(p).exists()}
    ids: dict[Path, set[str]] = {}
    for path in files:
        lines = path.read_text(encoding="utf-8").splitlines()
        ids[path] = {json.loads(line).get("id") for line in lines if line.strip()}
    out = {}
    for path in paths:
        mine = ids[Path(path).resolve()]
        out[Path(path)] = {
            qid: other.name
            for other, theirs in ids.items()
            if other != Path(path).resolve()
            for qid in mine & theirs
        }
    return out


def run_checks(
    paths: list[Path],
    *,
    chunks_path: Path = CHUNKS_PATH,
    fixed_path: Path = FIXED_PATH,
    with_shared_units: bool = False,
) -> dict[str, Any]:
    chunks = read_chunks(chunks_path)
    windows = read_chunks(fixed_path) if fixed_path.exists() else None
    superseded = superseded_slugs(load_metadata(), {c["slug"] for c in chunks})
    pool = load_pool(tuple(dict.fromkeys(Path(p).resolve() for p in [*ALL_TESTSETS, *paths])))
    elsewhere = _ids_elsewhere(paths)
    files = [check_file(p, chunks, windows, pool, superseded, elsewhere[Path(p)]) for p in paths]
    report: dict[str, Any] = {
        "experiment": "testset_check",
        "timestamp": now_vn().isoformat(timespec="seconds"),
        "git": git_info(),
        "config": {
            "near_duplicate": {
                "char4_jaccard": NEAR_DUP_JACCARD,
                "bigram_containment": NEAR_DUP_CONTAINMENT,
                "pool": [Path(p).name for p in ALL_TESTSETS if Path(p).exists()],
            },
            "chunks_sha256": hashlib.sha256(Path(chunks_path).read_bytes()).hexdigest(),
            "fixed_windows": windows is not None,
            "superseded": sorted(superseded),
        },
        "files": files,
        "ok": all(not f["failures"] for f in files),
    }
    if with_shared_units:
        held = [q for q in pool if q["source"] == HELD_OUT_SOURCE]
        dev = [q for q in pool if q["source"] == "drafted-p2"]
        report["shared_units"] = shared_units(held, dev, chunks)
    return report


def format_report(report: dict[str, Any]) -> str:
    lines = []
    for f in report["files"]:
        tag = " (held out: ids only)" if f["held_out"] else ""
        lines.append(f"{f['path']}{tag}: {f['questions']} questions, sha256 {f['sha256']}")
        if "types" in f:
            lines.append("types: " + ", ".join(f"{t} {n}" for t, n in f["types"].items()))
            questions = [{"type": t} for t, n in f["types"].items() for _ in range(n)]
            lines.append(format_coverage(f["coverage"], questions))
        lines.append(f"failures: {len(f['failures'])}")
        for failure in f["failures"]:
            lines.append(f"  {failure['id']} [{failure['check']}] {failure['detail']}")
        lines.append(f"warnings: {len(f['warnings'])}")
        for warning in f["warnings"]:
            lines.append(f"  {warning['id']} [{warning['check']}] {warning['hits']} hit(s)")
            if warning.get("detail"):
                lines += [f"    {line}" for line in warning["detail"].splitlines()]
        top = sorted(f.get("nearest", {}).items(), key=lambda kv: -kv[1]["jaccard"])[:5]
        if top:
            pairs = "; ".join(
                f"{qid} ~ {n['id']} {n['jaccard']}/{n['containment']}" for qid, n in top
            )
            lines.append(f"most similar (Jaccard/containment): {pairs}")
        lines.append("")
    if "shared_units" in report:
        lines.append(f"gold units p2 shares with v3: {len(report['shared_units'])}")
        for unit in report["shared_units"]:
            lines.append(f"  {unit['unit']}: p2 {', '.join(unit['development'])}")
        lines.append("")
    lines.append("OK" if report["ok"] else "FAILED")
    return "\n".join(lines)


def write_report(report: dict[str, Any], reports_dir: Path = REPORTS_DIR) -> Path:
    reports_dir.mkdir(parents=True, exist_ok=True)
    path = reports_dir / f"testset_check_{stamp()}.json"
    text = json.dumps(report, ensure_ascii=False, indent=1)
    path.write_text(text + "\n", encoding="utf-8", newline="\n")
    return path


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("testsets", type=Path, nargs="+")
    parser.add_argument("--fill", action="store_true", help="write expected_result first")
    parser.add_argument(
        "--shared-units", action="store_true", help="list the gold units p2 shares with v3"
    )
    parser.add_argument("--chunks", type=Path, default=CHUNKS_PATH)
    parser.add_argument("--reports-dir", type=Path, default=REPORTS_DIR)
    args = parser.parse_args(argv)

    if args.fill:
        for path in args.testsets:
            print(f"{path.name}: expected_result written for {fill_results(path)} question(s)")
    report = run_checks(args.testsets, chunks_path=args.chunks, with_shared_units=args.shared_units)
    path = write_report(report, args.reports_dir)
    print(format_report(report))
    print(f"report: {path}")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
