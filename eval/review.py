"""Review tools for the test set: coverage, pre-review flags, the review CSV and its verdicts.

Usage (another test set: put --testset <file> before the subcommand):
    uv run python -m eval.review coverage
    uv run python -m eval.review flag eval/reports/retrieval_<ts>.json [--config hybrid_noaccent]
    uv run python -m eval.review oos
    uv run python -m eval.review csv [eval/reports/retrieval_<ts>.json] [--config hybrid_noaccent]
        [--out eval/testset/review_x.csv] [--ids q23,q36]
    uv run python -m eval.review apply eval/testset/review_v1.csv

- coverage: question types, the questions with gold in each document, in a 50-vbhn appendix and in
  a note chunk, and a document × type table.
- flag: sets needs_attention on each in-scope question with no gold unit in the config's top 5
  and adds a default note (gold ranks, top 3) to attention_note. A flag only explains a miss: the
  question and its gold are changed only for a real error, recorded in attention_note. It reads a
  retrieval run, so the held-out v3 needs --end-of-phase.
- oos: greps each out-of-scope question's oos_probes accent-free, on syllable boundaries, over the
  chunk texts; a question with hits gets needs_attention and an attention_note naming them, for
  the review (a review aid, not proof: the question is not changed).
- csv: eval/testset/review_v1.csv (or --out) in UTF-8 with BOM (Excel shows Vietnamese), one row
  per question (only --ids when given), needs_attention rows first. The gold excerpt of a unit
  starts at its `evidence` phrase (at most 300 characters); an appendix unit names the table
  rows its evidence matches. With a retrieval report, the top-3 chunks (★ when they match a gold
  unit); without one (v3), no retrieval columns. Columns when the questions have them: focus,
  expected_tool / expected_args / expected_result, oos_probes and their hits; always the gold
  chunks and the most similar question of the other test sets (a v3 question by id and score only,
  outside v3's own sheet).
- apply: reads the verdicts back (UTF-8, comma or semicolon, as Excel saves it): ok sets
  verified to true; fix and drop rows are listed to be handled by hand.

coverage, oos, csv and apply are data steps: they run on v3 too. flag does not, unless
--end-of-phase.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from eval.metrics import gold_form, matches
from eval.retrieval import (
    HELD_OUT_SOURCE,
    TESTSET_PATH,
    add_end_of_phase,
    load_for_run,
    load_questions,
)
from eval.testset_check import (
    LIST_SIMILAR,
    coverage_table,
    format_coverage,
    format_hits,
    gold_chunks,
    load_pool,
    nearest,
    probe_hits,
)
from ingestion.build_index import CHUNKS_PATH, read_chunks
from retrieval.runtime import ROOT

REVIEW_PATH = ROOT / "eval" / "testset" / "review_v1.csv"
PRE_REVIEW_CONFIG = "hybrid_noaccent"
EXCERPT_MAX = 300
FLAG_K = 5
VERDICTS = ("ok", "fix", "drop")
APPENDIX_SLUG = "50-2024-tt-nhnn-vbhn"
CSV_COLUMNS = (
    "id",
    "type",
    "mode",
    "question",
    "gold_units",
    "gold_excerpt",
    "gold_answer",
    "local_top1",
    "local_top2",
    "local_top3",
    "needs_attention",
    "attention_note",
    "verdict",
    "note",
)
FIELD_ORDER = (
    "id",
    "question",
    "question_accented",
    "type",
    "focus",
    "mode",
    "expected_tool",
    "expected_args",
    "expected_result",
    "gold",
    "gold_answer",
    "oos_probes",
    "needs_attention",
    "attention_note",
    "verified",
    "source",
)
OOS_NOTE = "OOS probe hits (review aid)"
NEAREST_SHOWN = 3


# --- the test set file ------------------------------------------------------------------------


def save_questions(questions: list[dict[str, Any]], path: Path = TESTSET_PATH) -> None:
    """One JSON object per line, fields in a fixed order (unknown fields last)."""
    lines = []
    for q in questions:
        known = {k: q[k] for k in FIELD_ORDER if k in q}
        rest = {k: v for k, v in q.items() if k not in known}
        lines.append(json.dumps({**known, **rest}, ensure_ascii=False))
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


# --- coverage ---------------------------------------------------------------------------------


def coverage(questions: list[dict[str, Any]]) -> dict[str, Any]:
    """Type counts; per document, the questions with at least one gold unit in it; the questions
    with gold in a 50-vbhn appendix and in a note chunk."""
    by_doc: Counter[str] = Counter()
    appendix = note = 0
    for q in questions:
        slugs = {g["slug"] for g in q["gold"]}
        by_doc.update(slugs)
        forms = [(g["slug"], gold_form(g)) for g in q["gold"]]
        appendix += (APPENDIX_SLUG, "appendix") in forms
        note += any(form == "note" for _, form in forms)
    return {
        "questions": len(questions),
        "types": dict(Counter(q["type"] for q in questions)),
        "modes": dict(Counter(q["mode"] for q in questions)),
        "by_doc": dict(sorted(by_doc.items())),
        "appendix_questions": appendix,
        "note_questions": note,
        "by_doc_type": coverage_table(questions, sorted(by_doc)),
    }


# --- excerpts and labels ----------------------------------------------------------------------


def _flat(text: str) -> str:
    return " ".join(text.split())


def appendix_rows(item: dict[str, Any], chunks: list[dict[str, Any]]) -> str:
    """Which rows of a table appendix an appendix gold matches: "(Nhóm I.3)", "(Giao dịch loại
    A, Giao dịch loại B)" or "(cả 4 dòng)"; empty for an appendix without rows."""
    rows = [
        c
        for c in chunks
        if c.get("slug") == item["slug"]
        and c.get("kind") == "appendix"
        and c.get("appendix") == str(item["appendix"])
        and c.get("appendix_row")
    ]
    hit = [c for c in rows if matches(c, item)]
    if not hit:
        return ""
    if len(rows) > 1 and len(hit) == len(rows):
        return f" (cả {len(rows)} dòng)"
    names = [c.get("appendix_row_name") or f"dòng {c['appendix_row']}" for c in hit]
    return f" ({', '.join(names)})"


def unit_label(item: dict[str, Any], chunks: list[dict[str, Any]] | None = None) -> str:
    form = gold_form(item)
    if form == "note":
        return f"{item['slug']}, ghi chú {item['note']}"
    if form == "appendix":
        rows = appendix_rows(item, chunks) if chunks else ""
        return f"{item['slug']}, Phụ lục {item['appendix']}{rows}"
    clause = f", khoản {item['clause']}" if item.get("clause") else ""
    return f"{item['slug']}, Điều {item['article']}{clause}"


def chunk_title(chunk: dict[str, Any]) -> str:
    """The last breadcrumb segment: "Điều 26. …", "Phụ lục 01. …", "Ghi chú [18]"."""
    if chunk.get("kind") == "fixed":
        return f"{chunk['doc_id']} (fixed window)"
    return chunk["text"].split("\n", 1)[0].split(" > ")[-1]


def body(chunk: dict[str, Any]) -> str:
    """The chunk text without its breadcrumb line."""
    return chunk["text"].split("\n", 1)[1] if "\n" in chunk["text"] else chunk["text"]


def excerpt(item: dict[str, Any], chunks: list[dict[str, Any]], limit: int = EXCERPT_MAX) -> str:
    """At most `limit` characters of the unit's text, starting at its evidence phrase (or at the
    start of its first chunk), cut at a word boundary."""
    candidates = [c for c in chunks if matches(c, item)]
    if not candidates:
        return "(no chunk matches this unit)"
    evidence = _flat(item.get("evidence") or "")
    text = _flat(body(candidates[0]))
    for chunk in candidates:
        flat = _flat(body(chunk))
        if evidence and evidence in flat:
            text = flat[flat.index(evidence) :]
            break
    if len(text) <= limit:
        return text
    cut = text[: limit - 1]
    space = cut.rfind(" ")
    return (cut[:space] if space > limit // 2 else cut) + "…"


# --- pre-review flags -------------------------------------------------------------------------


def config_records(report: dict[str, Any], config: str) -> dict[str, dict[str, Any]]:
    for c in report["configs"]:
        if c["name"] == config:
            return {r["id"]: r for r in c["questions"]}
    names = [c["name"] for c in report["configs"]]
    raise SystemExit(f"config {config!r} is not in the report (configs: {names})")


def missed(record: dict[str, Any], k: int = FLAG_K) -> bool:
    """No gold unit in the top k (in-scope questions only)."""
    ranks = record.get("gold_ranks") or []
    return bool(ranks) and not any(r is not None and r <= k for r in ranks)


def flag_missed(
    questions: list[dict[str, Any]], report: dict[str, Any], config: str = PRE_REVIEW_CONFIG
) -> list[str]:
    """Set needs_attention on questions whose gold has no unit in the top 5; returns their ids."""
    records = config_records(report, config)
    flagged = []
    for q in questions:
        record = records.get(q["id"])
        if record is None or q["type"] == "out_of_scope" or not missed(record):
            continue
        top3 = ", ".join(t["chunk_id"] for t in record["top"][:3])
        default = (
            f"Pre-review ({config}): no gold unit in the top {FLAG_K};"
            f" gold ranks {record['gold_ranks']}; top 3: {top3}."
        )
        note = (q.get("attention_note") or "").strip()
        if default not in note:
            q["attention_note"] = f"{note} | {default}" if note else default
        q["needs_attention"] = True
        flagged.append(q["id"])
    return flagged


def flag_oos(questions: list[dict[str, Any]], chunks: list[dict[str, Any]]) -> list[str]:
    """needs_attention on each out-of-scope question whose oos_probes occur in a chunk text, with
    the hits in attention_note; returns their ids. The question itself is not changed."""
    flagged = []
    for q in questions:
        if q["type"] != "out_of_scope" or not q.get("oos_probes"):
            continue
        hits = probe_hits(q, chunks)
        if not hits:
            continue
        found = "; ".join(f"{h['probe']} → {h['chunk_id']} «{h['phrase']}»" for h in hits[:6])
        more = f" and {len(hits) - 6} more" if len(hits) > 6 else ""
        default = f"{OOS_NOTE}: {found}{more}."
        note = (q.get("attention_note") or "").strip()
        if OOS_NOTE not in note:
            q["attention_note"] = f"{note} | {default}" if note else default
        q["needs_attention"] = True
        flagged.append(q["id"])
    return flagged


# --- the review CSV ---------------------------------------------------------------------------


def _json_cell(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False) if value is not None else ""


def nearest_cell(q: dict[str, Any], pool: list[dict[str, Any]]) -> str:
    """The most similar questions of the other test sets: the nearest one always, then any other
    of the top 3 at or above LIST_SIMILAR. A v3 question appears by id and score only, unless the
    row's own question is from v3 (v3's own sheet)."""
    lines = []
    for rank, (other, (jac, cont)) in enumerate(nearest(q, pool, k=NEAREST_SHOWN)):
        if rank and jac < LIST_SIMILAR and cont < LIST_SIMILAR:
            continue
        hidden = other.get("source") == HELD_OUT_SOURCE and q.get("source") != HELD_OUT_SOURCE
        text = "" if hidden else f": {other['question']}"
        lines.append(f"{other['id']} ({other.get('_file', '')}) {jac:.2f}/{cont:.2f}{text}")
    return "\n".join(lines)


def review_rows(
    questions: list[dict[str, Any]],
    report: dict[str, Any] | None,
    chunks: list[dict[str, Any]],
    config: str = PRE_REVIEW_CONFIG,
    ids: list[str] | None = None,
    pool: list[dict[str, Any]] | None = None,
) -> list[dict[str, str]]:
    """One row per question (only `ids` when given), needs_attention rows first, then test-set
    order. Without a report (v3: no retrieval before the review) there are no top-3 columns."""
    records = config_records(report, config) if report is not None else {}
    by_id = {c["chunk_id"]: c for c in chunks}
    with_focus = any("focus" in q for q in questions)
    with_tools = any("expected_tool" in q for q in questions)
    with_probes = any("oos_probes" in q for q in questions)
    if ids:
        unknown = sorted(set(ids) - {q["id"] for q in questions})
        if unknown:
            raise SystemExit(f"unknown question ids: {', '.join(unknown)}")
        questions = [q for q in questions if q["id"] in ids]
    rows = []
    for q in questions:
        question = q["question"]
        if q.get("question_accented"):
            question += f"\n(có dấu) {q['question_accented']}"
        gold = q["gold"]
        top_cells = []
        record = records.get(q["id"])
        for hit in (record["top"] if record else [])[:3]:
            chunk = by_id.get(hit["chunk_id"])
            mark = "★ " if chunk is not None and any(matches(chunk, g) for g in gold) else ""
            title = chunk_title(chunk) if chunk is not None else "?"
            top_cells.append(f"{mark}{hit['chunk_id']} — {title}")
        top_cells += [""] * (3 - len(top_cells))
        row = {"id": q["id"], "type": q["type"]}
        if with_focus:
            row["focus"] = q.get("focus") or ""
        row |= {
            "mode": q["mode"],
            "question": question,
            "gold_units": "\n".join(
                f"[{i}] {unit_label(g, chunks)}" for i, g in enumerate(gold, 1)
            ),
            "gold_chunks": "\n".join(
                f"[{i}] {', '.join(gold_chunks(g, chunks)) or '(none)'}"
                for i, g in enumerate(gold, 1)
            ),
            "gold_excerpt": "\n".join(f"[{i}] {excerpt(g, chunks)}" for i, g in enumerate(gold, 1)),
            "gold_answer": q["gold_answer"],
        }
        if with_tools:
            row |= {
                "expected_tool": q.get("expected_tool") or "",
                "expected_args": _json_cell(q.get("expected_args")),
                "expected_result": _json_cell(q.get("expected_result")),
            }
        if with_probes:
            probes = q.get("oos_probes") or []
            hits = probe_hits(q, chunks) if probes else []
            row |= {
                "oos_probes": "\n".join(probes),
                "oos_probe_hits": format_hits(hits) if hits else ("(none)" if probes else ""),
            }
        if pool is not None:
            row["nearest"] = nearest_cell(q, pool)
        if report is not None:
            row |= {
                "local_top1": top_cells[0],
                "local_top2": top_cells[1],
                "local_top3": top_cells[2],
            }
        row |= {
            "needs_attention": "yes" if q.get("needs_attention") else "",
            "attention_note": q.get("attention_note") or "",
            "verdict": "",
            "note": "",
        }
        rows.append(row)
    order = {q["id"]: i for i, q in enumerate(questions)}
    return sorted(rows, key=lambda r: (r["needs_attention"] != "yes", order[r["id"]]))


def write_csv(rows: list[dict[str, str]], path: Path = REVIEW_PATH) -> Path:
    """UTF-8 with BOM so Excel opens it with Vietnamese text intact. The columns are the rows'
    own (CSV_COLUMNS when there is no row)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = list(rows[0]) if rows else list(CSV_COLUMNS)
    with path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    return path


def read_csv(path: Path = REVIEW_PATH) -> list[dict[str, str]]:
    """Read the review CSV back as Excel may have saved it: UTF-8 with or without BOM, comma or
    semicolon delimiter. A file in another encoding stops with a message."""
    raw = Path(path).read_bytes()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise SystemExit(
            f"{path} is not UTF-8 ({exc}). In Excel use File > Save As > 'CSV UTF-8 (Comma"
            " delimited)' and run this again."
        ) from exc
    header = text.split("\n", 1)[0]
    delimiter = ";" if header.count(";") > header.count(",") else ","
    rows = list(csv.DictReader(io.StringIO(text, newline=""), delimiter=delimiter))
    missing = [c for c in ("id", "verdict", "note") if rows and c not in rows[0]]
    if missing:
        raise SystemExit(f"{path}: missing column(s) {missing}")
    return rows


def apply_verdicts(
    questions: list[dict[str, Any]], rows: list[dict[str, str]]
) -> dict[str, list[dict[str, str]]]:
    """ok -> verified true. Returns the rows by verdict ("ok", "fix", "drop", "missing",
    "unknown"); fix and drop are applied by hand."""
    by_id = {q["id"]: q for q in questions}
    out: dict[str, list[dict[str, str]]] = {k: [] for k in (*VERDICTS, "missing", "unknown")}
    for row in rows:
        verdict = (row.get("verdict") or "").strip().lower()
        if row["id"] not in by_id:
            out["unknown"].append(row)
        elif verdict == "ok":
            by_id[row["id"]]["verified"] = True
            out["ok"].append(row)
        elif verdict in VERDICTS:
            out[verdict].append(row)
        else:
            out["missing"].append(row)
    return out


# --- CLI --------------------------------------------------------------------------------------


def _load_report(path: Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--testset", type=Path, default=TESTSET_PATH)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("coverage", help="types and coverage of the test set")
    flag_parser = sub.add_parser("flag", help="flag the misses of a pre-review retrieval run")
    flag_parser.add_argument("report", type=Path)
    flag_parser.add_argument("--config", default=PRE_REVIEW_CONFIG)
    add_end_of_phase(flag_parser)
    oos_parser = sub.add_parser("oos", help="flag out-of-scope questions whose probes hit")
    oos_parser.add_argument("--chunks", type=Path, default=CHUNKS_PATH)
    csv_parser = sub.add_parser("csv", help="the review sheet")
    csv_parser.add_argument("report", type=Path, nargs="?", default=None)
    csv_parser.add_argument("--config", default=PRE_REVIEW_CONFIG)
    csv_parser.add_argument("--out", type=Path, default=REVIEW_PATH)
    csv_parser.add_argument("--chunks", type=Path, default=CHUNKS_PATH)
    csv_parser.add_argument("--ids", default=None, help="comma list: only these questions")
    apply_parser = sub.add_parser("apply")
    apply_parser.add_argument("csv_path", type=Path)
    args = parser.parse_args(argv)

    if args.command == "flag":
        questions, _ = load_for_run(args.testset, end_of_phase=args.end_of_phase, full_run=True)
        flagged = flag_missed(questions, _load_report(args.report), args.config)
        save_questions(questions, args.testset)
        print(f"flagged {len(flagged)}: {', '.join(flagged) or 'none'}")
        return 0
    questions = load_questions(args.testset, allow_held_out=True)  # data steps
    if args.command == "coverage":
        print(json.dumps(coverage(questions), ensure_ascii=False, indent=2))
        chunks = read_chunks(CHUNKS_PATH) if CHUNKS_PATH.exists() else []
        slugs = sorted({c["slug"] for c in chunks})
        print(format_coverage(coverage_table(questions, slugs), questions))
        return 0
    if args.command == "oos":
        flagged = flag_oos(questions, read_chunks(args.chunks))
        save_questions(questions, args.testset)
        print(f"flagged {len(flagged)}: {', '.join(flagged) or 'none'}")
        return 0
    if args.command == "csv":
        ids = args.ids.split(",") if args.ids else None
        report = _load_report(args.report) if args.report else None
        here = Path(args.testset).resolve()
        pool = [
            q for q in load_pool() if (ROOT / "eval" / "testset" / q["_file"]).resolve() != here
        ]
        rows = review_rows(questions, report, read_chunks(args.chunks), args.config, ids, pool)
        path = write_csv(rows, args.out)
        attention = sum(r["needs_attention"] == "yes" for r in rows)
        print(f"wrote {len(rows)} rows ({attention} need attention) to {path}")
        return 0
    result = apply_verdicts(questions, read_csv(args.csv_path))
    save_questions(questions, args.testset)
    print(", ".join(f"{k}: {len(v)}" for k, v in result.items()))
    for verdict in ("fix", "drop", "missing", "unknown"):
        for row in result[verdict]:
            print(f"- {verdict} {row['id']}: {row.get('note', '').strip()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
