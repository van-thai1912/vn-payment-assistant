"""Retrieval evaluation: quality and latency of each retrieval config on the test set.

Usage:
    uv run python -m eval.retrieval                          # every config, local indexes
    uv run python -m eval.retrieval --limit 3 --configs dense,bm25_syllable

Loads bge-m3 and the reranker. That is slow on this laptop's CPU, so the Kaggle job
(eval/kaggle_job.py) is the usual way to run it.

Output: eval/reports/retrieval_{timestamp}.json, plus the printed tables. The report holds:
- the config, git commit and timestamp;
- each question's gold ranks (top 10 and among every candidate) and its top 10, as chunk ids and
  scores only;
- metric tables, overall, by question type and by document (the slug of the first gold item);
- latency p50/p95 for each stage;
- the analysis (eval/stats.py): paired bootstrap intervals, the refusal calibration and the
  misses of the best config.

Configs (k = 10, each question in its own mode):
- dense; bm25_syllable (syllables plus syllable bigrams);
- hybrid: dense + the syllable BM25, fused by RRF;
- hybrid_noaccent: hybrid, plus the accent-free BM25 for queries typed without diacritics (no
  reranker);
- hybrid_rerank: hybrid, then the cross-encoder;
- hybrid_rerank_noaccent: hybrid_rerank, plus the accent-free BM25 for queries typed without
  diacritics.

Then, for the best of those (Recall@5, then MRR@10, then nDCG@10, then the later config):
- best@fixed: the fixed-size baseline index;
- best@current and best@all: every question forced into one mode.

And for the best config that uses the reranker (the best one, unless a config without it wins):
- best@top20, best@top10: rerank only the first 20 or 10 fused candidates;
- best@top10_len512: the same with the reranker's max_length at 512 tokens;
- best@accented_oracle: no_diacritics questions asked in their accented form (the upper bound
  of a diacritics-restoring step); the refusal calibration uses this run.

Out-of-scope questions have no gold. They stay out of the metrics and are listed with their top
scores, for calibrating a refusal threshold later. Tool-only calculation questions (installments,
savings: no provision covers them, so no gold) stay out of the metrics too and are listed apart.

The held-out test set v3 is refused (load_questions) unless --end-of-phase is passed, and then
only as a full run (no --limit); the report records end_of_phase: true.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from llama_index.core.schema import QueryBundle

from eval.metrics import (
    HIT_KS,
    RECALL_KS,
    TOP_N,
    gold_form,
    gold_ranks,
    mean_metrics,
    percentile,
    question_metrics,
)
from eval.reference_calc import RESULT_FIELDS, validate_args
from eval.stats import (
    RESAMPLES,
    SEED,
    THRESHOLDS,
    calibration_table,
    misses,
    paired_bootstrap,
    recommend_threshold,
)
from ingestion.metadata import METADATA_PATH, load_metadata
from retrieval.embedder import Embedder
from retrieval.hybrid import CANDIDATES, INDEX_ROOT, MODES, RRF_K, HybridRetriever, RetrievalIndex
from retrieval.reranker import Reranker
from retrieval.runtime import (
    ROOT,
    device_report,
    git_info,
    memory_mb,
    now_vn,
    package_versions,
)
from retrieval.text_norm import has_diacritics, nfc

TESTSET_PATH = ROOT / "eval" / "testset" / "questions.jsonl"
# Test set v2 (Task 7): held out then, run once per config; part of the development set since
# Task 8.
TESTSET_V2_PATH = ROOT / "eval" / "testset" / "questions_v2.jsonl"
# Task 8: p2, development questions for what phase 2 tunes; v3, held out until the end-of-phase
# evaluation (CLAUDE.md, Test sets).
TESTSET_P2_PATH = ROOT / "eval" / "testset" / "questions_p2.jsonl"
TESTSET_V3_PATH = ROOT / "eval" / "testset" / "questions_v3.jsonl"
DEV_TESTSETS = (TESTSET_PATH, TESTSET_V2_PATH, TESTSET_P2_PATH)
HELD_OUT_SOURCE = "drafted-v3"
# v3's sha256, frozen on 2026-12-16 after the review; CLAUDE.md gives the same value
# (tests/test_held_out.py checks that the file, this constant and CLAUDE.md agree).
TESTSET_V3_SHA256: str | None = "e4495d27e991aa1cab3274909d4d88c9e4af1837bda4c934c14b2edf764513d6"
REPORTS_DIR = ROOT / "eval" / "reports"
QUESTION_TYPES = (
    "lookup",
    "multi_hop",
    "temporal",
    "calculation",
    "out_of_scope",
    "false_premise",
    "no_diacritics",
    "partial",
)
QUESTION_FIELDS = ("id", "question", "type", "mode", "gold", "gold_answer", "verified", "source")
# Optional: question_accented (required for no_diacritics: the same question with diacritics, the
# upper bound of a diacritics-restoring step), needs_attention and attention_note (review flags),
# and "evidence" on a gold item (a phrase copied from the unit's text, where the answer is).
# Task 8 adds:
# - expected_tool, expected_args, expected_result: required on a calculation question, allowed on
#   a no_diacritics one (docs/tools.md; the result comes from eval.reference_calc);
# - focus: required on p2 questions, and only there;
# - oos_probes: phrases grepped accent-free over the chunk texts, required on the out_of_scope
#   questions of p2 and v3 (a review aid, not proof).
SOURCES = ("seed", "drafted", "drafted-v2", "drafted-p2", HELD_OUT_SOURCE)
FOCUSES = ("calculation", "gate", "false_premise", "multi_hop", "temporal", "lookup")
CALCULATION_FIELDS = ("expected_tool", "expected_args", "expected_result")
TOOL_ONLY = ("calc_installment", "calc_savings_interest")  # no provision covers them: no gold
PROBED_SOURCES = ("drafted-p2", HELD_OUT_SOURCE)
STAGES = ("embed", "dense", "bm25", "fusion", "rerank", "total")
WARMUP_TEXT = "khởi động mô hình"

_OFF = {"use_reranker": False, "accent_insensitive": False}
BASE_CONFIGS: dict[str, dict[str, Any]] = {
    "dense": {"use_dense": True, "use_bm25": False, **_OFF},
    "bm25_syllable": {"use_dense": False, "use_bm25": True, "bm25_tokenizer": "syllable", **_OFF},
    "hybrid": {"use_dense": True, "use_bm25": True, **_OFF},
    "hybrid_noaccent": {
        "use_dense": True,
        "use_bm25": True,
        "use_reranker": False,
        "accent_insensitive": True,
    },
    "hybrid_rerank": {
        "use_dense": True,
        "use_bm25": True,
        "use_reranker": True,
        "accent_insensitive": False,
    },
    "hybrid_rerank_noaccent": {
        "use_dense": True,
        "use_bm25": True,
        "use_reranker": True,
        "accent_insensitive": True,
    },
}
HYBRID_CONFIGS = ("hybrid", "hybrid_noaccent", "hybrid_rerank", "hybrid_rerank_noaccent")
BM25_TOKENIZER = "syllable"  # syllables plus bigrams; pyvi was tested and dropped (test set v1)
ABLATIONS = ("best@fixed", "best@current", "best@all")
BUDGETS: dict[str, dict[str, Any]] = {
    "best@top20": {"rerank_top": 20},
    "best@top10": {"rerank_top": 10},
    "best@top10_len512": {"rerank_top": 10, "rerank_max_length": 512},
}
ORACLE = "best@accented_oracle"
EXTRAS = (*BUDGETS, ORACLE)
MISS_K = 5
SELECTION_RULES = {
    "best_config": "highest Recall@5 of the base configs; ties: MRR@10, nDCG@10, then the later"
    " (fuller) config",
    "best_rerank_config": "the same rule over the base configs that use the reranker; the rerank"
    " budgets, the accented oracle and the calibration run on it",
    "calibration_threshold": "fewest in-scope questions refused plus out-of-scope questions"
    " accepted; ties to the lower threshold; picked on the same questions it is scored on",
}


# --- test set ---------------------------------------------------------------------------------


def validate_question(q: Any) -> list[str]:
    """Problems with one test question (an empty list means it is valid)."""
    if not isinstance(q, dict):
        return ["not an object"]
    label = q.get("id", "?")
    errors = [f"{label}: missing '{f}'" for f in QUESTION_FIELDS if f not in q]
    if errors:
        return errors
    if q["type"] not in QUESTION_TYPES:
        errors.append(f"{label}: type {q['type']!r} not in {QUESTION_TYPES}")
    if q["mode"] not in MODES:
        errors.append(f"{label}: mode {q['mode']!r} not in {MODES}")
    if not isinstance(q["question"], str) or not q["question"].strip():
        errors.append(f"{label}: empty question")
    if not isinstance(q["verified"], bool):
        errors.append(f"{label}: verified must be true or false")
    if q["source"] not in SOURCES:
        errors.append(f"{label}: source {q['source']!r} not in {SOURCES}")
    if not isinstance(q["gold_answer"], str) or not q["gold_answer"].strip():
        errors.append(f"{label}: empty gold_answer")
    errors += _accent_errors(q, label)
    errors += _calculation_errors(q, label)
    errors += _task8_field_errors(q, label)
    needs = q.get("needs_attention", False)
    if not isinstance(needs, bool):
        errors.append(f"{label}: needs_attention must be true or false")
    note = q.get("attention_note")
    if note is not None and not isinstance(note, str):
        errors.append(f"{label}: attention_note must be text")
    if needs is True and not (isinstance(note, str) and note.strip()):
        errors.append(f"{label}: needs_attention needs an attention_note")
    if not isinstance(q["gold"], list):
        return [*errors, f"{label}: gold must be a list"]
    for item in q["gold"]:
        if not isinstance(item, dict) or not isinstance(item.get("slug"), str):
            errors.append(f"{label}: gold item without a slug: {item!r}")
            continue
        evidence = item.get("evidence")
        if evidence is not None and not (isinstance(evidence, str) and evidence.strip()):
            errors.append(f"{label}: evidence must be a non-empty string: {item!r}")
        form = gold_form(item)
        if form == "article" and not isinstance(item.get("article"), str):
            errors.append(f"{label}: article gold needs 'article' as a string: {item!r}")
        if (
            form == "article"
            and item.get("clause") is not None
            and not isinstance(item["clause"], str)
        ):
            errors.append(f"{label}: clause must be a string or null: {item!r}")
    if q["type"] == "out_of_scope" and q["gold"]:
        errors.append(f"{label}: an out_of_scope question has no gold")
    tool_only = q.get("expected_tool") in TOOL_ONLY
    if q["type"] != "out_of_scope" and not q["gold"] and not tool_only:
        errors.append(f"{label}: needs at least one gold item")
    return errors


def _calculation_errors(q: dict[str, Any], label: str) -> list[str]:
    present = [f for f in CALCULATION_FIELDS if f in q]
    if not present:
        if q["type"] == "calculation":
            return [f"{label}: a calculation question needs {', '.join(CALCULATION_FIELDS)}"]
        return []
    if q["type"] not in ("calculation", "no_diacritics"):
        return [f"{label}: only calculation and no_diacritics questions carry {present}"]
    missing = [f for f in CALCULATION_FIELDS if f not in q]
    if missing:
        return [f"{label}: missing {', '.join(missing)}"]
    tool = q["expected_tool"]
    errors = [f"{label}: {problem}" for problem in validate_args(tool, q["expected_args"])]
    result = q["expected_result"]
    if not errors and (not isinstance(result, dict) or set(result) != set(RESULT_FIELDS[tool])):
        errors.append(f"{label}: expected_result must hold {', '.join(RESULT_FIELDS[tool])}")
    if tool == "check_limit" and isinstance(q["gold"], list) and not q["gold"]:
        errors.append(f"{label}: a check_limit question needs gold (Điều 26)")
    return errors


def _task8_field_errors(q: dict[str, Any], label: str) -> list[str]:
    errors = []
    if q["source"] == "drafted-p2" and q.get("focus") not in FOCUSES:
        errors.append(f"{label}: a p2 question needs a focus in {FOCUSES}")
    if q["source"] != "drafted-p2" and "focus" in q:
        errors.append(f"{label}: only p2 questions have a focus")
    probes = q.get("oos_probes")
    if probes is not None:
        good = isinstance(probes, list) and probes
        good = good and all(isinstance(p, str) and p.strip() for p in probes)
        if q["type"] != "out_of_scope":
            errors.append(f"{label}: only out_of_scope questions have oos_probes")
        elif not good:
            errors.append(f"{label}: oos_probes must be a non-empty list of phrases")
    elif q["type"] == "out_of_scope" and q["source"] in PROBED_SOURCES:
        errors.append(f"{label}: an out_of_scope question of p2 or v3 needs oos_probes")
    return errors


def _accent_errors(q: dict[str, Any], label: str) -> list[str]:
    accented = q.get("question_accented")
    if q["type"] != "no_diacritics":
        return [] if accented is None else [f"{label}: only no_diacritics has question_accented"]
    errors = []
    if isinstance(q["question"], str) and has_diacritics(q["question"]):
        errors.append(f"{label}: a no_diacritics question must be typed without diacritics")
    if not (isinstance(accented, str) and accented.strip() and has_diacritics(accented)):
        errors.append(f"{label}: no_diacritics needs question_accented, with diacritics")
    return errors


# --- the held-out test set v3 ----------------------------------------------------------------


class HeldOutError(ValueError):
    """A test set file holds questions of the held-out test set v3."""


def question_key(text: str) -> str:
    """A question's text for exact matching: NFC, lowercase, whitespace collapsed, no end mark."""
    return " ".join(nfc(text).lower().split()).strip(" ?.!")


_V3_TEXTS: dict[tuple[str, float], frozenset[str]] = {}


def held_out_texts(path: Path | None = None) -> frozenset[str]:
    """The question texts (and accented forms) of the canonical v3 file, as question_key gives
    them; empty when the file is missing. Read directly, not through load_questions."""
    path = Path(path or TESTSET_V3_PATH)
    if not path.exists():
        return frozenset()
    key = (str(path), path.stat().st_mtime)
    if key not in _V3_TEXTS:
        texts = set()
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                q = json.loads(line)
                for name in ("question", "question_accented"):
                    if isinstance(q.get(name), str):
                        texts.add(question_key(q[name]))
        _V3_TEXTS[key] = frozenset(texts)
    return _V3_TEXTS[key]


def held_out_ids(
    questions: list[dict[str, Any]], raw: bytes | None = None, canonical: Path | None = None
) -> list[str]:
    """Ids of the questions that belong to v3, recognised by content, not by file name: the
    source tag "drafted-v3", the text of a v3 question, or (for a whole file) v3's frozen sha256.
    So a renamed copy, or a file that merges v3 with other questions, is caught too."""
    if (
        raw is not None
        and TESTSET_V3_SHA256
        and hashlib.sha256(raw).hexdigest() == TESTSET_V3_SHA256
    ):
        return [str(q.get("id")) for q in questions]
    texts = held_out_texts(canonical or TESTSET_V3_PATH)
    held = []
    for q in questions:
        forms = [q.get(name) for name in ("question", "question_accented")]
        by_text = any(isinstance(f, str) and question_key(f) in texts for f in forms)
        if q.get("source") == HELD_OUT_SOURCE or by_text:
            held.append(str(q.get("id")))
    return held


def held_out_message(path: Path, ids: list[str]) -> str:
    shown = ", ".join(ids[:5]) + (f" and {len(ids) - 5} more" if len(ids) > 5 else "")
    return (
        f"{Path(path).name} holds {len(ids)} question(s) of the held-out test set v3 ({shown})."
        " Nothing runs on v3 before the end-of-phase evaluation (CLAUDE.md, Test sets); that"
        " evaluation passes --end-of-phase."
    )


END_OF_PHASE_HELP = (
    "the end-of-phase evaluation: allow the held-out test set v3, as a full run only (no dry run,"
    " no --limit); the report records end_of_phase: true"
)


def add_end_of_phase(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--end-of-phase", action="store_true", help=END_OF_PHASE_HELP)


def load_for_run(
    path: Path, *, end_of_phase: bool, full_run: bool
) -> tuple[list[dict[str, Any]], bool]:
    """A test set for a command that runs a system on it, and whether it holds v3 questions.
    v3 needs --end-of-phase, and then a full run; otherwise the command stops here."""
    try:
        questions = load_questions(path, allow_held_out=end_of_phase)
    except HeldOutError as exc:
        raise SystemExit(str(exc)) from exc
    held = bool(held_out_ids(questions, Path(path).read_bytes()))
    if held and not full_run:
        raise SystemExit(
            f"{Path(path).name}: the held-out test set v3 runs only as a full run at the"
            " end-of-phase evaluation (no dry run, no --limit)"
        )
    return questions, held


DEV_HELP = "the development set: v1 + v2 + p2 (Task 9), instead of --testset"


def add_testset_args(parser: argparse.ArgumentParser, default: Path | None = None) -> None:
    """--testset (one or more files) and --dev (the development set, v1 + v2 + p2)."""
    shown = default.name if default is not None else "questions.jsonl"
    parser.add_argument(
        "--testset", type=Path, nargs="+", default=None, help=f"test set file(s); default {shown}"
    )
    parser.add_argument("--dev", action="store_true", help=DEV_HELP)


def testset_paths(args: argparse.Namespace, default: Path = TESTSET_PATH) -> list[Path]:
    if getattr(args, "dev", False):
        if args.testset:
            raise SystemExit("give --dev or --testset, not both")
        return list(DEV_TESTSETS)
    return list(args.testset) if args.testset else [default]


def load_testsets(
    paths: Sequence[Path], *, end_of_phase: bool, full_run: bool
) -> tuple[list[dict[str, Any]], bool, list[dict[str, Any]]]:
    """Several test sets as one list, in file order: the questions (ids must be unique across the
    files), whether any holds held-out v3 questions (load_for_run checks each file), and each
    file's name, sha256 and size."""
    questions: list[dict[str, Any]] = []
    held = False
    files = []
    for path in paths:
        found, held_here = load_for_run(path, end_of_phase=end_of_phase, full_run=full_run)
        held = held or held_here
        files.append(
            {
                "path": Path(path).name,
                "sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest(),
                "questions": len(found),
            }
        )
        questions += found
    ids = [q["id"] for q in questions]
    duplicates = sorted({i for i in ids if ids.count(i) > 1})
    if duplicates:
        raise SystemExit(f"question ids repeat across the test sets: {duplicates[:5]}")
    return questions, held, files


def testset_record(files: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """The report's testset field: one file as before ({path, sha256, questions}); several as
    {path: names joined by '+', sha256 of the files' hashes, questions, files}."""
    if len(files) == 1:
        return dict(files[0])
    joined = "".join(f["sha256"] for f in files)
    return {
        "path": "+".join(f["path"] for f in files),
        "sha256": hashlib.sha256(joined.encode("ascii")).hexdigest(),
        "questions": sum(f["questions"] for f in files),
        "files": list(files),
    }


def load_questions(
    path: Path = TESTSET_PATH, *, allow_held_out: bool = False
) -> list[dict[str, Any]]:
    """The questions of a test set file, validated. A file that holds a question of the held-out
    set v3 (by content, whatever its name) raises HeldOutError unless allow_held_out: only the
    end-of-phase evaluation (--end-of-phase) and the data checks (eval.testset_check,
    eval.review coverage | csv | apply | oos) pass it."""
    raw = Path(path).read_bytes()
    questions = [json.loads(line) for line in raw.decode("utf-8").splitlines() if line.strip()]
    if not allow_held_out:
        held = held_out_ids(questions, raw)
        if held:
            raise HeldOutError(held_out_message(Path(path), held))
    errors = [e for q in questions for e in validate_question(q)]
    ids = [q.get("id") for q in questions]
    errors += [f"duplicate id {i}" for i in sorted({i for i in ids if ids.count(i) > 1})]
    if errors:
        raise ValueError("invalid test set:\n" + "\n".join(errors))
    return questions


# --- one config -------------------------------------------------------------------------------


@dataclass
class EvalConfig:
    name: str
    index: str
    params: dict[str, Any]
    mode_policy: str = "per-question"  # or force "current" / "all"
    notes: list[str] = field(default_factory=list)
    accented: bool = False  # no_diacritics questions asked in their accented form


def query_form(q: dict[str, Any], accented: bool) -> tuple[str, str]:
    """(vector key, text) of the question as a config asks it."""
    if accented and q["type"] == "no_diacritics" and q.get("question_accented"):
        return f"{q['id']}@accented", q["question_accented"]
    return q["id"], q["question"]


def run_config(
    config: EvalConfig,
    questions: list[dict[str, Any]],
    indexes: dict[str, RetrievalIndex],
    embedder: Embedder | None,
    reranker: Reranker | None,
    query_vectors: dict[str, list[float]],
    embed_ms: dict[str, float],
) -> dict[str, Any]:
    index = indexes[config.index]
    records = []
    for q in questions:
        mode = q["mode"] if config.mode_policy == "per-question" else config.mode_policy
        retriever = HybridRetriever(
            index, embedder, reranker, mode=mode, k=TOP_N, candidates=CANDIDATES, **config.params
        )
        dense = config.params["use_dense"]
        key, text = query_form(q, config.accented)
        bundle = QueryBundle(query_str=text, embedding=query_vectors[key] if dense else None)
        nodes = retriever.retrieve(bundle)
        trace = retriever.last_trace
        assert trace is not None
        timings = dict(trace.timings_ms)
        if dense:
            timings["embed"] = embed_ms[key]
        timings["total"] = sum(timings.values())
        metas = [{**n.node.metadata, "text": n.node.text} for n in nodes]
        ranks = gold_ranks(metas, q["gold"]) if q["gold"] else []
        everything = [index.nodes[chunk_id] for chunk_id, _ in trace.ordered]
        full = [{**node.metadata, "text": node.text} for node in everything]
        ranks_full = gold_ranks(full, q["gold"], k=len(full)) if q["gold"] else []
        record = {
            "id": q["id"],
            "type": q["type"],
            "mode": mode,
            "gold_ranks": ranks,
            "gold_ranks_full": ranks_full,
            "candidates": len(full),
            "top": [
                {"chunk_id": n.node.node_id, "score": round(float(n.score or 0.0), 4)}
                for n in nodes
            ],
            "top_rerank_score": round(trace.reranked[0][1], 4) if trace.reranked else None,
            "bm25_index": trace.bm25_index,
            "rerank_pairs": trace.rerank_pairs,
            "latency_ms": {stage: round(v, 2) for stage, v in timings.items()},
        }
        if key != q["id"]:
            record["query_form"] = "accented"
        records.append(record)
    return summarize(config, records, questions)


def summarize(
    config: EvalConfig, records: list[dict[str, Any]], questions: list[dict[str, Any]]
) -> dict[str, Any]:
    texts = {q["id"]: q["question"] for q in questions}
    with_gold = {q["id"] for q in questions if q["gold"]}
    scored = [r for r in records if r["id"] in with_gold]
    rows = {r["id"]: question_metrics(r["gold_ranks"]) for r in scored}
    by_type: dict[str, dict[str, Any]] = {}
    for qtype in QUESTION_TYPES:
        ids = [r["id"] for r in scored if r["type"] == qtype]
        if ids:
            by_type[qtype] = {"questions": len(ids), **mean_metrics([rows[i] for i in ids])}
    first_slug = {q["id"]: q["gold"][0]["slug"] for q in questions if q["gold"]}
    by_doc: dict[str, dict[str, Any]] = {}
    for slug in sorted({first_slug[r["id"]] for r in scored}):
        ids = [r["id"] for r in scored if first_slug[r["id"]] == slug]
        by_doc[slug] = {"questions": len(ids), **mean_metrics([rows[i] for i in ids])}
    latency = {}
    for stage in STAGES:
        values = [r["latency_ms"][stage] for r in records if stage in r["latency_ms"]]
        if values:
            latency[stage] = {"p50": percentile(values, 50), "p95": percentile(values, 95)}
    pairs = [r["rerank_pairs"] for r in records if r["rerank_pairs"]]
    out_of_scope = [
        {
            "id": r["id"],
            "question": texts[r["id"]],
            "top_chunk": r["top"][0]["chunk_id"] if r["top"] else None,
            "top_score": r["top"][0]["score"] if r["top"] else None,
            "top_rerank_score": r["top_rerank_score"],
        }
        for r in records
        if r["type"] == "out_of_scope"
    ]
    no_gold = [
        {
            "id": r["id"],
            "type": r["type"],
            "top_chunk": r["top"][0]["chunk_id"] if r["top"] else None,
            "top_score": r["top"][0]["score"] if r["top"] else None,
            "top_rerank_score": r["top_rerank_score"],
        }
        for r in records
        if r["type"] != "out_of_scope" and r["id"] not in with_gold
    ]
    calibration = None
    in_scope_top = [r["top_rerank_score"] for r in scored if r["top_rerank_score"] is not None]
    if in_scope_top:
        oos_top = [o["top_rerank_score"] for o in out_of_scope if o["top_rerank_score"] is not None]
        calibration = {
            "in_scope_top1": {
                "min": min(in_scope_top),
                "p10": percentile(in_scope_top, 10),
                "p50": percentile(in_scope_top, 50),
            },
            "out_of_scope_top1_max": max(oos_top) if oos_top else None,
        }
    return {
        "name": config.name,
        "index": config.index,
        "mode_policy": config.mode_policy,
        "params": config.params,
        "notes": config.notes,
        "questions_scored": len(scored),
        "metrics": mean_metrics(list(rows.values())),
        "by_type": by_type,
        "by_doc": by_doc,
        "latency_ms": latency,
        "rerank_pairs": (
            {"mean": round(sum(pairs) / len(pairs), 1), "max": max(pairs)} if pairs else None
        ),
        "out_of_scope": out_of_scope,
        "no_gold": no_gold,
        "rerank_calibration": calibration,
        "questions": records,
    }


# --- selection --------------------------------------------------------------------------------


def _key(result: dict[str, Any]) -> tuple[float, float, float]:
    m = result["metrics"]
    return (m.get("recall@5", 0.0), m.get("mrr@10", 0.0), m.get("ndcg@10", 0.0))


def pick_best(results: dict[str, dict[str, Any]], rerank_only: bool = False) -> str | None:
    names = [
        n
        for n in BASE_CONFIGS
        if n in results and (BASE_CONFIGS[n]["use_reranker"] or not rerank_only)
    ]
    if not names:
        return None
    return max(names, key=lambda n: (*_key(results[n]), names.index(n)))


# --- analysis ---------------------------------------------------------------------------------


def per_question(result: dict[str, Any], metric: str) -> dict[str, float]:
    """One config's per-question value of a metric, for the questions with gold (a question with
    gold has one rank per gold item; out-of-scope and tool-only questions have none)."""
    return {
        r["id"]: question_metrics(r["gold_ranks"])[metric]
        for r in result["questions"]
        if r["gold_ranks"]
    }


def comparisons(
    results: dict[str, dict[str, Any]], best: str | None, best_rerank: str | None
) -> list[tuple[str, str, str]]:
    """(label, A, B) pairs for the bootstrap, A − B."""
    pairs = []
    if best is not None:
        pairs.append(("structured vs fixed", best, f"{best}@fixed"))
        with_reranker = best if BASE_CONFIGS[best]["use_reranker"] else best_rerank
        if with_reranker is not None:
            pairs.append(("reranker gain", with_reranker, "hybrid_noaccent"))
    pairs.append(
        ("accent-aware vs accent-free BM25, reranked", "hybrid_rerank", "hybrid_rerank_noaccent")
    )
    return [(label, a, b) for label, a, b in pairs if a in results and b in results and a != b]


def analyze(
    results: dict[str, dict[str, Any]],
    questions: list[dict[str, Any]],
    best: str | None,
    best_rerank: str | None,
) -> dict[str, Any]:
    """Bootstrap intervals, refusal calibration and the misses of the best config."""
    bootstrap = []
    for label, a, b in comparisons(results, best, best_rerank):
        for metric in ("recall@5", "mrr@10"):
            va, vb = per_question(results[a], metric), per_question(results[b], metric)
            ids = [i for i in va if i in vb]
            values = paired_bootstrap([va[i] for i in ids], [vb[i] for i in ids])
            bootstrap.append({"comparison": label, "a": a, "b": b, "metric": metric, **values})

    calibration = None
    oracle = f"{best_rerank}@accented_oracle" if best_rerank else None
    if oracle in results:
        records = results[oracle]["questions"]
        inside = [r for r in records if r["gold_ranks"] and r["top_rerank_score"] is not None]
        outside = [
            r for r in records if r["type"] == "out_of_scope" and r["top_rerank_score"] is not None
        ]
        scores = [r["top_rerank_score"] for r in inside]
        table = calibration_table(scores, [r["top_rerank_score"] for r in outside], THRESHOLDS)
        chosen = recommend_threshold(table)
        plain = [
            r["top_rerank_score"]
            for r in results[best_rerank]["questions"]
            if r["gold_ranks"] and r["top_rerank_score"] is not None
        ]
        calibration = {
            "config": oracle,
            "in_scope": {
                "n": len(scores),
                "min": min(scores) if scores else None,
                "p10": percentile(scores, 10),
                "p50": percentile(scores, 50),
            },
            "out_of_scope": [
                {
                    "id": r["id"],
                    "top_chunk": r["top"][0]["chunk_id"] if r["top"] else None,
                    "top_rerank_score": r["top_rerank_score"],
                }
                for r in outside
            ],
            "table": table,
            "recommended": chosen,
            "rule": SELECTION_RULES["calibration_threshold"],
            "without_oracle": {
                "config": best_rerank,
                "in_scope_refused": sum(1 for s in plain if s < chosen["threshold"]),
                "in_scope": len(plain),
            },
        }

    missed = None
    if best in results:
        gold = {q["id"]: q["gold"] for q in questions}
        scored = [r for r in results[best]["questions"] if r["gold_ranks"]]
        items = []
        for miss in misses(scored, MISS_K):
            item = gold[miss["id"]][miss["gold_index"]]
            unit = {k: v for k, v in item.items() if k != "evidence"}
            items.append({**miss, "gold": unit})
        missed = {"config": best, "k": MISS_K, "items": items}
    return {"bootstrap": bootstrap, "calibration": calibration, "misses": missed}


# --- the whole run ----------------------------------------------------------------------------


def embed_questions(
    questions: list[dict[str, Any]], embedder: Embedder, warmup: bool = True
) -> tuple[dict[str, list[float]], dict[str, float]]:
    """Each question's vector (and its accented form's, under "{id}@accented"), and the time a
    single-query encode took (ms)."""
    embedder.load()
    if warmup:
        embedder.encode([WARMUP_TEXT], use_cache=False)
    forms = [query_form(q, False) for q in questions]
    forms += [query_form(q, True) for q in questions if query_form(q, True)[0] != q["id"]]
    vectors, timings = {}, {}
    for key, text in forms:
        start = time.perf_counter()
        vector = embedder.encode([nfc(text)], use_cache=False)[0]
        timings[key] = (time.perf_counter() - start) * 1000.0
        vectors[key] = [float(x) for x in vector]
    return vectors, timings


def run_eval(
    questions: list[dict[str, Any]],
    indexes: dict[str, RetrievalIndex],
    embedder: Embedder,
    reranker: Reranker,
    *,
    configs: list[str] | None = None,
    git: dict[str, Any] | None = None,
    testset_path: Path | None = None,
    warmup: bool = True,
    log: Any = print,
) -> dict[str, Any]:
    started = now_vn()
    wanted = configs or [*BASE_CONFIGS, *ABLATIONS, *EXTRAS]
    structured = indexes["structured"]
    skipped: list[dict[str, str]] = []

    vectors, embed_ms = embed_questions(questions, embedder, warmup)
    log(f"embedded {len(questions)} questions on {embedder.device}")
    if warmup and any(BASE_CONFIGS[n]["use_reranker"] for n in wanted if n in BASE_CONFIGS):
        reranker.load()
        reranker.score(WARMUP_TEXT, [WARMUP_TEXT])

    results: dict[str, dict[str, Any]] = {}
    for name, params in BASE_CONFIGS.items():
        if name not in wanted:
            continue
        params = dict(params)
        if name in HYBRID_CONFIGS:
            params["bm25_tokenizer"] = BM25_TOKENIZER
        needed = params.get("bm25_tokenizer") if params["use_bm25"] else None
        if needed and needed not in structured.bm25:
            skipped.append({"config": name, "reason": f"no {needed} BM25 index"})
            continue
        config = EvalConfig(name, "structured", params)
        results[name] = run_config(
            config, questions, indexes, embedder, reranker, vectors, embed_ms
        )
        log(f"{name}: {results[name]['metrics']}")

    best = pick_best(results)
    best_rerank = pick_best(results, rerank_only=True)
    plans: dict[str, EvalConfig] = {}
    if best is not None:
        params = results[best]["params"]
        plans = {
            "best@fixed": EvalConfig(f"{best}@fixed", "fixed", params),
            "best@current": EvalConfig(f"{best}@current", "structured", params, "current"),
            "best@all": EvalConfig(f"{best}@all", "structured", params, "all"),
        }
    if best_rerank is not None:
        params = results[best_rerank]["params"]
        for key, budget in BUDGETS.items():
            suffix = key.split("@", 1)[1]
            plans[key] = EvalConfig(f"{best_rerank}@{suffix}", "structured", {**params, **budget})
        plans[ORACLE] = EvalConfig(
            f"{best_rerank}@accented_oracle", "structured", params, accented=True
        )
    for key in [*ABLATIONS, *EXTRAS]:
        if key in wanted and key not in plans:
            skipped.append({"config": key, "reason": "no base config to build it on"})
    if plans:
        for key, plan in plans.items():
            if key not in wanted:
                continue
            if plan.index not in indexes:
                skipped.append({"config": plan.name, "reason": f"no {plan.index} index"})
                continue
            results[plan.name] = run_config(
                plan, questions, indexes, embedder, reranker, vectors, embed_ms
            )
            log(f"{plan.name}: {results[plan.name]['metrics']}")

    testset = {"questions": len(questions)}
    if testset_path is not None:
        testset["path"] = Path(testset_path).name
        testset["sha256"] = hashlib.sha256(Path(testset_path).read_bytes()).hexdigest()
    testset["by_type"] = {t: sum(q["type"] == t for q in questions) for t in QUESTION_TYPES}
    return {
        "experiment": "retrieval",
        "timestamp": started.isoformat(timespec="seconds"),
        "finished": now_vn().isoformat(timespec="seconds"),
        "git": git or git_info(),
        "testset": testset,
        "settings": {
            "top_n": TOP_N,
            "candidates": CANDIDATES,
            "rrf_k": RRF_K,
            "embedding_model": embedder.model_name,
            "embedding_max_seq_length": embedder.max_seq_length,
            "embedding_batch_size": embedder.batch_size,
            "reranker_model": reranker.model_name,
            "reranker_max_length": reranker.max_length,
            "reranker_batch_size": reranker.batch_size,
            "warmup": warmup,
            "bootstrap": {"resamples": RESAMPLES, "seed": SEED},
            "calibration_thresholds": list(THRESHOLDS),
            "miss_k": MISS_K,
        },
        "environment": {
            "device": device_report(embedder.device),
            "versions": package_versions(),
            "memory": memory_mb(),
            "model_load_seconds": {
                "embedder": round(embedder.load_seconds or 0.0, 2),
                "reranker": round(reranker.load_seconds or 0.0, 2) if reranker.loaded else None,
            },
            "model_revisions": {
                "embedder": embedder.revision(),
                "reranker": reranker.revision() if reranker.loaded else None,
            },
        },
        "indexes": {name: index_summary(index) for name, index in indexes.items()},
        "selection": {
            "best_config": best,
            "best_rerank_config": best_rerank,
            "rules": SELECTION_RULES,
        },
        "skipped": skipped,
        "analysis": analyze(results, questions, best, best_rerank),
        "configs": list(results.values()),
    }


def index_summary(index: RetrievalIndex) -> dict[str, Any]:
    m = index.manifest
    return {
        "name": index.name,
        "built_at": m.get("built_at"),
        "chunks": {k: m["chunks"].get(k) for k in ("file", "sha256", "count")},
        "embedding": {
            k: m["embedding"].get(k)
            for k in ("model", "revision", "device", "encoded", "cache_hits", "encode_seconds")
        },
        "bm25": sorted(index.bm25),
        "superseded": sorted(index.superseded),
    }


# --- output -----------------------------------------------------------------------------------


def dump_report(report: dict[str, Any]) -> str:
    """Indented JSON with each question record on one line (small, readable diffs)."""
    blobs: list[str] = []

    def strip(obj: Any) -> Any:
        if isinstance(obj, dict):
            return {
                k: _hold(v) if k == "questions" and isinstance(v, list) else strip(v)
                for k, v in obj.items()
            }
        if isinstance(obj, list):
            return [strip(v) for v in obj]
        return obj

    def _hold(records: list[Any]) -> list[str]:
        out = []
        for record in records:
            blobs.append(json.dumps(record, ensure_ascii=False))
            out.append(f"@@record-{len(blobs) - 1}@@")
        return out

    text = json.dumps(strip(report), ensure_ascii=False, indent=2)
    for i, blob in enumerate(blobs):
        text = text.replace(f'"@@record-{i}@@"', blob, 1)
    return text + "\n"


def write_report(report: dict[str, Any], reports_dir: Path = REPORTS_DIR) -> Path:
    reports_dir.mkdir(parents=True, exist_ok=True)
    moment = report["timestamp"].replace("-", "").replace(":", "").replace("T", "-")[:15]
    path = reports_dir / f"retrieval_{moment}.json"
    path.write_text(dump_report(report), encoding="utf-8", newline="\n")
    return path


def _ms(value: float | None) -> str:
    return "-" if value is None else f"{value:,.0f}"


def format_tables(report: dict[str, Any]) -> str:
    lines = []
    hits = " ".join(f"H@{k:<2}" for k in HIT_KS)
    recalls = " ".join(f"R@{k:<2}" for k in RECALL_KS)
    header = (
        f"{'config':<34} {'index':<10} {'mode':<12} {'n':>2} {hits} {recalls}"
        f"  MRR  nDCG | total p50/p95 ms | rerank p50 ms (pairs)"
    )
    lines += [header, "-" * len(header)]
    for c in report["configs"]:
        m = c["metrics"]
        cells = " ".join(f"{m.get(f'hit@{k}', 0):4.2f}" for k in HIT_KS)
        cells += " " + " ".join(f"{m.get(f'recall@{k}', 0):4.2f}" for k in RECALL_KS)
        total = c["latency_ms"].get("total", {})
        rerank = c["latency_ms"].get("rerank", {})
        pairs = c["rerank_pairs"]["mean"] if c["rerank_pairs"] else "-"
        lines.append(
            f"{c['name']:<34} {c['index']:<10} {c['mode_policy']:<12} {c['questions_scored']:>2}"
            f" {cells} {m.get('mrr@10', 0):4.2f} {m.get('ndcg@10', 0):5.2f} |"
            f" {_ms(total.get('p50')):>7} / {_ms(total.get('p95')):<7} |"
            f" {_ms(rerank.get('p50')):>7} ({pairs})"
        )
    types = [t for t in QUESTION_TYPES if any(t in c["by_type"] for c in report["configs"])]
    for metric in ("recall@5", "mrr@10"):
        lines += ["", f"{metric} by question type"]
        head = f"{'config':<34} " + " ".join(f"{t:>13}" for t in types)
        lines += [head, "-" * len(head)]
        for c in report["configs"]:
            cells = " ".join(
                f"{c['by_type'][t][metric]:>13.2f}" if t in c["by_type"] else f"{'-':>13}"
                for t in types
            )
            lines.append(f"{c['name']:<34} {cells}")
    docs = sorted({d for c in report["configs"] for d in c.get("by_doc", {})})
    if docs:
        lines += ["", "recall@5 / mrr@10 by document (slug of the first gold item)"]
        head = f"{'config':<34} " + " ".join(f"{d[:20]:>20}" for d in docs)
        lines += [head, "-" * len(head)]
        for c in report["configs"]:
            cells = " ".join(
                f"{c['by_doc'][d]['recall@5']:>9.2f} / {c['by_doc'][d]['mrr@10']:<8.2f}"
                if d in c.get("by_doc", {})
                else f"{'-':>20}"
                for d in docs
            )
            lines.append(f"{c['name']:<34} {cells}")
    analysis = report.get("analysis") or {}
    if analysis.get("bootstrap"):
        lines += ["", "paired bootstrap, A − B, 95% interval (2,000 resamples over questions)"]
        for b in analysis["bootstrap"]:
            lines.append(
                f"{b['comparison']:<44} {b['metric']:<9} {b['a']} − {b['b']}: {b['diff']:+.3f}"
                f" [{b['ci95'][0]:+.3f}, {b['ci95'][1]:+.3f}] (n {b['n']})"
            )
    calibration = analysis.get("calibration")
    if calibration:
        lines += ["", f"refusal calibration on {calibration['config']} (top-1 rerank score)"]
        for row in calibration["table"]:
            mark = " <- recommended" if row == calibration["recommended"] else ""
            lines.append(
                f"  threshold {row['threshold']:<6} in-scope refused {row['in_scope_refused']:>2}"
                f" | out-of-scope accepted {row['out_of_scope_accepted']:>2}{mark}"
            )
    reranked = [c for c in report["configs"] if c["rerank_calibration"]]
    if reranked:
        lines += ["", "out-of-scope questions (top rerank score) vs in-scope top-1 rerank scores"]
        for c in reranked:
            cal = c["rerank_calibration"]["in_scope_top1"]
            oos = ", ".join(f"{o['id']} {o['top_rerank_score']}" for o in c["out_of_scope"])
            lines.append(
                f"{c['name']:<34} in-scope min {cal['min']} p10 {cal['p10']} p50 {cal['p50']}"
                f" | {oos or 'none'}"
            )
    sel = report["selection"]
    lines += [
        "",
        f"best config: {sel['best_config']}; best config with the reranker:"
        f" {sel.get('best_rerank_config')}",
    ]
    if report["skipped"]:
        lines.append(f"skipped: {report['skipped']}")
    return "\n".join(lines)


def metrics_summary(report: dict[str, Any]) -> dict[str, Any]:
    """The compact metrics.json the Kaggle job writes next to the report."""
    return {
        "selection": report["selection"],
        "configs": {
            c["name"]: {
                "metrics": c["metrics"],
                "by_type": c["by_type"],
                "by_doc": c.get("by_doc", {}),
                "latency_ms": c["latency_ms"],
                "rerank_pairs": c["rerank_pairs"],
            }
            for c in report["configs"]
        },
        "bootstrap": (report.get("analysis") or {}).get("bootstrap"),
        "calibration": {
            k: v
            for k, v in ((report.get("analysis") or {}).get("calibration") or {}).items()
            if k in ("config", "recommended", "without_oracle")
        },
    }


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--testset", type=Path, default=TESTSET_PATH)
    parser.add_argument("--index-root", type=Path, default=INDEX_ROOT)
    parser.add_argument("--metadata", type=Path, default=METADATA_PATH)
    parser.add_argument("--configs", default=None, help="comma list of config names")
    parser.add_argument("--limit", type=int, default=None, help="only the first N questions")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--reports-dir", type=Path, default=REPORTS_DIR)
    add_end_of_phase(parser)
    args = parser.parse_args(argv)

    questions, held_out = load_for_run(
        args.testset, end_of_phase=args.end_of_phase, full_run=args.limit is None
    )
    questions = questions[: args.limit]
    metadata = load_metadata(args.metadata)
    indexes = {
        name: RetrievalIndex.load(name, args.index_root, metadata)
        for name in ("structured", "fixed")
        if (args.index_root / name / "manifest.json").exists()
    }
    embedder = Embedder(device=args.device)
    reranker = Reranker(device=args.device)
    report = run_eval(
        questions,
        indexes,
        embedder,
        reranker,
        configs=args.configs.split(",") if args.configs else None,
        testset_path=args.testset,
    )
    if held_out:
        report["end_of_phase"] = True
    path = write_report(report, args.reports_dir)
    print(format_tables(report))
    print(f"\nreport: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
