"""Retrieval evaluation: quality and latency of each retrieval config on the test set.

Usage:
    uv run python -m eval.retrieval                          # every config, local indexes
    uv run python -m eval.retrieval --limit 3 --configs dense,bm25_syllable

Loads bge-m3 and the reranker. That is slow on this laptop's CPU, so the Kaggle job
(eval/kaggle_job.py) is the usual way to run it.

Output: eval/reports/retrieval_{timestamp}.json, plus the printed tables. The report holds:
- the config, git commit and timestamp;
- each question's gold ranks and its top 10, as chunk ids and scores only;
- metric tables, overall and by question type;
- latency p50/p95 for each stage.

Configs (k = 10, each question in its own mode):
- dense; bm25_syllable; bm25_pyvi (skipped without pyvi);
- hybrid: dense + BM25 with the tokenizer that has the better Recall@5 alone, fused by RRF;
- hybrid_noaccent: hybrid, plus the accent-free BM25 for queries typed without diacritics (no
  reranker);
- hybrid_rerank: hybrid, then the cross-encoder;
- hybrid_rerank_noaccent: hybrid_rerank, plus the accent-free BM25 for queries typed without
  diacritics.

Then, for the best of those (Recall@5, then MRR@10, then nDCG@10, then the later config):
- best@fixed: the fixed-size baseline index;
- best@current and best@all: every question forced into one mode.

Out-of-scope questions have no gold. They stay out of the metrics and are listed with their top
scores, for calibrating a refusal threshold later.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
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
SOURCES = ("seed", "drafted")
STAGES = ("embed", "dense", "bm25", "fusion", "rerank", "total")
WARMUP_TEXT = "khởi động mô hình"

_OFF = {"use_reranker": False, "accent_insensitive": False}
BASE_CONFIGS: dict[str, dict[str, Any]] = {
    "dense": {"use_dense": True, "use_bm25": False, **_OFF},
    "bm25_syllable": {"use_dense": False, "use_bm25": True, "bm25_tokenizer": "syllable", **_OFF},
    "bm25_pyvi": {"use_dense": False, "use_bm25": True, "bm25_tokenizer": "pyvi", **_OFF},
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
ABLATIONS = ("best@fixed", "best@current", "best@all")
SELECTION_RULES = {
    "hybrid_bm25_tokenizer": "higher Recall@5 of bm25_syllable vs bm25_pyvi; ties: MRR@10, then"
    " syllable",
    "best_config": "highest Recall@5 of the base configs; ties: MRR@10, nDCG@10, then the later"
    " (fuller) config",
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
    if q["type"] != "out_of_scope" and not q["gold"]:
        errors.append(f"{label}: needs at least one gold item")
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


def load_questions(path: Path = TESTSET_PATH) -> list[dict[str, Any]]:
    with Path(path).open(encoding="utf-8") as fh:
        questions = [json.loads(line) for line in fh if line.strip()]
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
        bundle = QueryBundle(
            query_str=q["question"], embedding=query_vectors[q["id"]] if dense else None
        )
        nodes = retriever.retrieve(bundle)
        trace = retriever.last_trace
        assert trace is not None
        timings = dict(trace.timings_ms)
        if dense:
            timings["embed"] = embed_ms[q["id"]]
        timings["total"] = sum(timings.values())
        metas = [{**n.node.metadata, "text": n.node.text} for n in nodes]
        ranks = gold_ranks(metas, q["gold"]) if q["gold"] else []
        records.append(
            {
                "id": q["id"],
                "type": q["type"],
                "mode": mode,
                "gold_ranks": ranks,
                "top": [
                    {"chunk_id": n.node.node_id, "score": round(float(n.score or 0.0), 4)}
                    for n in nodes
                ],
                "top_rerank_score": round(trace.reranked[0][1], 4) if trace.reranked else None,
                "bm25_index": trace.bm25_index,
                "rerank_pairs": trace.rerank_pairs,
                "latency_ms": {stage: round(v, 2) for stage, v in timings.items()},
            }
        )
    return summarize(config, records, questions)


def summarize(
    config: EvalConfig, records: list[dict[str, Any]], questions: list[dict[str, Any]]
) -> dict[str, Any]:
    texts = {q["id"]: q["question"] for q in questions}
    scored = [r for r in records if r["type"] != "out_of_scope"]
    rows = {r["id"]: question_metrics(r["gold_ranks"]) for r in scored}
    by_type: dict[str, dict[str, Any]] = {}
    for qtype in QUESTION_TYPES:
        ids = [r["id"] for r in scored if r["type"] == qtype]
        if ids:
            by_type[qtype] = {"questions": len(ids), **mean_metrics([rows[i] for i in ids])}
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
        "latency_ms": latency,
        "rerank_pairs": (
            {"mean": round(sum(pairs) / len(pairs), 1), "max": max(pairs)} if pairs else None
        ),
        "out_of_scope": out_of_scope,
        "rerank_calibration": calibration,
        "questions": records,
    }


# --- selection --------------------------------------------------------------------------------


def _key(result: dict[str, Any]) -> tuple[float, float, float]:
    m = result["metrics"]
    return (m.get("recall@5", 0.0), m.get("mrr@10", 0.0), m.get("ndcg@10", 0.0))


def pick_tokenizer(results: dict[str, dict[str, Any]]) -> str:
    options = [("syllable", "bm25_syllable"), ("pyvi", "bm25_pyvi")]
    scored = [(name, results[cfg]) for name, cfg in options if cfg in results]
    if not scored:
        return "syllable"
    # max() keeps the first of equal keys, so syllable wins ties
    return max(scored, key=lambda item: _key(item[1])[:2])[0]


def pick_best(results: dict[str, dict[str, Any]]) -> str:
    names = [n for n in BASE_CONFIGS if n in results]
    return max(names, key=lambda n: (*_key(results[n]), names.index(n)))


# --- the whole run ----------------------------------------------------------------------------


def embed_questions(
    questions: list[dict[str, Any]], embedder: Embedder, warmup: bool = True
) -> tuple[dict[str, list[float]], dict[str, float]]:
    """Each question's vector, and the time a single-query encode took (ms)."""
    embedder.load()
    if warmup:
        embedder.encode([WARMUP_TEXT], use_cache=False)
    vectors, timings = {}, {}
    for q in questions:
        start = time.perf_counter()
        vector = embedder.encode([nfc(q["question"])], use_cache=False)[0]
        timings[q["id"]] = (time.perf_counter() - start) * 1000.0
        vectors[q["id"]] = [float(x) for x in vector]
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
    wanted = configs or [*BASE_CONFIGS, *ABLATIONS]
    structured = indexes["structured"]
    skipped: list[dict[str, str]] = []

    vectors, embed_ms = embed_questions(questions, embedder, warmup)
    log(f"embedded {len(questions)} questions on {embedder.device}")
    if warmup and any(BASE_CONFIGS[n]["use_reranker"] for n in wanted if n in BASE_CONFIGS):
        reranker.load()
        reranker.score(WARMUP_TEXT, [WARMUP_TEXT])

    results: dict[str, dict[str, Any]] = {}
    tokenizer = "syllable"
    for name, params in BASE_CONFIGS.items():
        if name not in wanted:
            continue
        params = dict(params)
        if name in HYBRID_CONFIGS:
            tokenizer = pick_tokenizer(results)
            params["bm25_tokenizer"] = tokenizer
        needed = params.get("bm25_tokenizer") if params["use_bm25"] else None
        if needed and needed not in structured.bm25:
            skipped.append({"config": name, "reason": f"no {needed} BM25 index (pyvi missing?)"})
            continue
        config = EvalConfig(name, "structured", params)
        results[name] = run_config(
            config, questions, indexes, embedder, reranker, vectors, embed_ms
        )
        log(f"{name}: {results[name]['metrics']}")

    best = pick_best(results) if results else None
    if best is not None:
        params = results[best]["params"]
        plans = {
            "best@fixed": EvalConfig(f"{best}@fixed", "fixed", params),
            "best@current": EvalConfig(f"{best}@current", "structured", params, "current"),
            "best@all": EvalConfig(f"{best}@all", "structured", params, "all"),
        }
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
            "hybrid_bm25_tokenizer": tokenizer,
            "best_config": best,
            "rules": SELECTION_RULES,
        },
        "skipped": skipped,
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
        f"hybrid BM25 tokenizer: {sel['hybrid_bm25_tokenizer']}; best config: {sel['best_config']}",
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
                "latency_ms": c["latency_ms"],
                "rerank_pairs": c["rerank_pairs"],
            }
            for c in report["configs"]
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
    args = parser.parse_args(argv)

    questions = load_questions(args.testset)[: args.limit]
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
    path = write_report(report, args.reports_dir)
    print(format_tables(report))
    print(f"\nreport: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
