"""Gate calibration: the dense top-1 cosine below which the answer step refuses without an LLM call.

Usage:
    uv run python -m eval.gate_calibration            # dry run: 5 questions of 5 types
    uv run python -m eval.gate_calibration --full     # all 50 questions (the calibration itself)

For each question:
1. the query step (cached, so reruns cost nothing): the restored query and the mode;
2. the pipeline's own retrieval of that query in that mode; the dense top-1 cosine is the number
   the gate reads (IndexFlatIP on normalized bge-m3 vectors).
Threshold = the lowest in-scope score − 0.02. The report counts the out-of-scope questions the
threshold catches (scores below it). It is picked on the same questions it is scored on, so the
result is optimistic; a dry run's threshold is not valid.

Output: eval/reports/gate_{timestamp}.json and a printed table. The chosen value then goes into
generation.answer.GATE_THRESHOLD, with the report named beside it.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from eval.answer_eval import DRY_RUN_TYPES, typed_sample
from eval.metrics import percentile
from eval.retrieval import TESTSET_PATH, add_end_of_phase, load_for_run
from generation.answer import AnswerPipeline, load_pipeline
from generation.llm import LIMITER, LLM_PACKAGES, model_info
from generation.prompts import QUERY_PROMPT_VERSION, prompt_hash
from generation.query import rewrite_query
from generation.settings import get_settings
from retrieval.runtime import PACKAGES, ROOT, git_info, now_vn, package_versions

REPORTS_DIR = ROOT / "eval" / "reports"
MARGIN = 0.02
RULE = (
    "threshold = lowest in-scope dense top-1 cosine − 0.02; picked on the same questions it is"
    " scored on"
)


def score_questions(
    pipeline: AnswerPipeline, questions: Sequence[dict[str, Any]], log: Any = print
) -> list[dict[str, Any]]:
    rows = []
    for q in questions:
        result = rewrite_query(
            q["question"],
            pipeline.query_chat,
            cache=pipeline.query_cache,
            recorder=pipeline.recorder,
            limiter=pipeline.limiter,
        )
        _, retrieval = pipeline.retrieve(result.query, result.mode)
        row = {
            "id": q["id"],
            "type": q["type"],
            "in_scope": q["type"] != "out_of_scope",
            "label_mode": q["mode"],
            "query": result.query,
            "mode": result.mode,
            "query_source": result.source,
            "top1_chunk": retrieval["dense_top1_chunk"],
            "top1_cosine": retrieval["dense_top1_cosine"],
        }
        rows.append(row)
        log(f"{row['id']:<8} {row['type']:<14} {row['mode']:<8} {row['top1_cosine']}")
    return rows


def calibrate(rows: Sequence[dict[str, Any]], margin: float = MARGIN) -> dict[str, Any]:
    inside = [r["top1_cosine"] for r in rows if r["in_scope"] and r["top1_cosine"] is not None]
    outside = [r for r in rows if not r["in_scope"]]
    if not inside:
        raise ValueError("no in-scope question to calibrate on")
    lowest = min(inside)
    threshold = round(lowest - margin, 4)
    caught = [r["id"] for r in outside if (r["top1_cosine"] or 0.0) < threshold]
    lowest_ids = [r["id"] for r in rows if r["in_scope"] and r["top1_cosine"] == lowest]
    return {
        "threshold": threshold,
        "margin": margin,
        "rule": RULE,
        "in_scope": {
            "n": len(inside),
            "min": lowest,
            "min_ids": lowest_ids,
            "p10": percentile(inside, 10),
            "p50": percentile(inside, 50),
            "refused": sum(1 for s in inside if s < threshold),
        },
        "out_of_scope": {
            "n": len(outside),
            "caught": len(caught),
            "caught_ids": caught,
            "passed_ids": [r["id"] for r in outside if r["id"] not in caught],
            "scores": {r["id"]: r["top1_cosine"] for r in outside},
        },
    }


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--testset", type=Path, default=TESTSET_PATH)
    parser.add_argument("--full", action="store_true", help="every question")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--reports-dir", type=Path, default=REPORTS_DIR)
    add_end_of_phase(parser)
    args = parser.parse_args(argv)

    questions, held_out = load_for_run(
        args.testset, end_of_phase=args.end_of_phase, full_run=args.full
    )
    selected = questions if args.full else typed_sample(questions, DRY_RUN_TYPES)
    started = now_vn()
    pipeline = load_pipeline(args.device, gate_threshold=None, run="gate_calibration")
    print(f"models loaded in {pipeline.load_seconds} s; {len(selected)} questions")
    rows = score_questions(pipeline, selected)
    result = calibrate(rows)
    settings = get_settings()
    report = {
        "experiment": "gate_calibration",
        "timestamp": started.isoformat(timespec="seconds"),
        "finished": now_vn().isoformat(timespec="seconds"),
        "git": git_info(),
        "dry_run": not args.full,
        "note": "picked on the same questions it is scored on (optimistic)"
        + ("" if args.full else "; a dry run's threshold is not valid"),
        "testset": {
            "path": args.testset.name,
            "sha256": hashlib.sha256(args.testset.read_bytes()).hexdigest(),
            "questions": len(selected),
        },
        "config": {
            "query_model": model_info("query", settings),
            "query_prompt_version": QUERY_PROMPT_VERSION,
            "prompt_hash": prompt_hash(),
            "retrieval": pipeline.settings(),
            "limiter": LIMITER.report(),
        },
        "versions": package_versions((*PACKAGES, *LLM_PACKAGES)),
        "usage": pipeline.recorder.summary(),
        "calibration": result,
        "questions": rows,
    }
    if held_out:
        report["end_of_phase"] = True
    args.reports_dir.mkdir(parents=True, exist_ok=True)
    moment = report["timestamp"].replace("-", "").replace(":", "").replace("T", "-")[:15]
    path = args.reports_dir / f"gate_{moment}.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    oos = result["out_of_scope"]
    print(
        f"\nthreshold {result['threshold']} (lowest in-scope {result['in_scope']['min']}"
        f" {result['in_scope']['min_ids']} − {MARGIN}); out of scope caught {oos['caught']} of"
        f" {oos['n']}: {oos['caught_ids']}; passed: {oos['passed_ids']}"
    )
    print(f"cost ${report['usage']['cost_usd']:.4f}; report: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
