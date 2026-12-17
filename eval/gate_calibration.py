"""Gate calibration: the dense top-1 cosine below which the answer step refuses without an LLM call.

Usage (the pipeline defaults to generation.answer.DEFAULT_PIPELINE, the agent since Task 9):
    uv run python -m eval.gate_calibration --dev --full    # the agent's calibration (Task 9)
    uv run python -m eval.gate_calibration --pipeline classic --full    # classic, v1 (Task 5)
    uv run python -m eval.gate_calibration            # dry run: 5 questions of 5 types

For each question:
1. the query step (cached, so reruns cost nothing): the restored query and the mode; for the
   agent, its understand step (q3), which also gives the route;
2. the pipeline's own retrieval of that query in that mode; the dense top-1 cosine is the number
   the gate reads (IndexFlatIP on normalized bge-m3 vectors).

Selection rule (fixed before any score is seen): threshold = the lowest in-scope score − 0.02.
- classic: over every question of the test set (Task 5's rule);
- agent (Task 9): over the questions the agent routes to documents, the only route the gate acts
  on, leaving out the calculation-only questions (expected_tool calc_installment or
  calc_savings_interest).

The report counts the out-of-scope questions the threshold catches (scores below it), and, since
a threshold set by the lowest score rests on one or two questions:
- leave-one-out: would each in-scope question be refused by the threshold set without it? This
  is the false-refusal estimate on new questions, with a Wilson 95% interval;
- a bootstrap (2,000 resamples of the questions, in and out of scope apart, fixed seed): 95%
  intervals of the threshold, and of the in-scope refusal rate and out-of-scope catch rate on the
  questions each resample left out;
- a table of nearby thresholds, and the gate's verdict on every scored question, including those
  routed elsewhere;
- for the agent, the layer that refuses each out-of-scope question: the route, the gate, or the
  model (the model's verdict comes from the answers run).
It is picked on the same questions it is scored on, so the result is optimistic; a dry run's
threshold is not valid.

Output: eval/reports/gate_{timestamp}.json and a printed table. The chosen value then goes into
generation.answer.GATE_THRESHOLD (classic) or generation.agent.AGENT_GATE_THRESHOLD (agent), with
the report named beside it.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from eval.answer_eval import DRY_RUN_TYPES, typed_sample
from eval.metrics import percentile
from eval.retrieval import (
    TESTSET_PATH,
    TOOL_ONLY,
    add_end_of_phase,
    add_testset_args,
    load_testsets,
    testset_paths,
    testset_record,
)
from generation.answer import DEFAULT_PIPELINE, PIPELINES, AnswerPipeline, load_pipeline
from generation.llm import LIMITER, LLM_PACKAGES, model_info
from generation.prompts import (
    QUERY_PROMPT_VERSION,
    UNDERSTAND_PROMPT_VERSION,
    agent_prompt_hash,
    prompt_hash,
)
from generation.query import rewrite_query, understand_query
from generation.settings import get_settings
from retrieval.runtime import PACKAGES, ROOT, git_info, now_vn, package_versions

REPORTS_DIR = ROOT / "eval" / "reports"
MARGIN = 0.02
RESAMPLES = 2000
SEED = 20261217
NEARBY = 0.05
RULE = (
    "threshold = lowest in-scope dense top-1 cosine − 0.02; picked on the same questions it is"
    " scored on"
)
AGENT_RULE = (
    RULE + "; over the questions the agent routes to documents, the calculation-only questions"
    " left out"
)


def expected_route(q: dict[str, Any]) -> str:
    if q["type"] == "out_of_scope":
        return "out_of_scope"
    return "calculation" if q.get("expected_tool") else "documents"


def score_questions(
    pipeline: AnswerPipeline,
    questions: Sequence[dict[str, Any]],
    log: Any = print,
    agent: bool = False,
) -> list[dict[str, Any]]:
    rows = []
    step = understand_query if agent else rewrite_query
    for q in questions:
        result = step(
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
        if agent:
            row.update(
                route=result.route,
                tool=result.tool,
                expected_route=expected_route(q),
                calculation_only=q.get("expected_tool") in TOOL_ONLY,
            )
        rows.append(row)
        log(f"{row['id']:<8} {row['type']:<14} {row['mode']:<8} {row['top1_cosine']}"
            + (f" {row['route']}" if agent else ""))  # fmt: skip
    return rows


def population(rows: Sequence[dict[str, Any]], agent: bool) -> list[dict[str, Any]]:
    """The questions the threshold is set on (see the module docstring)."""
    if not agent:
        return list(rows)
    return [r for r in rows if r["route"] == "documents" and not r["calculation_only"]]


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


def wilson(k: int, n: int, z: float = 1.96) -> list[float] | None:
    """The Wilson 95% interval of a proportion k/n."""
    if n == 0:
        return None
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [round(max(0.0, centre - half), 4), round(min(1.0, centre + half), 4)]


def leave_one_out(rows: Sequence[dict[str, Any]], margin: float = MARGIN) -> dict[str, Any]:
    """Would each in-scope question be refused by the threshold set without it?"""
    inside = [(r["id"], r["top1_cosine"]) for r in rows
              if r["in_scope"] and r["top1_cosine"] is not None]  # fmt: skip
    refused = []
    for i, (qid, score) in enumerate(inside):
        others = [s for j, (_, s) in enumerate(inside) if j != i]
        if others and score < min(others) - margin:
            refused.append({"id": qid, "score": score,
                            "threshold_without_it": round(min(others) - margin, 4)})  # fmt: skip
    n = len(inside)
    return {
        "in_scope": n,
        "refused": len(refused),
        "rate": round(len(refused) / n, 4) if n else None,
        "wilson95": wilson(len(refused), n),
        "refused_questions": refused,
    }


def bootstrap(
    rows: Sequence[dict[str, Any]],
    margin: float = MARGIN,
    resamples: int = RESAMPLES,
    seed: int = SEED,
) -> dict[str, Any]:
    """Resample the in-scope and out-of-scope questions apart; set the threshold on each
    resample and score it on the questions the resample left out."""
    inside = np.asarray([r["top1_cosine"] for r in rows
                         if r["in_scope"] and r["top1_cosine"] is not None])  # fmt: skip
    outside = np.asarray([r["top1_cosine"] for r in rows
                          if not r["in_scope"] and r["top1_cosine"] is not None])  # fmt: skip
    if not len(inside):
        raise ValueError("no in-scope question to resample")
    rng = np.random.default_rng(seed)
    thresholds, refusal, catch = [], [], []
    for _ in range(resamples):
        drawn_in = rng.integers(0, len(inside), len(inside))
        t = float(inside[drawn_in].min()) - margin
        thresholds.append(t)
        left_in = np.setdiff1d(np.arange(len(inside)), drawn_in)
        if len(left_in):
            refusal.append(float((inside[left_in] < t).mean()))
        if len(outside):
            drawn_out = rng.integers(0, len(outside), len(outside))
            left_out = np.setdiff1d(np.arange(len(outside)), drawn_out)
            if len(left_out):
                catch.append(float((outside[left_out] < t).mean()))

    def interval(values: list[float]) -> dict[str, Any] | None:
        if not values:
            return None
        low, high = np.percentile(values, [2.5, 97.5])
        return {
            "mean": round(float(np.mean(values)), 4),
            "ci95": [round(float(low), 4), round(float(high), 4)],
            "n": len(values),
        }

    return {
        "resamples": resamples,
        "seed": seed,
        "threshold": interval(thresholds),
        "out_of_bag_in_scope_refusal_rate": interval(refusal),
        "out_of_bag_out_of_scope_catch_rate": interval(catch),
    }


def nearby(rows: Sequence[dict[str, Any]], threshold: float) -> list[dict[str, Any]]:
    """In-scope questions refused and out-of-scope caught at thresholds around the chosen one."""
    steps = [
        round(threshold + d / 100, 4) for d in range(-int(NEARBY * 100), int(NEARBY * 100) + 1)
    ]
    out = []
    for t in steps:
        out.append(
            {
                "threshold": t,
                "in_scope_refused": sum(
                    1 for r in rows if r["in_scope"] and (r["top1_cosine"] or 0.0) < t
                ),
                "out_of_scope_caught": sum(
                    1 for r in rows if not r["in_scope"] and (r["top1_cosine"] or 0.0) < t
                ),
            }
        )
    return out


def verdicts(
    rows: Sequence[dict[str, Any]], scored: Sequence[dict[str, Any]], threshold: float
) -> list[dict[str, Any]]:
    """The gate's verdict on every question, whether or not it is in the calibration set."""
    ids = {r["id"] for r in scored}
    return [
        {
            "id": r["id"],
            "type": r["type"],
            "route": r.get("route"),
            "in_population": r["id"] in ids,
            "top1_cosine": r["top1_cosine"],
            "below_threshold": (r["top1_cosine"] or 0.0) < threshold,
        }
        for r in rows
    ]


def oos_layers(rows: Sequence[dict[str, Any]], scored: Sequence[dict[str, Any]], threshold: float
               ) -> dict[str, Any]:  # fmt: skip
    """The first layer that refuses each out-of-scope question: the route, the gate (on the
    documents route), or neither yet (the model decides; see the answers run)."""
    ids = {r["id"] for r in scored}
    per = {}
    for r in rows:
        if r["in_scope"]:
            continue
        if r.get("route") == "out_of_scope":
            per[r["id"]] = "route"
        elif r["id"] in ids and (r["top1_cosine"] or 0.0) < threshold:
            per[r["id"]] = "gate"
        else:
            per[r["id"]] = "model (answers run)"
    counts = {layer: sum(1 for v in per.values() if v == layer)
              for layer in ("route", "gate", "model (answers run)")}  # fmt: skip
    return {"per_question": per, "counts": counts}


def route_table(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    confusion: dict[str, dict[str, int]] = {}
    for r in rows:
        confusion.setdefault(r["expected_route"], {}).setdefault(r["route"], 0)
        confusion[r["expected_route"]][r["route"]] += 1
    wrong = [{"id": r["id"], "expected": r["expected_route"], "got": r["route"]}
             for r in rows if r["route"] != r["expected_route"]]  # fmt: skip
    return {"confusion": confusion, "wrong": wrong,
            "accuracy": round(1 - len(wrong) / len(rows), 4) if rows else None}  # fmt: skip


def analyse(rows: Sequence[dict[str, Any]], agent: bool) -> dict[str, Any]:
    scored = population(rows, agent)
    result = calibrate(scored)
    if agent:
        result["rule"] = AGENT_RULE
        result["population"] = {
            "questions": len(scored),
            "left_out_calculation_only": [r["id"] for r in rows if r.get("calculation_only")],
            "left_out_other_routes": [
                r["id"] for r in rows
                if not r.get("calculation_only") and r.get("route") != "documents"
            ],
        }  # fmt: skip
    threshold = result["threshold"]
    result["leave_one_out"] = leave_one_out(scored)
    result["bootstrap"] = bootstrap(scored)
    result["nearby"] = nearby(scored, threshold)
    result["verdicts"] = verdicts(rows, scored, threshold)
    if agent:
        result["out_of_scope_layers"] = oos_layers(rows, scored, threshold)
        result["routes"] = route_table(rows)
    return result


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_testset_args(parser, TESTSET_PATH)
    parser.add_argument("--pipeline", choices=PIPELINES, default=DEFAULT_PIPELINE)
    parser.add_argument("--full", action="store_true", help="every question")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--reports-dir", type=Path, default=REPORTS_DIR)
    add_end_of_phase(parser)
    args = parser.parse_args(argv)

    agent = args.pipeline == "agent"
    questions, held_out, files = load_testsets(
        testset_paths(args), end_of_phase=args.end_of_phase, full_run=args.full
    )
    selected = questions if args.full else typed_sample(questions, DRY_RUN_TYPES)
    started = now_vn()
    pipeline = load_pipeline(
        args.device, pipeline=args.pipeline, gate_threshold=None, run="gate_calibration"
    )
    print(f"models loaded in {pipeline.load_seconds} s; {len(selected)} questions")
    rows = score_questions(pipeline, selected, agent=agent)
    result = analyse(rows, agent)
    settings = get_settings()
    report = {
        "experiment": "gate_calibration",
        "pipeline": args.pipeline,
        "timestamp": started.isoformat(timespec="seconds"),
        "finished": now_vn().isoformat(timespec="seconds"),
        "git": git_info(),
        "dry_run": not args.full,
        "note": "picked on the same questions it is scored on (optimistic)"
        + ("" if args.full else "; a dry run's threshold is not valid"),
        "testset": {**testset_record(files), "questions_scored": len(selected)},
        "config": {
            "query_model": model_info("query", settings),
            "query_prompt_version": UNDERSTAND_PROMPT_VERSION if agent else QUERY_PROMPT_VERSION,
            "prompt_hash": agent_prompt_hash() if agent else prompt_hash(),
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
    loo = result["leave_one_out"]
    print(
        f"\nthreshold {result['threshold']} (lowest in-scope {result['in_scope']['min']}"
        f" {result['in_scope']['min_ids']} − {MARGIN}); out of scope caught {oos['caught']} of"
        f" {oos['n']}: {oos['caught_ids']}; passed: {oos['passed_ids']}"
    )
    print(
        f"leave-one-out: {loo['refused']} of {loo['in_scope']} in-scope refused"
        f" (Wilson 95% {loo['wilson95']})"
    )
    if agent:
        print(f"routes: accuracy {result['routes']['accuracy']}; wrong {result['routes']['wrong']}")
        print(f"out-of-scope layers: {result['out_of_scope_layers']['counts']}")
    print(f"cost ${report['usage']['cost_usd']:.4f}; report: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
