"""The Task 9 decision: does the agent become the default pipeline? No API call.

Usage:
    uv run python -m eval.agent_decision --classic <answers v1> <answers v2> <answers p2>
        --agent <agent answers, dev> [--ragas-classic <ragas> ...] [--ragas-agent <ragas>]

The rule was fixed in the Task 9 plan before any full run. The agent becomes the default (for the
generation.answer CLI and the eval scripts; the demo moves in Task 10) only if all of these hold
on the development set, agent against classic (prompt a3):
1. calculation correctness ≥ 16 of the 20 calculation questions, and tool-call accuracy ≥ 16;
2. the Phụ lục 02/04 gold is in the final context for ≥ 10 of the 13 questions that have it, and
   context recall on all the questions with gold is not below classic's;
3. in-scope questions refused by any layer (classic: its gate at its recorded threshold, or the
   model; agent: the route, the gate on the documents route, or the model) are not more than
   classic's, and "should be full, labelled partial" is not above classic's;
4. out-of-scope questions refused by some layer are not fewer than classic's;
5. answers passing every check after repair, on the in-scope questions both pipelines answered:
   at most 2 fewer than classic;
6. route accuracy ≥ 0.90;
7. cost per question without the query step ≤ 2× classic's, and the p50 of the whole question
   minus the query step ≤ 1.5× classic's (the query step's cache state differs between runs);
8. when RAGAS reports are given: faithfulness and factual correctness at most 0.05 below
   classic's, on the in-scope questions both scored.
The grader rule (the graded follow-up stays on by default) holds when, in the agent run, mean
context recall after the follow-up exceeds the recall before it on the questions where it added
chunks, and the grade call's p50 latency is at most 3 s.

The configuration that ships is the one judged (an amendment approved on 2026-12-17, after the
dry runs and before the full runs). When the grader rule ships the follow-up off, criterion 2
uses the context after the links, and criterion 7 leaves out the follow-up's cost and time (the
grade call and the retrieval it asked for). The answer-level criteria (1, 3, 4, 5 and 8) stay as
measured, on answers that had the follow-up's chunks. Criteria 2 and 7 give their figures with
and without the follow-up either way.

Output: eval/reports/decision_{timestamp}.json and a printed table.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from eval.agent_metrics import (
    appendix_second_hop,
    calculation_metrics,
    corrective_metrics,
    cost_latency,
    recall_metrics,
    refusal_layer,
    route_metrics,
    tool_call_metrics,
)
from retrieval.runtime import ROOT, git_info, now_vn, stamp

REPORTS_DIR = ROOT / "eval" / "reports"
APPENDIX_HOP_QUESTIONS = 13
CALCULATION_QUESTIONS = 20
GRADE_P50_MS = 3000.0
RAGAS_TOLERANCE = 0.05
RAGAS_GUARDED = ("faithfulness", "factual_correctness")


def load(path: Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def records_of(reports: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for report in reports:
        out += report["questions"]
    ids = [r["id"] for r in out]
    repeated = sorted({i for i in ids if ids.count(i) > 1})
    if repeated:
        raise SystemExit(f"a question appears in two reports: {repeated[:5]}")
    return out


def _answered(record: dict[str, Any]) -> bool:
    return record.get("answerability") in ("full", "partial") and refusal_layer(record) is None


def over_hedged(records: Sequence[dict[str, Any]]) -> list[str]:
    """In-scope questions that are not of type partial, labelled partial."""
    return [
        r["id"]
        for r in records
        if r["type"] not in ("out_of_scope", "partial") and r.get("answerability") == "partial"
    ]


def refused(records: Sequence[dict[str, Any]], out_of_scope: bool) -> list[str]:
    group = [r for r in records if (r["type"] == "out_of_scope") == out_of_scope]
    return [r["id"] for r in group if refusal_layer(r) is not None]


def checks_on_common(
    classic: Sequence[dict[str, Any]], agent: Sequence[dict[str, Any]]
) -> dict[str, Any]:
    by_id = {r["id"]: r for r in classic}
    common = [
        (by_id[r["id"]], r)
        for r in agent
        if r["type"] != "out_of_scope" and r["id"] in by_id and _answered(r)
        and _answered(by_id[r["id"]])
    ]  # fmt: skip

    def passed(r: dict[str, Any]) -> bool:
        return bool((r.get("checks") or {}).get("final", {}).get("passed"))

    return {
        "questions": len(common),
        "classic_passed": sum(1 for c, _ in common if passed(c)),
        "agent_passed": sum(1 for _, a in common if passed(a)),
    }


def ragas_means(reports: Sequence[dict[str, Any]]) -> dict[str, dict[str, float]]:
    """metric -> {question id: value}."""
    out: dict[str, dict[str, float]] = {}
    for report in reports:
        for row in report["questions"]:
            for name, score in row["scores"].items():
                if score.get("value") is not None:
                    out.setdefault(name, {})[row["id"]] = score["value"]
    return out


def ragas_check(
    classic: Sequence[dict[str, Any]], agent: Sequence[dict[str, Any]]
) -> dict[str, Any]:
    a, b = ragas_means(classic), ragas_means(agent)
    rows = {}
    for name in RAGAS_GUARDED:
        common = sorted(set(a.get(name, {})) & set(b.get(name, {})))
        if not common:
            rows[name] = {"questions": 0}
            continue
        mc = sum(a[name][i] for i in common) / len(common)
        ma = sum(b[name][i] for i in common) / len(common)
        rows[name] = {"questions": len(common), "classic": round(mc, 4), "agent": round(ma, 4),
                      "holds": ma >= mc - RAGAS_TOLERANCE}  # fmt: skip
    return rows


def grader_rule(agent: Sequence[dict[str, Any]], recall: dict[str, Any]) -> dict[str, Any]:
    """Does the graded follow-up stay on by default? (See the module docstring.)"""
    followup = recall["where_followup_added"]
    activity = corrective_metrics(agent)["followup"]
    grade = activity["grade_ms"] or {}
    grader = {
        "graded": activity["graded"],
        "verdicts": activity["verdicts"],
        "errors": activity["errors"],
        "questions_with_followup_chunks": followup["questions"],
        "recall_before": followup["recall_before_followup"],
        "recall_after": followup["recall_after_followup"],
        "gold_units_gained": followup["gold_units_gained"],
        "grade_p50_ms": grade.get("p50"),
        "grade_p95_ms": grade.get("p95"),
        "followup_p50_ms": (activity["followup_ms"] or {}).get("p50"),
    }
    grader["keeps_followup_on"] = (
        followup["questions"] > 0
        and (followup["recall_after_followup"] or 0) > (followup["recall_before_followup"] or 0)
        and grade.get("p50") is not None
        and grade["p50"] <= GRADE_P50_MS
    )
    return grader


def _ratio(a: float | None, b: float | None) -> float | None:
    return round(a / b, 3) if a is not None and b else None


def decide(
    classic: Sequence[dict[str, Any]],
    agent: Sequence[dict[str, Any]],
    run_day: str | None,
    ragas_classic: Sequence[dict[str, Any]] = (),
    ragas_agent: Sequence[dict[str, Any]] = (),
    followup_on: bool | None = None,
) -> dict[str, Any]:
    """Criteria 1-8 (the module docstring). `followup_on` fixes whether the follow-up ships
    (Task 10 judges it on, as Task 9 decided); None decides it by the grader rule (Task 9)."""
    criteria: dict[str, Any] = {}
    recall_a, recall_c = recall_metrics(agent), recall_metrics(classic)
    grader = grader_rule(agent, recall_a)
    ships_followup = bool(grader["keeps_followup_on"]) if followup_on is None else followup_on
    calc = calculation_metrics(agent)
    tools = tool_call_metrics(agent, run_day)
    criteria["1_calculation"] = {
        "agent_correct": calc["correct"],
        "classic_correct": calculation_metrics(classic)["correct"],
        "agent_tool_calls_correct": tools["tool_and_args_correct"],
        "of": calc["questions"],
        "holds": calc["correct"] >= 16 and tools["tool_and_args_correct"] >= 16,
    }
    hop_a, hop_c = appendix_second_hop(agent), appendix_second_hop(classic)
    stage = "final" if ships_followup else "after_links"
    hop = hop_a["in_final"] if ships_followup else hop_a["in_after_links"]
    recall = recall_a["recall_final"] if ships_followup else recall_a["recall_after_links"]
    criteria["2_appendix_and_recall"] = {
        "judged_on": stage,
        "agent_second_hop": {
            "retrieved": hop_a["in_retrieved"],
            "after_links": hop_a["in_after_links"],
            "final": hop_a["in_final"],
        },
        "classic_second_hop_in_context": hop_c["in_final"],
        "of": hop_a["questions"],
        "agent_recall": {
            "retrieved": recall_a["recall_retrieved"],
            "after_links": recall_a["recall_after_links"],
            "final": recall_a["recall_final"],
        },
        "classic_recall": recall_c["recall_final"],
        "holds": hop >= 10 and (recall or 0) >= (recall_c["recall_final"] or 0),
    }
    in_a, in_c = refused(agent, False), refused(classic, False)
    hedge_a, hedge_c = over_hedged(agent), over_hedged(classic)
    criteria["3_in_scope_refusals_and_partial"] = {
        "agent_refused": in_a,
        "classic_refused": in_c,
        "agent_over_hedged": len(hedge_a),
        "classic_over_hedged": len(hedge_c),
        "holds": len(in_a) <= len(in_c) and len(hedge_a) <= len(hedge_c),
    }
    oos_a, oos_c = refused(agent, True), refused(classic, True)
    criteria["4_out_of_scope_refused"] = {
        "agent": len(oos_a),
        "classic": len(oos_c),
        "of": sum(1 for r in agent if r["type"] == "out_of_scope"),
        "layers_agent": {r["id"]: refusal_layer(r) for r in agent if r["type"] == "out_of_scope"},
        "holds": len(oos_a) >= len(oos_c),
    }
    checks = checks_on_common(classic, agent)
    criteria["5_checks_on_common_answers"] = {
        **checks,
        "holds": checks["agent_passed"] >= checks["classic_passed"] - 2,
    }
    routes = route_metrics(agent)
    criteria["6_route_accuracy"] = {
        "accuracy": routes["accuracy"],
        "wrong": routes["wrong"],
        "holds": (routes["accuracy"] or 0) >= 0.90,
    }
    cost_a, cost_c = cost_latency(agent), cost_latency(classic)
    cc = cost_c["cost_per_question_without_query_usd"]
    lc = cost_c["latency_ms"]["total_minus_query"]["p50"]

    def variant(cost_key: str, latency_key: str) -> dict[str, Any]:
        ca, la = cost_a[cost_key], cost_a["latency_ms"][latency_key]["p50"]
        return {
            "agent_cost_usd": ca,
            "cost_ratio": _ratio(ca, cc),
            "agent_p50_ms": la,
            "latency_ratio": _ratio(la, lc),
            "holds": None not in (ca, cc, la, lc) and ca <= 2 * cc and la <= 1.5 * lc,
        }

    with_followup = variant("cost_per_question_without_query_usd", "total_minus_query")
    without_followup = variant(
        "cost_per_question_without_query_and_followup_usd", "total_minus_query_and_followup"
    )
    # the grade call alone, without the follow-up retrieval's time
    without_followup["agent_p50_minus_grade_call_only_ms"] = cost_a["latency_ms"][
        "total_minus_query_and_grade"
    ]["p50"]
    criteria["7_cost_and_latency"] = {
        "judged_on": "with_followup" if ships_followup else "without_followup",
        "measure": "cost per question without the query step; p50 of the whole question minus "
        "the query step",
        "classic_cost_usd": cc,
        "classic_p50_ms": lc,
        "with_followup": with_followup,
        "without_followup": without_followup,
        "holds": (with_followup if ships_followup else without_followup)["holds"],
    }
    if ragas_classic and ragas_agent:
        rows = ragas_check(ragas_classic, ragas_agent)
        criteria["8_ragas"] = {
            **rows,
            "holds": all(row.get("holds", False) for row in rows.values()),
        }
    else:
        criteria["8_ragas"] = {"holds": None, "note": "no RAGAS reports given"}
    with_chunks = [
        r["id"]
        for r in agent
        if (r.get("corrective") or {}).get("final_k", 0)
        > (r.get("corrective") or {}).get("after_links_k", 0)
    ]
    if ships_followup:
        note = "The follow-up ships on: every criterion is judged as measured."
    else:
        note = (
            "The follow-up ships off: criterion 2 is judged on the context after the links and "
            "criterion 7 without the follow-up's cost and time (the grade call and its "
            "retrieval). Criteria 1, 3, 4, 5 and 8 are judged on the answers as measured; "
            f"{len(with_chunks)} of them had the follow-up's chunks."
        )
    results = [c["holds"] for c in criteria.values() if c["holds"] is not None]
    return {
        "criteria": criteria,
        "agent_becomes_default": all(results),
        "grader": grader,
        "shipped": {
            "followup": ships_followup,
            "answers_with_followup_chunks": len(with_chunks),
            "ids": with_chunks,
            "note": note,
        },
    }


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--classic", type=Path, nargs="+", required=True)
    parser.add_argument("--agent", type=Path, required=True)
    parser.add_argument("--ragas-classic", type=Path, nargs="*", default=[])
    parser.add_argument("--ragas-agent", type=Path, default=None)
    parser.add_argument("--reports-dir", type=Path, default=REPORTS_DIR)
    args = parser.parse_args(argv)

    classic_reports = [load(p) for p in args.classic]
    agent_report = load(args.agent)
    result = decide(
        records_of(classic_reports),
        agent_report["questions"],
        agent_report["timestamp"][:10],
        [load(p) for p in args.ragas_classic],
        [load(args.ragas_agent)] if args.ragas_agent else [],
    )
    report = {
        "experiment": "agent_decision",
        "timestamp": now_vn().isoformat(timespec="seconds"),
        "git": git_info(),
        "rule": "fixed in the Task 9 plan before any full run; the configuration that ships is "
        "judged (amendment approved on 2026-12-17, before the full runs; see this module's "
        "docstring)",
        "inputs": {
            "classic": [p.name for p in args.classic],
            "agent": args.agent.name,
            "ragas_classic": [p.name for p in args.ragas_classic],
            "ragas_agent": args.ragas_agent.name if args.ragas_agent else None,
        },
        **result,
    }
    args.reports_dir.mkdir(parents=True, exist_ok=True)
    path = args.reports_dir / f"decision_{stamp()}.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    for name, row in result["criteria"].items():
        shown = {k: v for k, v in row.items() if k not in ("layers_agent", "wrong", "holds")}
        print(f"{name:<34} holds={row['holds']}  {json.dumps(shown, ensure_ascii=False)}")
    print(f"graded follow-up stays on: {result['grader']['keeps_followup_on']} {result['grader']}")
    print(result["shipped"]["note"])
    print(f"agent becomes the default: {result['agent_becomes_default']}")
    print(f"report: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
