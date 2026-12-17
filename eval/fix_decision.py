"""Task 10: the three agent fixes (agent version ag2) against Task 9's agent (ag1). No API call.

Usage:
    uv run python -m eval.fix_decision replay eval/reports/answers_20261217-113029.json
    uv run python -m eval.fix_decision decide --classic <answers v1> <answers v2> <answers p2>
        --previous eval/reports/answers_20261217-113029.json --agent <ag2 answers, dev>

The fixes (Task 9 report, section 9.1): 1a links follow only the appendix rows that fit the
question and keep one slot for the follow-up; 1b answer prompt a4t (a missing answer is "not found
in the passages", never "the documents do not regulate it" unless a passage says so); 1c tool
results r2 (the values the model tended to work out itself).

replay (before any API call), on the saved records of an ag1 run: the query cache holds every
question's understand step, so routes and retrieval are the same in an ag2 run.
1. Links: each question's retrieved context is rebuilt from its record and
   generation.corrective.follow_links runs on it as ag1 and as ag2 (the agent's own function).
   The ag1 replay must give the recorded links. For ag2: the questions whose links change, the
   slots freed, recall after the links and the Phụ lục 02/04 second hop after the links, against
   the development test sets' gold (with its evidence phrases).
2. Tool results: each calculation question's first answer rechecked (checks c3) with its tool
   results rendered as r2 instead of r1. The r1 recheck must give the recorded first-pass result.
Output: eval/reports/fix_replay_{timestamp}.json.

decide: the rule fixed in the Task 10 plan before the dry run.
A. Task 9's criteria 1-7 hold against classic (eval.agent_decision.decide, the follow-up judged
   on as Task 9 decided; no RAGAS, so criterion 8 is not judged).
B. Nothing is worse than Task 9's agent by more than one question: calculations right and tool
   calls right (1), the second hop in the final context (2), in-scope refused and full answers
   labelled partial (3), out-of-scope refused (4), checks passed on the common answers (5), route
   accuracy (6); recall after the links does not drop at all (it is deterministic), and the final
   context holds at most one gold unit fewer (the follow-up's query varies between runs).
   Criterion 7 is judged against classic only; against Task 9 it is reported.
C. p2-52 is not refused by any layer.
D. Fewer calculation answers need a repair (not a refusal, failed the first-pass checks).
E. Unmarked sentences in model-written answers that say the documents, the law or a regulation
   do not regulate or mention something (ABSENCE_CLAIM, accent-free; a sentence naming the
   passages, "đoạn", is left out): at most half of Task 9's count.
Which fix a failed condition reverts: 1a for criterion 2, C and criterion 7; 1b for criteria 3-5
and E; 1c for criterion 1 and D. When criterion 3, 4 or 5 fails, the questions that turn it name
the fix instead: a calculation-route question 1c, a question whose links differ from Task 9's 1a,
any other 1b. A failure of criterion 6 is a bug (the routes come from the cache): it stops.
Output: eval/reports/fix_decision_{timestamp}.json and a printed summary.

The second run (ag3, approved after ag2's run reverted all three fixes): ag2 without a4t, so it
carries 1a and 1c only (fixes_of: the switches that differ from ag1's). Conditions on a fix a
version does not carry are left out (E for ag3); the thresholds are the same. ag3 ships only if
every condition it is judged on holds; otherwise the default stays ag1 (RULES). Criterion 1 uses
eval.agent_metrics' calculation metric "asked" since then: the amount the question's wording asks
for, not always the first payment or the interest; ag1 and ag2 were rescored with it offline.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from eval.agent_decision import decide, over_hedged, records_of, refused
from eval.agent_metrics import (
    CALCULATION_METRIC,
    appendix_second_hop,
    cost_latency,
    recall_metrics,
    refusal_layer,
)
from retrieval.runtime import ROOT, git_info, now_vn, stamp
from retrieval.text_norm import nfc, remove_diacritics

REPORTS_DIR = ROOT / "eval" / "reports"
TARGET = "p2-52"  # the in-scope question Task 9's agent refused (report 9.1.1)
FIXES = ("1a_links", "1b_refusal_prompt", "1c_tool_results")
# ag2: each failed fix is reverted (the plan's rule). ag3: the second run ships only if every
# condition it is judged on holds, else the default stays ag1 (agreed before that run).
RULES = {"ag2": "per_fix", "ag3": "all_or_nothing"}
BASELINE_VERSION = "ag1"
MODEL_WRITTEN = ("answered", "repaired", "failed_checks", "refused_by_model")
LINK_SOURCES = ("appendix_link", "reference_link")
# E: a document, the law or a regulation as the subject of a negated "regulate/mention/state".
ABSENCE_CLAIM = re.compile(
    r"\b(van ban|thong tu|nghi dinh|luat|phap luat|quy dinh|tai lieu)\b[^.;:]{0,80}?"
    r"\b(khong|chua)\s+(co\s+(quy dinh\s+)?)?(quy dinh|de cap|neu|noi)\b"
)
PASSAGES = re.compile(r"\bdoan\b")
MARKER = re.compile(r"\[\d+\]")


def load(path: Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def fold(text: str) -> str:
    """Accent-free and lowercased, đ as d."""
    return remove_diacritics(nfc(text)).lower()


# --- shared measures --------------------------------------------------------------------------


def absence_claims(records: Sequence[dict[str, Any]]) -> list[dict[str, str]]:
    """E: the unmarked sentences of model-written answers that say the documents do not regulate
    or mention something (the module docstring). Sentences end at . ! ? before a space, or a line
    break."""
    found = []
    for r in records:
        if r.get("status") not in MODEL_WRITTEN:
            continue
        for sentence in re.split(r"(?<=[.!?])\s+|\n+", r.get("answer") or ""):
            if MARKER.search(sentence):
                continue
            folded = fold(sentence)
            if PASSAGES.search(folded) or not ABSENCE_CLAIM.search(folded):
                continue
            found.append({"id": r["id"], "sentence": sentence.strip()})
    return found


def needs_repair(record: dict[str, Any]) -> bool:
    """A first answer that is not a refusal and failed its first-pass checks (D)."""
    first = (record.get("outputs") or {}).get("first") or {}
    checks = (record.get("checks") or {}).get("first") or {}
    return bool(first) and first.get("answerability") != "none" and not checks.get("passed")


def calculation_repairs(records: Sequence[dict[str, Any]]) -> list[str]:
    return [r["id"] for r in records if r.get("expected_tool") and needs_repair(r)]


def _recall_rows(records: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """The population of eval.agent_metrics.recall_metrics: in-scope questions with gold."""
    rows = [r for r in records if r["type"] != "out_of_scope" and r.get("gold")]
    return [r for r in rows if r.get("context_gold_ranks")]


def _ranks(record: dict[str, Any], stage: str) -> list[int | None]:
    if stage == "links" and record.get("links_gold_ranks") is not None:
        return record["links_gold_ranks"]
    return record.get("context_gold_ranks") or []


def stage_recall(records: Sequence[dict[str, Any]], stage: str) -> dict[str, Any]:
    """Unrounded mean recall and gold units found at a stage ("links" or "final")."""
    rows = _recall_rows(records)
    per = [_ranks(r, stage) for r in rows]
    found = sum(1 for ranks in per for x in ranks if x is not None)
    mean = sum(sum(1 for x in ranks if x is not None) / len(ranks) for ranks in per if ranks)
    return {
        "questions": len(rows),
        "recall": mean / len(rows) if rows else None,
        "units_found": found,
        "units": sum(len(ranks) for ranks in per),
    }


def link_ids(record: dict[str, Any]) -> list[str]:
    """The blocks the links added (appendix and reference links), in order."""
    added = (record.get("corrective") or {}).get("added") or []
    return [b["chunk_id"] for b in added if b.get("source") in LINK_SOURCES]


def fixes_of(version: str) -> tuple[str, ...]:
    """The fixes an agent version carries: its switches that differ from ag1's."""
    from generation.agent import AGENT_VERSIONS  # here: it loads the agent's dependencies

    v, base = AGENT_VERSIONS[version], AGENT_VERSIONS[BASELINE_VERSION]
    carried = {
        "1a_links": (v.links, v.followup_slot) != (base.links, base.followup_slot),
        "1b_refusal_prompt": v.answer_prompt != base.answer_prompt,
        "1c_tool_results": v.tool_results != base.tool_results,
    }
    return tuple(fix for fix in FIXES if carried[fix])


# --- replay -----------------------------------------------------------------------------------


def _dev_gold() -> dict[str, list[dict[str, Any]]]:
    """Each development question's gold, with its evidence phrases (the run records drop them)."""
    from eval.retrieval import DEV_TESTSETS, load_questions

    gold = {}
    for path in DEV_TESTSETS:
        for q in load_questions(path):
            gold[q["id"]] = q["gold"]
    return gold


def replay(report: dict[str, Any]) -> dict[str, Any]:
    """Links (1a) and tool results (1c) of ag2 replayed on an ag1 run's records (docstring)."""
    from datetime import date

    from eval.metrics import gold_ranks
    from generation import corrective
    from generation.answer import AnswerOutput, check_answer, context_entry, context_from_entries
    from generation.prompts import render_chunk, render_tool_result
    from ingestion.metadata import load_metadata
    from retrieval.hybrid import RetrievalIndex
    from tools.articles import ArticleStore

    metadata = load_metadata()
    index = RetrievalIndex.load("structured", metadata=metadata)  # no embedder: no model loads
    store = ArticleStore.load(metadata=metadata)
    gold = _dev_gold()
    today = date.fromisoformat(report["timestamp"][:10])
    followup_on = bool(report["config"]["pipeline"].get("followup"))
    records = report["questions"]

    def extend(entries: list[dict[str, Any]], additions: Sequence[Any]) -> list[dict[str, Any]]:
        out = list(entries)
        for addition in additions:
            meta = dict(addition.meta)
            meta["added_by"] = addition.source
            out.append(context_entry(render_chunk(len(out) + 1, meta, addition.text, metadata,
                                                  today)))  # fmt: skip
        return out

    rows, ag1_records, ag2_records = [], [], []
    mismatches = []
    for r in records:
        corr = r.get("corrective") or {}
        if not corr or r.get("retrieved_k") is None:
            ag1_records.append(r)
            ag2_records.append(r)
            continue
        entries = r["context"][: r["retrieved_k"]]
        context = context_from_entries(entries, metadata)
        question, restored = r["question"], r["query"]["query"]
        allowed = index.allowed.get(r["mode"])
        add1, _ = corrective.follow_links(
            context, question, restored, index.nodes, allowed, store, fit=False
        )
        reserved = (
            corrective.FOLLOWUP_SLOTS if r["route"]["route"] == "documents" and followup_on else 0
        )
        add2, info = corrective.follow_links(
            context, question, restored, index.nodes, allowed, store, fit=True,
            budget=corrective.MAX_ADDED - reserved,
        )  # fmt: skip
        ids1, ids2 = [a.chunk_id for a in add1], [a.chunk_id for a in add2]
        if ids1 != link_ids(r):
            mismatches.append({"id": r["id"], "recorded": link_ids(r), "replayed": ids1})
        q_gold = gold.get(r["id"], [])
        ranks1 = gold_ranks(extend(entries, add1), q_gold, k=len(entries) + len(add1))
        ranks2 = gold_ranks(extend(entries, add2), q_gold, k=len(entries) + len(add2))
        if q_gold and ranks1 != r.get("links_gold_ranks"):
            mismatches.append({"id": r["id"], "recorded_ranks": r.get("links_gold_ranks"),
                               "replayed_ranks": ranks1})  # fmt: skip
        ag1_records.append(
            {**r, "links_gold_ranks": ranks1 if q_gold else r.get("links_gold_ranks")}
        )
        ag2_records.append(
            {**r, "links_gold_ranks": ranks2 if q_gold else r.get("links_gold_ranks")}
        )
        if ids1 != ids2:
            rows.append(
                {
                    "id": r["id"],
                    "route": r["route"]["route"],
                    "about_card": info["about_card"],
                    "ag1_links": ids1,
                    "ag2_links": ids2,
                    "followup_room_ag1": corrective.MAX_ADDED - len(ids1),
                    "followup_room_ag2": corrective.MAX_ADDED - len(ids2),
                    "links_gold_ranks_ag1": ranks1,
                    "links_gold_ranks_ag2": ranks2,
                }
            )

    calc_rows = []
    for r in records:
        if not r.get("expected_tool") or not r.get("tool_calls"):
            continue
        first = (r.get("outputs") or {}).get("first")
        if not first:
            continue
        output = AnswerOutput(**first)
        context = context_from_entries(r.get("context") or [], metadata)
        texts = [r["question"], r["query"]["query"]]
        r1 = [c["rendered"] for c in r["tool_calls"]]
        r2 = ["\n".join(render_tool_result(c["name"], c["args"], c["result"], "r2"))
              for c in r["tool_calls"]]  # fmt: skip
        checks1 = check_answer(output, context, texts, today, r1)
        checks2 = check_answer(output, context, texts, today, r2)
        recorded = bool((r.get("checks") or {}).get("first", {}).get("passed"))
        if checks1.passed != recorded:
            mismatches.append({"id": r["id"], "recorded_first_pass": recorded,
                               "replayed_first_pass": checks1.passed})  # fmt: skip
        refusal = output.answerability == "none"
        calc_rows.append(
            {
                "id": r["id"],
                "needed_repair": not refusal and not checks1.passed,
                "would_need_repair_with_r2": not refusal and not checks2.passed,
                "problems_with_r2": checks2.problems(),
            }
        )

    def recall_block(rs: Sequence[dict[str, Any]]) -> dict[str, Any]:
        links = stage_recall(rs, "links")
        return {
            "recall_after_links": round(links["recall"], 4)
            if links["recall"] is not None
            else None,
            "units_found_after_links": links["units_found"],
            "second_hop_after_links": appendix_second_hop(rs)["in_after_links"],
        }

    freed = [row for row in rows if row["followup_room_ag2"] > row["followup_room_ag1"]]
    return {
        "fidelity": {
            "mismatches": mismatches,
            "note": "the ag1 replay must reproduce the recorded links, their gold ranks and the "
            "first-pass checks; an empty list means it does",
        },
        "links": {
            "recorded": {
                "recall_after_links": recall_metrics(records)["recall_after_links"],
                "second_hop_after_links": appendix_second_hop(records)["in_after_links"],
            },
            "ag1_replay": recall_block(ag1_records),
            "ag2_replay": recall_block(ag2_records),
            "questions_whose_links_change": [row["id"] for row in rows],
            "documents_route_questions_given_room_for_the_followup": [
                row["id"]
                for row in rows
                if row["route"] == "documents"
                and row["followup_room_ag1"] == 0
                and row["followup_room_ag2"] > 0
            ],  # fmt: skip
            "slots_freed": sum(
                row["followup_room_ag2"] - row["followup_room_ag1"] for row in freed
            ),
            "rows": rows,
        },
        "tool_results": {
            "calculation_questions": len(calc_rows),
            "needed_repair_r1": [row["id"] for row in calc_rows if row["needed_repair"]],
            "would_need_repair_r2": [
                row["id"] for row in calc_rows if row["would_need_repair_with_r2"]
            ],
            "rows": calc_rows,
        },
    }


# --- decide -----------------------------------------------------------------------------------


def _area(record: dict[str, Any], previous: dict[str, dict[str, Any]]) -> str:
    """The fix a question that turns criterion 3, 4 or 5 falls under (module docstring)."""
    if (record.get("route") or {}).get("route") == "calculation":
        return "1c_tool_results"
    before = previous.get(record["id"])
    if before is not None and link_ids(before) != link_ids(record):
        return "1a_links"
    return "1b_refusal_prompt"


def _answered(record: dict[str, Any]) -> bool:
    return record.get("answerability") in ("full", "partial") and refusal_layer(record) is None


def _passed(record: dict[str, Any]) -> bool:
    return bool(((record.get("checks") or {}).get("final") or {}).get("passed"))


def turned(
    criterion: str, new: Sequence[dict[str, Any]], prev: Sequence[dict[str, Any]]
) -> list[str]:
    """The questions that got worse than Task 9's agent on criterion 3, 4 or 5."""
    by_prev = {r["id"]: r for r in prev}
    if criterion == "3":
        was = set(refused(prev, False)) | set(over_hedged(prev))
        now = set(refused(new, False)) | set(over_hedged(new))
        return sorted(now - was)
    if criterion == "4":
        return sorted(set(refused(prev, True)) - set(refused(new, True)))
    out = []
    for r in new:
        before = by_prev.get(r["id"])
        if r["type"] == "out_of_scope" or before is None:
            continue
        if _answered(before) and _passed(before) and _answered(r) and not _passed(r):
            out.append(r["id"])
    return sorted(out)


def judge(
    classic: Sequence[dict[str, Any]],
    prev: Sequence[dict[str, Any]],
    new: Sequence[dict[str, Any]],
    prev_day: str | None,
    new_day: str | None,
    version: str = "ag2",
) -> dict[str, Any]:
    """Conditions A-E on the fixes `version` carries, and the decision by its rule (RULES; the
    module docstring)."""
    carried, mode = fixes_of(version), RULES[version]
    a_new = decide(classic, new, new_day, followup_on=True)
    a_prev = decide(classic, prev, prev_day, followup_on=True)
    cn, cp = a_new["criteria"], a_prev["criteria"]
    conditions: dict[str, Any] = {}
    left_out: dict[str, str] = {}

    criteria_a = {k: v["holds"] for k, v in cn.items() if not k.startswith("8")}
    conditions["A_task9_criteria_against_classic"] = {
        "criteria": criteria_a,
        "holds": all(criteria_a.values()),
    }

    def row(name: str, value: Any, baseline: Any, holds: bool) -> dict[str, Any]:
        return {"name": name, version: value, "task9_agent": baseline, "holds": holds}

    links_new, links_prev = stage_recall(new, "links"), stage_recall(prev, "links")
    final_new, final_prev = stage_recall(new, "final"), stage_recall(prev, "final")
    c1n, c1p = cn["1_calculation"], cp["1_calculation"]
    hop_n = cn["2_appendix_and_recall"]["agent_second_hop"]["final"]
    hop_p = cp["2_appendix_and_recall"]["agent_second_hop"]["final"]
    c3n, c3p = cn["3_in_scope_refusals_and_partial"], cp["3_in_scope_refusals_and_partial"]
    c5n, c5p = cn["5_checks_on_common_answers"], cp["5_checks_on_common_answers"]
    routes_n = cn["6_route_accuracy"]["accuracy"]
    routes_p = cp["6_route_accuracy"]["accuracy"]
    n_questions = len(new)
    b = {
        "1": [
            row("calculations right", c1n["agent_correct"], c1p["agent_correct"],
                c1n["agent_correct"] >= c1p["agent_correct"] - 1),
            row("tool calls right", c1n["agent_tool_calls_correct"],
                c1p["agent_tool_calls_correct"],
                c1n["agent_tool_calls_correct"] >= c1p["agent_tool_calls_correct"] - 1),
        ],
        "2": [
            row("second hop in the final context", hop_n, hop_p, hop_n >= hop_p - 1),
            row("recall after the links (no drop)", links_new["recall"], links_prev["recall"],
                (links_new["recall"] or 0.0) >= (links_prev["recall"] or 0.0) - 1e-9),
            row("gold units in the final context", final_new["units_found"],
                final_prev["units_found"],
                final_new["units_found"] >= final_prev["units_found"] - 1),
        ],
        "3": [
            row("in-scope refused", len(c3n["agent_refused"]), len(c3p["agent_refused"]),
                len(c3n["agent_refused"]) <= len(c3p["agent_refused"]) + 1),
            row("full answers labelled partial", c3n["agent_over_hedged"],
                c3p["agent_over_hedged"], c3n["agent_over_hedged"] <= c3p["agent_over_hedged"] + 1),
        ],
        "4": [
            row("out-of-scope refused", cn["4_out_of_scope_refused"]["agent"],
                cp["4_out_of_scope_refused"]["agent"],
                cn["4_out_of_scope_refused"]["agent"]
                >= cp["4_out_of_scope_refused"]["agent"] - 1),
        ],
        "5": [
            row("checks passed on the common answers", c5n["agent_passed"], c5p["agent_passed"],
                c5n["agent_passed"] >= c5p["agent_passed"] - 1),
        ],
        "6": [
            row("route accuracy", routes_n, routes_p,
                (routes_n or 0.0) >= (routes_p or 0.0) - 1.0 / max(n_questions, 1) - 1e-9),
        ],
    }  # fmt: skip
    cost_n, cost_p = cost_latency(new), cost_latency(prev)
    conditions["B_against_task9_agent"] = {
        "by_criterion": b,
        "criterion_7_reported": {
            f"{version}_cost_without_query_usd": cost_n["cost_per_question_without_query_usd"],
            "task9_cost_without_query_usd": cost_p["cost_per_question_without_query_usd"],
            f"{version}_p50_minus_query_ms": cost_n["latency_ms"]["total_minus_query"]["p50"],
            "task9_p50_minus_query_ms": cost_p["latency_ms"]["total_minus_query"]["p50"],
        },
        "holds": all(x["holds"] for rows in b.values() for x in rows),
    }
    if "1a_links" in carried:
        target = next((r for r in new if r["id"] == TARGET), None)
        layer = refusal_layer(target) if target is not None else "missing"
        conditions["C_p2_52_not_refused"] = {
            "layer": layer,
            "holds": target is not None and not layer,
        }
    else:
        left_out["C_p2_52_not_refused"] = "the version does not carry 1a"
    if "1c_tool_results" in carried:
        rep_n, rep_p = calculation_repairs(new), calculation_repairs(prev)
        conditions["D_fewer_calculation_repairs"] = {
            version: rep_n,
            "task9_agent": rep_p,
            "holds": len(rep_n) < len(rep_p),
        }
    else:
        left_out["D_fewer_calculation_repairs"] = "the version does not carry 1c"
    claims_n, claims_p = absence_claims(new), absence_claims(prev)
    claims = {
        version: len(claims_n),
        "task9_agent": len(claims_p),
        "at_most": len(claims_p) // 2,
        "holds": len(claims_n) <= len(claims_p) // 2,
        f"sentences_{version}": claims_n,
        "sentences_task9_agent": claims_p,
    }
    if "1b_refusal_prompt" in carried:
        conditions["E_absence_claims_halved"] = claims
    else:
        left_out["E_absence_claims_halved"] = "the version keeps a3t; reported, not judged"

    by_prev = {r["id"]: r for r in prev}
    by_new = {r["id"]: r for r in new}
    revert: dict[str, list[str]] = {fix: [] for fix in FIXES}

    def failed(key: str) -> bool:
        return not criteria_a.get(key, True) or not all(x["holds"] for x in b.get(key[0], []))

    def holds(name: str) -> bool:
        return conditions.get(name, {"holds": True})["holds"]

    keys = {k[0]: k for k in criteria_a}
    stop = None
    if failed(keys["6"]):
        stop = "criterion 6 failed: the routes come from the query cache, so this is a bug"
    if failed(keys["1"]) or not holds("D_fewer_calculation_repairs"):
        revert["1c_tool_results"].append("criterion 1 or D")
    if failed(keys["2"]) or not criteria_a[keys["7"]] or not holds("C_p2_52_not_refused"):
        revert["1a_links"].append("criterion 2, 7 or C")
    if not holds("E_absence_claims_halved"):
        revert["1b_refusal_prompt"].append("E")
    turned_by: dict[str, Any] = {}
    for c in ("3", "4", "5"):
        if failed(keys[c]):
            ids = turned(c, new, prev)
            areas = {i: _area(by_new[i], by_prev) for i in ids if i in by_new}
            turned_by[c] = areas
            for fix in set(areas.values()) or {"1b_refusal_prompt"}:
                revert[fix].append(f"criterion {c}")
    failing = [name for name, cond in conditions.items() if not cond["holds"]]
    if mode == "all_or_nothing":
        reverted = list(carried) if failing else []
    else:
        reverted = [fix for fix, why in revert.items() if why]
    if stop:
        ship, decision = None, stop
    elif not reverted:
        ship, decision = version, f"every condition holds: {version} becomes the default"
    elif mode == "all_or_nothing" or set(reverted) >= set(carried):
        ship = BASELINE_VERSION
        decision = (
            ", ".join(failing) + f" failed: {version} does not ship and the default stays "
            f"{BASELINE_VERSION}, Task 9's agent"
        )
    else:
        ship = None
        decision = (
            "revert " + ", ".join(reverted) + f": the default becomes {version} without them "
            "(no second run unless approved)"
        )
    return {
        "version": version,
        "rule_mode": mode,
        "fixes_judged": list(carried),
        "conditions": conditions,
        "left_out": left_out,
        "reported_only": {} if "1b_refusal_prompt" in carried else {"E_absence_claims": claims},
        "turned_by": turned_by,
        "revert": {fix: why for fix, why in revert.items() if why},
        "stop": stop,
        "ship": ship,
        "decision": decision,
        "task9_criteria_recomputed": {k: v["holds"] for k, v in cp.items()},
    }


# --- CLI --------------------------------------------------------------------------------------


def _write(report: dict[str, Any], prefix: str, reports_dir: Path) -> Path:
    reports_dir.mkdir(parents=True, exist_ok=True)
    path = reports_dir / f"{prefix}_{stamp()}.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return path


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p_replay = sub.add_parser("replay", help="ag2's links and tool results on an ag1 run")
    p_replay.add_argument("report", type=Path)
    p_decide = sub.add_parser("decide", help="the Task 10 rule: keep or revert each fix")
    p_decide.add_argument("--classic", type=Path, nargs="+", required=True)
    p_decide.add_argument("--previous", type=Path, required=True)
    p_decide.add_argument("--agent", type=Path, required=True)
    for p in (p_replay, p_decide):
        p.add_argument("--reports-dir", type=Path, default=REPORTS_DIR)
    args = parser.parse_args(argv)

    base = {"timestamp": now_vn().isoformat(timespec="seconds"), "git": git_info()}
    if args.command == "replay":
        report = load(args.report)
        result = replay(report)
        out = {"experiment": "fix_replay", **base, "input": args.report.name, **result}
        path = _write(out, "fix_replay", args.reports_dir)
        links, tools = result["links"], result["tool_results"]
        print(f"fidelity mismatches: {len(result['fidelity']['mismatches'])}")
        print(f"links recorded: {links['recorded']}")
        print(f"links ag1 replay: {links['ag1_replay']}")
        print(f"links ag2 replay: {links['ag2_replay']}")
        print(f"questions whose links change: {links['questions_whose_links_change']}")
        print("documents-route questions given room for the follow-up: "
              f"{links['documents_route_questions_given_room_for_the_followup']}")  # fmt: skip
        print(f"calculation answers needing a repair: r1 {len(tools['needed_repair_r1'])}"
              f" {tools['needed_repair_r1']}; with r2 {len(tools['would_need_repair_r2'])}"
              f" {tools['would_need_repair_r2']}")  # fmt: skip
        print(f"report: {path}")
        return 0

    classic_reports = [load(p) for p in args.classic]
    previous, agent = load(args.previous), load(args.agent)
    version = agent["config"]["pipeline"].get("agent_version")
    if version not in RULES:
        raise SystemExit(f"--agent must be a run of {', '.join(RULES)}, not {version!r}")
    result = judge(
        records_of(classic_reports),
        previous["questions"],
        agent["questions"],
        previous["timestamp"][:10],
        agent["timestamp"][:10],
        version=version,
    )
    rule = (
        "fixed in the Task 10 plan before the dry run, with your two amendments (recall after "
        "the links; the final context may lose one gold unit)"
    )
    if RULES[version] == "all_or_nothing":
        rule += (
            "; for the second run, agreed before it: the conditions on the fixes it carries, the "
            "same thresholds, and it ships only if every one holds, else ag1 stays"
        )
    out = {
        "experiment": "fix_decision",
        **base,
        "rule": rule + " (see this module's docstring)",
        "calculation_metric": CALCULATION_METRIC,
        "inputs": {
            "classic": [p.name for p in args.classic],
            "previous": args.previous.name,
            "agent": args.agent.name,
        },
        **result,
    }
    path = _write(out, "fix_decision", args.reports_dir)
    print(f"{version}: fixes judged {result['fixes_judged']}, rule {result['rule_mode']}"
          f", calculation metric {CALCULATION_METRIC!r}")  # fmt: skip
    for name, cond in result["conditions"].items():
        print(f"{name:<36} holds={cond['holds']}")
    for name, why in result["left_out"].items():
        print(f"{name:<36} left out: {why}")
    for key, rows in result["conditions"]["B_against_task9_agent"]["by_criterion"].items():
        for row in rows:
            print(f"  B{key} {row['name']:<40} {version}={row[version]}"
                  f" task9={row['task9_agent']} holds={row['holds']}")  # fmt: skip
    print(f"revert: {result['revert'] or 'nothing'}")
    print(f"decision: {result['decision']}")
    print(f"report: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
