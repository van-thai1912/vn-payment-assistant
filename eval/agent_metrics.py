"""Metrics of the agent's answers reports (Task 9), all computed from saved records, no API call.

- route accuracy: the understand step's route against the route the labels imply (out_of_scope
  for an out-of-scope question, calculation for one with expected_tool, documents otherwise), with
  a confusion table, and the tool hint on the calculation questions;
- tool-call accuracy: the first tool call the agent ran, against expected_tool and expected_args.
  Numbers compare as Decimal(str(value)) (18 equals 18.0); an as_of equal to the run's day counts
  as absent, since the tool's default is today;
- calculation correctness: the amount(s) the question asks for, found in the answer as an amount
  of money, read with the number check's own extraction. Since Task 10 (CALCULATION_METRIC
  "asked") the amount is read from the question's wording (asked_quantities: the first payment,
  the interest or the total); a question it cannot read, and a limit check, keep Task 9's
  eval.reference_calc.headline_amounts (the first payment of a loan, the interest of a deposit,
  the limit and the amount left of a wallet limit);
- context recall of the gold units at three points: the retrieved chunks (top 8), after the link
  following, and after the graded follow-up (the final context), overall and on the questions
  where each step added blocks; and the Phụ lục 02/04 gold (the appendix second hop);
- corrective activity: rounds (0 or 1) and added blocks per question, by source; the grader's
  verdicts and its latency;
- refusal layers: for each question, the first layer that refuses it: the route, the gate (its
  recorded decision, on the documents route only), or the model (answerability "none");
- cost and latency per question, also without the query step (whose cache state differs between
  runs), and without the query step and the graded follow-up (the grade call and its retrieval).
Classic records (no route, no tool calls) get the layers, recall, cost and latency too, so the
decision script (eval.agent_decision) can compare the two pipelines with the same functions.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Sequence
from decimal import Decimal, InvalidOperation
from typing import Any

from eval.metrics import percentile
from eval.reference_calc import headline_amounts
from guardrails.number_check import extract_numbers
from retrieval.text_norm import fold_tones, nfc

ROUTES = ("documents", "calculation", "out_of_scope")
LAYERS = ("route", "gate", "model")
SOURCES = ("appendix_link", "reference_link", "followup")


def _rate(num: int, den: int) -> float | None:
    return round(num / den, 4) if den else None


def expected_route(record: dict[str, Any]) -> str:
    if record["type"] == "out_of_scope":
        return "out_of_scope"
    if record.get("expected_tool"):
        return "calculation"
    return "documents"


# --- routes and tools -------------------------------------------------------------------------


def route_metrics(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    rows = [r for r in records if (r.get("route") or {}).get("route")]
    confusion: dict[str, dict[str, int]] = {}
    wrong = []
    for r in rows:
        want, got = expected_route(r), r["route"]["route"]
        confusion.setdefault(want, {}).setdefault(got, 0)
        confusion[want][got] += 1
        if want != got:
            wrong.append({"id": r["id"], "expected": want, "got": got})
    calc = [r for r in rows if r.get("expected_tool") and r["route"]["route"] == "calculation"]
    hint_ok = [r["id"] for r in calc if r["route"].get("tool") == r["expected_tool"]]
    correct = len(rows) - len(wrong)
    return {
        "questions": len(rows),
        "correct": correct,
        "accuracy": _rate(correct, len(rows)),
        "confusion": confusion,
        "wrong": wrong,
        "tool_hint": {"calculation_routed": len(calc), "correct": len(hint_ok)},
    }


def _number(value: Any) -> Decimal | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    try:
        return Decimal(str(value))
    except InvalidOperation:
        return None


def same_args(expected: dict[str, Any], got: dict[str, Any], run_day: str | None) -> bool:
    """expected_args against a call's arguments (see the module docstring)."""
    got = dict(got)
    if "as_of" not in expected and run_day is not None and got.get("as_of") == run_day:
        got.pop("as_of")
    if set(expected) != set(got):
        return False
    for key, want in expected.items():
        have = got[key]
        a, b = _number(want), _number(have)
        if a is not None or b is not None:
            if a is None or b is None or a != b:
                return False
        elif want != have:
            return False
    return True


def tool_call_metrics(records: Sequence[dict[str, Any]], run_day: str | None) -> dict[str, Any]:
    calc = [r for r in records if r.get("expected_tool")]
    rows = []
    for r in calc:
        calls = r.get("tool_calls") or []
        first = calls[0] if calls else None
        tool_ok = first is not None and first["name"] == r["expected_tool"]
        args_ok = tool_ok and same_args(r["expected_args"], first["args"], run_day)
        rows.append(
            {
                "id": r["id"],
                "expected_tool": r["expected_tool"],
                "called": first["name"] if first else None,
                "tool_ok": tool_ok,
                "args_ok": args_ok,
                "args": first["args"] if first else None,
                "calls": len(calls),
            }
        )
    others = [r for r in records if not r.get("expected_tool") and r.get("tool_calls")]
    both = sum(1 for row in rows if row["args_ok"])
    return {
        "questions": len(rows),
        "tool_correct": sum(1 for row in rows if row["tool_ok"]),
        "tool_and_args_correct": both,
        "accuracy": _rate(both, len(rows)),
        "no_call": [row["id"] for row in rows if row["called"] is None],
        "wrong": [row for row in rows if not row["args_ok"]],
        "calls_on_other_questions": [r["id"] for r in others],
    }


def answer_amounts(text: str) -> list[float]:
    return [m.value for m in extract_numbers(text or "") if m.kind == "money"]


# What a loan or deposit question asks for, read from its own wording (Task 10). Each "bao nhiêu"
# is read on its own: "bao nhiêu (tiền) lãi" asks for the interest; otherwise the words before it,
# back to the previous punctuation or "bao nhiêu", name the amount by the first cue that matches,
# in this order: "cả gốc lẫn lãi" (the total), "lãi" but not "lãi suất" (the interest), "tổng
# cộng" (the total), "kỳ đầu", "mỗi tháng", "một tháng" and the like (the first payment). A question
# none of them reads, and every limit check (it asks whether an amount fits), keeps
# eval.reference_calc.headline_amounts.
CALCULATION_METRIC = "asked"  # Task 9 used "headline": the first payment, or the interest
ASKED_FIELDS = {
    "calc_installment": {
        "first": "first_payment",
        "interest": "total_interest",
        "total": "total_payment",
    },
    "calc_savings_interest": {"interest": "interest", "total": "total_at_maturity"},
}
_HOW_MUCH = re.compile(r"bao nhiêu")
# Everything up to the last clause break; a "." or "," between digits (15.000.000, 9,6%) is none.
_CLAUSE_START = re.compile(r".*(?:[?!;:]|(?<!\d)[.,]|[.,](?!\d))", re.DOTALL)
_INTEREST_AFTER = re.compile(r"\s*(tiền\s+)?lãi\b(?!\s+suất)")
_ASKED_CUES = (
    ("total", re.compile(r"(cả|gồm)\s+gốc\s+(lẫn|và)\s+lãi|gốc\s+lẫn\s+lãi")),
    ("interest", re.compile(r"\blãi\b(?!\s+suất)")),
    ("total", re.compile(r"tổng cộng|tổng số tiền")),
    (
        "first",
        re.compile(
            r"\b(kỳ|kì|tháng) đầu|\bmỗi (tháng|kỳ|kì)|\bmột (tháng|kỳ|kì)\b|\bh[ằà]ng tháng"
        ),
    ),
)


def asked_quantities(question: str) -> list[str]:
    """The amounts a question asks for, in its order: "first", "interest" or "total"."""
    text = fold_tones(nfc(question).lower())
    asked: list[str] = []
    start = 0
    for m in _HOW_MUCH.finditer(text):
        before = _CLAUSE_START.sub("", text[start : m.start()])
        start = m.end()
        if _INTEREST_AFTER.match(text, m.end()):
            kind = "interest"
        else:
            kind = next((k for k, cue in _ASKED_CUES if cue.search(before)), None)
        if kind and kind not in asked:
            asked.append(kind)
    return asked


def asked_amounts(record: dict[str, Any]) -> list[int]:
    """The expected_result amounts a calculation question asks for (CALCULATION_METRIC). The
    wording is the accented question (question_accented for a question typed without
    diacritics)."""
    tool, result = record["expected_tool"], record["expected_result"]
    fields = ASKED_FIELDS.get(tool, {})
    question = record.get("question_accented") or record.get("question") or ""
    asked = [kind for kind in asked_quantities(question) if kind in fields]
    if not asked:
        return headline_amounts(tool, result)
    return [result[fields[kind]] for kind in asked]


def calculation_metrics(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    rows = []
    for r in records:
        if not r.get("expected_tool") or not r.get("expected_result"):
            continue
        wanted = asked_amounts(r)
        found = answer_amounts(r.get("answer") or "")
        hits = [a for a in wanted if any(abs(m - a) < 0.5 for m in found)]
        rows.append(
            {
                "id": r["id"],
                "tool": r["expected_tool"],
                "main_numbers": wanted,
                "found": hits,
                "correct": len(hits) == len(wanted),
            }
        )
    correct = [row["id"] for row in rows if row["correct"]]
    return {
        "metric": CALCULATION_METRIC,
        "questions": len(rows),
        "correct": len(correct),
        "rate": _rate(len(correct), len(rows)),
        "by_tool": {
            tool: {
                "questions": sum(1 for row in rows if row["tool"] == tool),
                "correct": sum(1 for row in rows if row["tool"] == tool and row["correct"]),
            }
            for tool in sorted({row["tool"] for row in rows})
        },
        "missed": [row for row in rows if not row["correct"]],
    }


# --- context ----------------------------------------------------------------------------------


def _recall(ranks: Sequence[int | None]) -> float:
    return sum(1 for x in ranks if x is not None) / len(ranks) if ranks else 0.0


def _stage_ranks(record: dict[str, Any], stage: str) -> list[int | None]:
    """Gold ranks at a stage; records without the stage fields fall back to the final ranks."""
    key = {"retrieval": "retrieval_gold_ranks", "links": "links_gold_ranks"}.get(stage)
    if key and record.get(key) is not None:
        return record[key]
    return record.get("context_gold_ranks") or []


def recall_metrics(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    rows = [r for r in records if r["type"] != "out_of_scope" and r.get("gold")]
    rows = [r for r in rows if r.get("context_gold_ranks")]

    def mean(group: Sequence[dict[str, Any]], stage: str) -> float | None:
        if not group:
            return None
        return round(sum(_recall(_stage_ranks(r, stage)) for r in group) / len(group), 4)

    def subset(name: str, before: str, after: str, test: Any) -> dict[str, Any]:
        group = [r for r in rows if test(r)]
        gained = sum(
            sum(1 for x in _stage_ranks(r, after) if x is not None)
            - sum(1 for x in _stage_ranks(r, before) if x is not None)
            for r in group
        )
        return {
            "questions": len(group),
            "ids": [r["id"] for r in group],
            f"recall_before_{name}": mean(group, before),
            f"recall_after_{name}": mean(group, after),
            "gold_units_gained": gained,
        }

    def corrective(r: dict[str, Any]) -> dict[str, Any]:
        return r.get("corrective") or {}

    return {
        "questions": len(rows),
        "recall_retrieved": mean(rows, "retrieval"),
        "recall_after_links": mean(rows, "links"),
        "recall_final": mean(rows, "final"),
        "where_links_added": subset(
            "links",
            "retrieval",
            "links",
            lambda r: corrective(r).get("after_links_k", 0) > corrective(r).get("retrieved_k", 0),
        ),
        "where_followup_added": subset(
            "followup",
            "links",
            "final",
            lambda r: corrective(r).get("final_k", 0) > corrective(r).get("after_links_k", 0),
        ),
    }


def appendix_second_hop(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """The questions with Phụ lục 02/04 gold: is every such unit in the retrieved chunks, in the
    context after the links, and in the final context?"""
    rows = []
    for r in records:
        gold = r.get("gold") or []
        idx = [i for i, g in enumerate(gold) if str(g.get("appendix")) in ("02", "04")]
        if not idx or not r.get("context_gold_ranks"):
            continue
        retrieved, links = _stage_ranks(r, "retrieval"), _stage_ranks(r, "links")
        final = r["context_gold_ranks"]
        rows.append(
            {
                "id": r["id"],
                "in_retrieved": all(retrieved[i] is not None for i in idx),
                "in_after_links": all(links[i] is not None for i in idx),
                "in_final": all(final[i] is not None for i in idx),
            }
        )
    return {
        "questions": len(rows),
        "in_retrieved": sum(1 for row in rows if row["in_retrieved"]),
        "in_after_links": sum(1 for row in rows if row["in_after_links"]),
        "in_final": sum(1 for row in rows if row["in_final"]),
        "rows": rows,
    }


def corrective_metrics(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    rows = [r for r in records if r.get("corrective")]
    added: Counter = Counter()
    per_question = []
    for r in rows:
        blocks = r["corrective"].get("added") or []
        per_question.append(len(blocks))
        added.update(b["source"] for b in blocks)
    graded = [r for r in rows if (r["corrective"].get("followup") or {}).get("ran")]
    grade_ms = [r["timings_ms"]["grade"] for r in graded if "grade" in r.get("timings_ms", {})]
    own_ms = [followup_ms(r) for r in graded]
    verdicts = Counter(str(r["corrective"]["followup"].get("complete")) for r in graded)
    return {
        "questions": len(rows),
        "rounds": dict(Counter(r["corrective"].get("rounds", 0) for r in rows)),
        "added_blocks": {
            "total": sum(per_question),
            "mean_per_question": round(sum(per_question) / len(rows), 3) if rows else None,
            "max_per_question": max(per_question) if per_question else None,
            "by_source": {s: added.get(s, 0) for s in SOURCES},
        },
        "followup": {
            "graded": len(graded),
            "verdicts": dict(verdicts),
            "errors": sum(1 for r in graded if r["corrective"]["followup"].get("error")),
            "grade_ms": {"p50": percentile(grade_ms, 50), "p95": percentile(grade_ms, 95)}
            if grade_ms
            else None,
            # the grade call plus the retrieval it asked for, when it asked for one
            "followup_ms": {"p50": percentile(own_ms, 50), "p95": percentile(own_ms, 95)}
            if own_ms
            else None,
        },
    }


# --- refusals, cost, latency ------------------------------------------------------------------


def refusal_layer(record: dict[str, Any]) -> str | None:
    """The first layer that refuses the question: route, gate or model; None when answered."""
    if record["status"] == "refused_by_route":
        return "route"
    gate = record.get("gate") or {}
    if gate.get("would_refuse") and gate.get("route_gated", True):
        return "gate"
    if record.get("answerability") == "none":
        return "model"
    return None


def refusal_layers(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    oos = [r for r in records if r["type"] == "out_of_scope"]
    inside = [r for r in records if r["type"] != "out_of_scope"]

    def tally(group: Sequence[dict[str, Any]]) -> dict[str, Any]:
        layers = {r["id"]: refusal_layer(r) for r in group}
        return {
            "questions": len(group),
            "refused": sum(1 for v in layers.values() if v),
            "by_first_layer": {
                layer: sum(1 for v in layers.values() if v == layer) for layer in LAYERS
            },  # fmt: skip
            "per_question": layers,
        }

    return {"out_of_scope": tally(oos), "in_scope": tally(inside)}


def stage_cost(record: dict[str, Any], stage: str) -> float:
    by_stage = (record.get("usage") or {}).get("by_stage") or {}
    return float((by_stage.get(stage) or {}).get("cost_usd", 0.0))


def followup_ms(record: dict[str, Any]) -> float:
    """The graded follow-up's own time in a record: the grade call and the retrieval it asked for.
    A configuration without the follow-up makes neither."""
    timings = record.get("timings_ms") or {}
    followup = (record.get("corrective") or {}).get("followup") or {}
    return float(timings.get("grade") or 0.0) + float(followup.get("retrieval_ms") or 0.0)


def cost_latency(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Cost and latency per question; also without the query step (whose cache state differs
    between runs), and without the query step and the graded follow-up (the configuration with
    the follow-up off: its answers still had the follow-up's chunks, which only the answer
    stage's own figures would show)."""
    costs = [float((r.get("usage") or {}).get("cost_usd", 0.0)) for r in records]
    no_query = [c - stage_cost(r, "query") for c, r in zip(costs, records, strict=True)]
    no_followup = [c - stage_cost(r, "grade") for c, r in zip(no_query, records, strict=True)]
    timed = [r for r in records if "total" in r.get("timings_ms", {})]
    totals = [r["timings_ms"]["total"] for r in timed]
    minus = [r["timings_ms"]["total"] - r["timings_ms"].get("query", 0.0) for r in timed]
    minus_grade = [
        m - float(r["timings_ms"].get("grade") or 0.0) for m, r in zip(minus, timed, strict=True)
    ]
    minus_followup = [m - followup_ms(r) for m, r in zip(minus, timed, strict=True)]
    stages: dict[str, Any] = {}
    for stage in ("query", "retrieve", "correct", "grade", "tools", "answer", "repair"):
        values = [r["timings_ms"][stage] for r in records if stage in r.get("timings_ms", {})]
        if values:
            stages[stage] = {"n": len(values), "p50": percentile(values, 50),
                             "p95": percentile(values, 95)}  # fmt: skip
    n = len(records)

    def spread(values: Sequence[float]) -> dict[str, Any]:
        return {"p50": percentile(values, 50), "p95": percentile(values, 95)}

    return {
        "questions": n,
        "cost_per_question_usd": round(sum(costs) / n, 6) if n else None,
        "cost_per_question_without_query_usd": round(sum(no_query) / n, 6) if n else None,
        "cost_per_question_without_query_and_followup_usd": round(sum(no_followup) / n, 6)
        if n
        else None,
        "total_usd": round(sum(costs), 6),
        "latency_ms": {
            "total": spread(totals),
            "total_minus_query": spread(minus),
            "total_minus_query_and_grade": spread(minus_grade),
            "total_minus_query_and_followup": spread(minus_followup),
            "stages": stages,
        },
    }


def agent_metrics(records: Sequence[dict[str, Any]], run_day: str | None) -> dict[str, Any]:
    return {
        "routes": route_metrics(records),
        "tool_calls": tool_call_metrics(records, run_day),
        "calculation": calculation_metrics(records),
        "recall": recall_metrics(records),
        "appendix_second_hop": appendix_second_hop(records),
        "corrective": corrective_metrics(records),
        "refusal_layers": refusal_layers(records),
        "cost_latency": cost_latency(records),
    }
