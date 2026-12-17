"""Answer evaluation on test set v1: the query step, both refusal levels, citations and numbers,
context recall, latency and cost. No LLM judges anything here (RAGAS is eval/ragas_eval.py).

Usage (--pipeline defaults to generation.answer.DEFAULT_PIPELINE, the agent since Task 9):
    uv run python -m eval.answer_eval                       # dry run: 5 questions of 5 types
                                      # (the agent's adds a check_limit, an installment and an
                                      # appendix question when the test sets have them)
    uv run python -m eval.answer_eval --dev --full          # the development set, v1 + v2 + p2
    uv run python -m eval.answer_eval --pipeline classic --full    # classic, all 50 of v1
    uv run python -m eval.answer_eval --limit 10            # the first 10 questions
    uv run python -m eval.answer_eval --full                # all 50 questions of v1
    uv run python -m eval.answer_eval --answer-effort low   # the effort comparison
    uv run python -m eval.answer_eval --prompt a3           # an answer prompt version
    uv run python -m eval.answer_eval --dev --agent-version ag2 --ids p2-52,q45
                                      # an agent version (Task 10); --ids adds those questions
                                      # to the dry run
    uv run python -m eval.answer_eval --rescore eval/reports/answers_<ts>.json [--testset …]
    uv run python -m eval.answer_eval --compare <report A> <report B>
    uv run python -m eval.answer_eval --testset eval/testset/questions_v2.jsonl --full \
        --max-cost 0.50 --estimate-from eval/reports/answers_<v1 full run>.json

--rescore reruns the current checks (generation.answer.CHECKS_VERSION) on a report's saved outputs
with no API call and writes answers_<ts>_rescored-<checks version>.json (--suffix to change it). It
never overwrites a report: the RAGAS reports record the sha256 of the answers they scored. Given
--testset explicitly, it also recomputes each question's gold ranks in its saved context from
that test set (after a review changed some gold) and records the test set's sha256.

--compare prints, for two runs: the prompt and effort, over-hedging (answers labelled partial
among the in-scope questions that are not of type partial), partial questions labelled partial,
out-of-scope questions refused, checks passed, latency, cost, and the questions whose
answerability changed from A to B.

Every question goes through the answer step with the gate off (AnswerPipeline.answer(gate=False))
and the gate's decision is recorded beside it, so both refusal levels are measured. Questions run
4 at a time; the request limiter keeps at most 4 requests in flight (2 after repeated 429s).

Cost: a dry run writes estimate_full_run (its mean cost per question × the size of the test set).
A larger run starts only when its estimate, from the latest dry run (or from the report named by
--estimate-from: its mean cost per question), is within --max-cost (default $1), and it stops
submitting questions once its spend passes the cap. The held-out test set v2 has no dry run: its
runs are estimated from the v1 full run of the same prompt (--estimate-from), and the report
records the source.

Output: eval/reports/answers_{timestamp}.json with the config, git commit and timestamp, each
question's query step, context (chunk ids, metadata and the text the model saw), model outputs
(first and repaired), answer, citations, checks, gate decision, usage and timings, and the metrics.
RAGAS reads this file; nothing is regenerated.

Metrics:
- query step: diacritics restored on the no_diacritics questions (exact match with
  question_accented after normalization, and a character score: 1 − Levenshtein / longer length);
  accented questions left unchanged; mode accuracy against the labels, with a confusion table;
- refusals: out-of-scope questions refused by the gate, by the model, and by either; in-scope
  questions answered; partial questions labelled partial; statuses;
- citations, on the first pass and after the repair: quotes found, markers in range, sentences with
  a marker, consistent article references, numbers supported, and the pass rates;
- recall of gold units in the 8 context chunks (eval.metrics.gold_ranks, k=8);
- latency p50/p95 per stage (the answer call alone and answer + repair included) and cost.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from collections.abc import Sequence
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import date
from pathlib import Path
from typing import Any

from eval.agent_metrics import agent_metrics, expected_route
from eval.metrics import gold_ranks, percentile
from eval.retrieval import (
    QUESTION_TYPES,
    TESTSET_PATH,
    add_end_of_phase,
    add_testset_args,
    dump_report,
    load_testsets,
    testset_paths,
    testset_record,
)
from generation.agent import AGENT_VERSIONS
from generation.answer import (
    CHECKS_VERSION,
    DEFAULT_PIPELINE,
    PIPELINES,
    AnswerOutput,
    AnswerPipeline,
    AnswerResult,
    build_sources,
    check_answer,
    citation_flags,
    context_from_entries,
    load_pipeline,
    settle,
    tool_sources,
)
from generation.llm import LIMITER, LLM_PACKAGES, model_info
from generation.prompts import (
    ANSWER_PROMPT_VERSIONS,
    GRADE_PROMPT_VERSION,
    QUERY_PROMPT_VERSION,
    UNDERSTAND_PROMPT_VERSION,
    agent_prompt_hash,
    prompt_hash,
)
from generation.settings import get_settings
from ingestion.metadata import load_metadata
from retrieval.runtime import PACKAGES, ROOT, device_report, git_info, now_vn, package_versions
from retrieval.text_norm import normalize_index_text

REPORTS_DIR = ROOT / "eval" / "reports"
DRY_RUN_TYPES = ("lookup", "temporal", "false_premise", "partial", "out_of_scope")
CONTEXT_K = 8
DEFAULT_MAX_COST = 1.0
FALLBACK_COST_PER_QUESTION = 0.01  # used only when no dry-run report exists yet
STAGES = ("query", "retrieve", "answer", "checks", "repair", "total")
EXPECTED_ANSWERABILITY = {"out_of_scope": "none", "partial": "partial"}  # others: "full"


# --- selection --------------------------------------------------------------------------------


def typed_sample(
    questions: Sequence[dict[str, Any]], types: Sequence[str] = DRY_RUN_TYPES
) -> list[dict[str, Any]]:
    """The first question of each type, in test-set order."""
    picked = []
    for qtype in types:
        first = next((q for q in questions if q["type"] == qtype), None)
        if first is not None:
            picked.append(first)
    return sorted(picked, key=lambda q: questions.index(q))


AGENT_DRY_RUN = (
    "agent dry run: the first " + ", ".join(DRY_RUN_TYPES) + " question, the first check_limit"
    " and calc_installment question, and the first multi_hop question with Phụ lục 02/04 gold"
)


def _appendix_hop(q: dict[str, Any]) -> bool:
    return q["type"] == "multi_hop" and any(
        str(g.get("appendix")) in ("02", "04") for g in q["gold"]
    )


def agent_sample(questions: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """The agent's dry run (AGENT_DRY_RUN): the classic typed sample plus one question for each
    of the tool routes and the appendix second hop, in test-set order."""
    picked = typed_sample(questions)
    for test in (
        lambda q: q.get("expected_tool") == "check_limit",
        lambda q: q.get("expected_tool") == "calc_installment",
        _appendix_hop,
    ):
        first = next((q for q in questions if test(q) and q not in picked), None)
        if first is not None:
            picked.append(first)
    return sorted(picked, key=lambda q: questions.index(q))


def with_ids(
    questions: Sequence[dict[str, Any]], selected: Sequence[dict[str, Any]], ids: str
) -> tuple[list[dict[str, Any]], list[str]]:
    """The dry-run sample plus the questions named in `ids` (comma-separated), in test-set order;
    an id the test sets do not hold stops the run."""
    wanted = [i.strip() for i in ids.split(",") if i.strip()]
    by_id = {q["id"]: q for q in questions}
    unknown = [i for i in wanted if i not in by_id]
    if unknown:
        raise SystemExit(f"--ids: not in the test sets loaded: {', '.join(unknown)}")
    picked = list(selected)
    added = [i for i in dict.fromkeys(wanted) if by_id[i] not in picked]
    picked += [by_id[i] for i in added]
    return sorted(picked, key=lambda q: questions.index(q)), added


def expected_answerability(qtype: str) -> str:
    return EXPECTED_ANSWERABILITY.get(qtype, "full")


# --- records ----------------------------------------------------------------------------------


LABEL_FIELDS = ("focus", "expected_tool", "expected_args", "expected_result")


def staged_ranks(result: AnswerResult, gold: list[dict[str, Any]]) -> dict[str, Any]:
    """Gold ranks in the context: the classic 8 chunks (k=8); for the agent, the whole context and
    its first retrieved_k (retrieval) and after_links_k (after the link following) entries."""
    if not gold:
        return {"context_gold_ranks": []}
    if result.pipeline != "agent":
        return {"context_gold_ranks": gold_ranks(result.context, gold, k=CONTEXT_K)}
    context = result.context
    corrective = result.corrective or {}
    retrieved = result.retrieved_k or 0
    links = corrective.get("after_links_k", retrieved)
    return {
        "context_gold_ranks": gold_ranks(context, gold, k=len(context)),
        "retrieval_gold_ranks": gold_ranks(context[:retrieved], gold, k=retrieved),
        "links_gold_ranks": gold_ranks(context[:links], gold, k=links),
    }


def to_record(q: dict[str, Any], result: AnswerResult) -> dict[str, Any]:
    gold = [{k: v for k, v in g.items() if k != "evidence"} for g in q["gold"]]
    record = {
        "id": q["id"],
        "type": q["type"],
        "label_mode": q["mode"],
        "question": q["question"],
        "question_accented": q.get("question_accented"),
        "gold": gold,
        **staged_ranks(result, q["gold"]),
        **{key: q[key] for key in LABEL_FIELDS if key in q},
        "mode_predicted": result.query.get("mode"),
        **result.to_dict(),
    }
    record["sources"] = [
        {k: v for k, v in s.items() if k in ("n", "chunk_id", "document", "provision")}
        for s in record["sources"]
    ]
    return record


# --- metrics ----------------------------------------------------------------------------------


def norm_question(text: str | None) -> str:
    """The question for exact matching: index normalization, flattened, end punctuation off."""
    return " ".join(normalize_index_text(text or "").split()).strip(" ?.!")


def levenshtein(a: str, b: str) -> int:
    if len(a) < len(b):
        a, b = b, a
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        current = [i]
        for j, cb in enumerate(b, start=1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (ca != cb)))
        previous = current
    return previous[-1]


def char_score(a: str, b: str) -> float:
    """1 − edit distance / the longer length (1.0 for identical strings)."""
    if not a and not b:
        return 1.0
    return round(1.0 - levenshtein(a, b) / max(len(a), len(b)), 4)


def _rate(num: int, den: int) -> float | None:
    return round(num / den, 4) if den else None


def query_metrics(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    nodiac = [r for r in records if r["type"] == "no_diacritics"]
    restored = []
    for r in nodiac:
        got, want = norm_question(r["query"]["query"]), norm_question(r["question_accented"])
        restored.append({"id": r["id"], "exact": got == want, "char_score": char_score(got, want)})
    accented = [r for r in records if r["type"] != "no_diacritics"]
    unchanged = [
        r["id"]
        for r in accented
        if norm_question(r["query"]["query"]) == norm_question(r["question"])
    ]
    confusion: dict[str, dict[str, int]] = {}
    for r in records:
        row = confusion.setdefault(r["label_mode"], {})
        row[r["mode_predicted"]] = row.get(r["mode_predicted"], 0) + 1
    correct = sum(1 for r in records if r["mode_predicted"] == r["label_mode"])
    return {
        "diacritics": {
            "questions": len(nodiac),
            "exact_match": _rate(sum(x["exact"] for x in restored), len(restored)),
            "char_score_mean": (
                round(sum(x["char_score"] for x in restored) / len(restored), 4)
                if restored
                else None
            ),
            "per_question": restored,
        },
        "accented_unchanged": {
            "questions": len(accented),
            "unchanged": len(unchanged),
            "rate": _rate(len(unchanged), len(accented)),
            "changed_ids": [r["id"] for r in accented if r["id"] not in unchanged],
        },
        "mode": {
            "questions": len(records),
            "accuracy": _rate(correct, len(records)),
            "confusion": confusion,
            "wrong_ids": [r["id"] for r in records if r["mode_predicted"] != r["label_mode"]],
        },
        "sources": dict(Counter(r["query"]["source"] for r in records)),
    }


def refusal_metrics(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Out-of-scope questions refused by the gate, the model or either; for the agent also by the
    route (the out_of_scope route: no gate decision, no answer call)."""
    oos = [r for r in records if r["type"] == "out_of_scope"]
    inside = [r for r in records if r["type"] != "out_of_scope"]
    partial = [r for r in records if r["type"] == "partial"]
    by_route = [r["id"] for r in oos if r["status"] == "refused_by_route"]
    by_gate = [
        r["id"] for r in oos if r["gate"].get("would_refuse") and r["gate"].get("route_gated", True)
    ]
    by_model = [
        r["id"] for r in oos if r["answerability"] == "none" and r["status"] != "refused_by_route"
    ]
    either = sorted(set(by_route) | set(by_gate) | set(by_model), key=[r["id"] for r in oos].index)
    answered = [r for r in inside if r["answerability"] in ("full", "partial")]
    by_type: dict[str, dict[str, int]] = {}
    for r in records:
        row = by_type.setdefault(r["type"], {})
        key = str(r["answerability"])
        row[key] = row.get(key, 0) + 1
    return {
        "out_of_scope": {
            "questions": len(oos),
            "refused_by_route": len(by_route),
            "refused_by_gate": len(by_gate),
            "refused_by_model": len(by_model),
            "refused_by_either": len(either),
            "accepted_ids": [r["id"] for r in oos if r["id"] not in either],
            "route_ids": by_route,
            "gate_ids": by_gate,
            "model_ids": by_model,
        },
        "in_scope": {
            "questions": len(inside),
            "answered": len(answered),
            "rate": _rate(len(answered), len(inside)),
            "refused_ids": [r["id"] for r in inside if r not in answered],
            "route_refused_ids": [r["id"] for r in inside if r["status"] == "refused_by_route"],
            "gate_would_refuse_ids": [
                r["id"]
                for r in inside
                if r["gate"].get("would_refuse") and r["gate"].get("route_gated", True)
            ],
        },
        "partial": {
            "questions": len(partial),
            "labelled_partial": sum(1 for r in partial if r["answerability"] == "partial"),
            "answerability": dict(Counter(str(r["answerability"]) for r in partial)),
        },
        "answerability_by_type": by_type,
        "status": dict(Counter(r["status"] for r in records)),
    }


_CITATION_STATS = (
    ("quotes_found", "citations"),
    ("markers_in_range", "markers"),
    ("sentences_with_marker", "sentences_needing_marker"),
    ("references_consistent", "references"),
)


def citation_metrics(records: Sequence[dict[str, Any]], which: str) -> dict[str, Any]:
    """Check results on one pass ("first" or "final") over the answers the model wrote."""
    checked = [r for r in records if r.get("checks")]
    totals: Counter = Counter()
    citations_passed = numbers_passed = both = 0
    for r in checked:
        checks = r["checks"][which]
        totals.update(checks["citations"]["stats"])
        totals.update(checks["numbers"]["stats"])
        citations_passed += checks["citations"]["passed"]
        numbers_passed += checks["numbers"]["passed"]
        both += checks["passed"]
    rules: Counter = Counter()
    for r in checked:
        for name in ("citations", "numbers"):
            rules.update(i["rule"] for i in r["checks"][which][name]["issues"])
    out: dict[str, Any] = {"answers": len(checked)}
    for num, den in _CITATION_STATS:
        out[num] = {"n": totals[num], "of": totals[den], "rate": _rate(totals[num], totals[den])}
    out["numbers_supported"] = {
        "n": totals["numbers_supported"],
        "of": totals["numbers"],
        "rate": _rate(totals["numbers_supported"], totals["numbers"]),
    }
    # sentences the marker exemption let through (check rules c2); None for older checks
    has_exempt = any(
        "sentences_exempt" in r["checks"][which]["citations"]["stats"] for r in checked
    )
    out["sentences_exempt"] = totals["sentences_exempt"] if has_exempt else None
    out["pass_rate"] = {
        "citations": _rate(citations_passed, len(checked)),
        "numbers": _rate(numbers_passed, len(checked)),
        "both": _rate(both, len(checked)),
    }
    out["issues_by_rule"] = dict(rules)
    return out


def context_recall(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    scored = [r for r in records if r["type"] != "out_of_scope" and r["context_gold_ranks"]]

    def recall(r: dict[str, Any]) -> float:
        ranks = r["context_gold_ranks"]
        return sum(1 for x in ranks if x is not None) / len(ranks)

    by_type = {}
    for qtype in QUESTION_TYPES:
        rows = [r for r in scored if r["type"] == qtype]
        if rows:
            by_type[qtype] = round(sum(recall(r) for r in rows) / len(rows), 4)
    return {
        "k": CONTEXT_K,
        "questions": len(scored),
        "recall": round(sum(recall(r) for r in scored) / len(scored), 4) if scored else None,
        "hit": _rate(sum(1 for r in scored if recall(r) > 0), len(scored)),
        "by_type": by_type,
        "missed": [
            {"id": r["id"], "gold": [g for g, x in zip(r["gold"], r["context_gold_ranks"],
                                                        strict=True) if x is None]}
            for r in scored
            if recall(r) < 1.0
        ],
    }  # fmt: skip


def latency_metrics(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for stage in STAGES:
        values = [r["timings_ms"][stage] for r in records if stage in r["timings_ms"]]
        if values:
            out[stage] = {
                "n": len(values),
                "p50": percentile(values, 50),
                "p95": percentile(values, 95),
            }
    answer_step = [
        r["timings_ms"]["answer"] + r["timings_ms"].get("repair", 0.0)
        for r in records
        if "answer" in r["timings_ms"]
    ]
    if answer_step:
        out["answer_plus_repair"] = {
            "n": len(answer_step),
            "p50": percentile(answer_step, 50),
            "p95": percentile(answer_step, 95),
        }
    # the whole question without the query step, whose cache state differs between runs
    minus = [
        r["timings_ms"]["total"] - r["timings_ms"].get("query", 0.0)
        for r in records
        if "total" in r["timings_ms"]
    ]
    if minus:
        out["total_minus_query"] = {
            "n": len(minus),
            "p50": percentile(minus, 50),
            "p95": percentile(minus, 95),
        }
    return out


def cost_metrics(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    costs = [r["usage"].get("cost_usd", 0.0) for r in records]
    by_stage: Counter = Counter()
    for r in records:
        for stage, row in r["usage"].get("by_stage", {}).items():
            by_stage[stage] += row["cost_usd"]
    return {
        "questions": len(records),
        "total_usd": round(sum(costs), 6),
        "mean_per_question_usd": round(sum(costs) / len(costs), 6) if costs else None,
        "max_per_question_usd": round(max(costs), 6) if costs else None,
        "by_stage_usd": {k: round(v, 6) for k, v in by_stage.items()},
        "input_tokens": sum(r["usage"].get("input_tokens", 0) for r in records),
        "output_tokens": sum(r["usage"].get("output_tokens", 0) for r in records),
        "calls": sum(r["usage"].get("calls", 0) for r in records),
    }


def all_metrics(records: Sequence[dict[str, Any]], run_day: str | None = None) -> dict[str, Any]:
    out = {
        "query_step": query_metrics(records),
        "refusals": refusal_metrics(records),
        "citations_first_pass": citation_metrics(records, "first"),
        "citations_after_repair": citation_metrics(records, "final"),
        "context_recall": context_recall(records),
        "latency_ms": latency_metrics(records),
        "cost": cost_metrics(records),
    }
    if any(r.get("pipeline") == "agent" for r in records):
        out["agent"] = agent_metrics(records, run_day)
    return out


def estimate(
    records: Sequence[dict[str, Any]],
    total_questions: int,
    questions: Sequence[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """The cost of the whole test set from a dry run. With `questions` (the agent), the mean cost
    of each expected route (documents, calculation, out_of_scope) in the dry run is weighted by
    that route's share of the whole set; a route the dry run did not sample takes the overall
    mean."""
    costs = [r["usage"].get("cost_usd", 0.0) for r in records]
    mean = sum(costs) / len(costs) if costs else 0.0
    out = {
        "questions": total_questions,
        "mean_cost_per_question_usd": round(mean, 6),
        "estimated_cost_usd": round(mean * total_questions, 4),
        "basis": f"mean cost of the {len(costs)} dry-run questions × {total_questions}",
    }
    if questions:
        counts = Counter(expected_route(q) for q in questions)
        per_route = {}
        total = 0.0
        for route, count in counts.items():
            sample = [r["usage"].get("cost_usd", 0.0) for r in records
                      if expected_route(r) == route]  # fmt: skip
            per = sum(sample) / len(sample) if sample else mean
            per_route[route] = {"questions": count, "dry_run_questions": len(sample),
                                "mean_cost_usd": round(per, 6)}  # fmt: skip
            total += per * count
        out["estimated_cost_usd"] = round(total, 4)
        out["mean_cost_per_question_usd"] = round(total / total_questions, 6)
        out["by_route"] = per_route
        out["basis"] = "mean dry-run cost of each expected route × that route's questions"
    return out


# --- running ----------------------------------------------------------------------------------


def run_answers(
    pipeline: AnswerPipeline,
    questions: Sequence[dict[str, Any]],
    *,
    concurrency: int = 4,
    max_cost: float | None = None,
    log: Any = print,
) -> tuple[list[dict[str, Any]], bool]:
    """Answer every question (gate off), `concurrency` at a time. Stops submitting new questions
    once the spend passes max_cost. Returns the records in test-set order and whether it stopped."""
    order = {q["id"]: i for i, q in enumerate(questions)}
    queue = list(questions)
    records: list[dict[str, Any]] = []
    stopped = False

    def one(q: dict[str, Any]) -> dict[str, Any]:
        return to_record(q, pipeline.answer(q["question"], gate=False))

    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        pending: set = set()
        while queue or pending:
            while queue and not stopped and len(pending) < concurrency:
                pending.add(pool.submit(one, queue.pop(0)))
            if not pending:
                break
            done, pending = wait(pending, return_when=FIRST_COMPLETED)
            for future in done:
                record = future.result()
                records.append(record)
                log(
                    f"[{len(records)}/{len(questions)}] {record['id']:<8} {record['status']:<16}"
                    f" {record['answerability']!s:<8} ${record['usage'].get('cost_usd', 0):.4f}"
                    f" {record['timings_ms']['total'] / 1000:.1f}s"
                )
            spent = pipeline.recorder.cost_usd
            if max_cost is not None and spent > max_cost and not stopped:
                stopped = True
                log(f"spend ${spent:.4f} passed the cap ${max_cost:.2f}: no new questions")
    return sorted(records, key=lambda r: order[r["id"]]), stopped


def latest_dry_run(
    reports_dir: Path, pipeline: str | None = None, testset: dict[str, Any] | None = None
) -> dict[str, Any] | None:
    """The latest dry-run report (of that pipeline and test set, when given)."""
    for path in sorted(reports_dir.glob("answers_*.json"), reverse=True):
        report = json.loads(path.read_text(encoding="utf-8"))
        if not (report.get("dry_run") and report.get("estimate_full_run")):
            continue
        if pipeline is not None and report.get("pipeline", "classic") != pipeline:
            continue
        if testset is not None and report.get("testset", {}).get("sha256") != testset["sha256"]:
            continue
        report["_path"] = path.name
        return report
    return None


def preflight_estimate(
    n_questions: int,
    reports_dir: Path,
    source: Path | None = None,
    *,
    pipeline: str | None = None,
    testset: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """The estimated cost of n questions: the mean cost per question of `source` (any answers
    report) when given, else of the latest dry run of that pipeline on that test set (its
    estimate_full_run, route-weighted for the agent), else a fallback."""
    if source is not None:
        report = json.loads(Path(source).read_text(encoding="utf-8"))
        per = report["metrics"]["cost"]["mean_per_question_usd"]
        return {"questions": n_questions, "estimated_cost_usd": round(per * n_questions, 4),
                "basis": f"mean cost per question of {Path(source).name}",
                "source": Path(source).name, "per_question_usd": per}  # fmt: skip
    dry = latest_dry_run(reports_dir, pipeline, testset)
    if dry is None:
        per = FALLBACK_COST_PER_QUESTION
        basis = f"no dry run yet; ${per} per question assumed"
    else:
        per = dry["estimate_full_run"]["mean_cost_per_question_usd"]
        basis = f"mean cost per question of {dry['_path']}"
    return {"questions": n_questions, "estimated_cost_usd": round(per * n_questions, 4),
            "basis": basis}  # fmt: skip


def build_report(
    pipeline: AnswerPipeline,
    records: list[dict[str, Any]],
    *,
    started: Any,
    selection: str,
    dry_run: bool,
    testset: dict[str, Any],
    total_questions: int,
    concurrency: int,
    max_cost: float,
    stopped: bool,
    questions: Sequence[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    settings = get_settings()
    agent = pipeline.settings().get("pipeline") == "agent"
    models = {
        "query": model_info("query", settings),
        "answer": model_info("answer", settings, pipeline.answer_effort),
    }
    versions = {"query": QUERY_PROMPT_VERSION, "answer": pipeline.answer_prompt}
    if agent:
        models["grade"] = model_info("grade", settings)
        versions = {"query": UNDERSTAND_PROMPT_VERSION, "answer": pipeline.answer_prompt,
                    "grade": GRADE_PROMPT_VERSION}  # fmt: skip
    report: dict[str, Any] = {
        "experiment": "answers",
        "pipeline": "agent" if agent else "classic",
        "checks_version": CHECKS_VERSION,
        "timestamp": started.isoformat(timespec="seconds"),
        "finished": now_vn().isoformat(timespec="seconds"),
        "git": git_info(),
        "dry_run": dry_run,
        "selection": selection,
        "stopped_by_cost_cap": stopped,
        "testset": testset,
        "config": {
            "settings": settings.describe(),
            "models": models,
            "prompt_versions": versions,
            "prompt_hash": (
                agent_prompt_hash(pipeline.answer_prompt)
                if agent
                else prompt_hash(pipeline.answer_prompt)
            ),
            "pipeline": pipeline.settings(),
            "gate": "off for every question; its decision is recorded"
            + ("; the out_of_scope route refuses (no gate, no answer call)" if agent else ""),
            "concurrency": concurrency,
            "max_cost_usd": max_cost,
            "limiter": LIMITER.report(),
        },
        "environment": {
            "device": device_report(getattr(pipeline.embedder, "device", "cpu")),
            "versions": package_versions((*PACKAGES, *LLM_PACKAGES)),
            "model_load_seconds": pipeline.load_seconds,
        },
        "usage": pipeline.recorder.summary(),
        "metrics": all_metrics(records, report_day(started)),
        "questions": records,
    }
    if dry_run:
        report["estimate_full_run"] = estimate(
            records, total_questions, questions if agent else None
        )
    return report


def report_day(started: Any) -> str:
    """The run's day in Asia/Saigon (the tools' "today"), from its start time."""
    return (
        started.isoformat(timespec="seconds")[:10]
        if hasattr(started, "isoformat")
        else (str(started)[:10])
    )


def write_report(report: dict[str, Any], reports_dir: Path = REPORTS_DIR, suffix: str = "") -> Path:
    """eval/reports/answers_{timestamp}{suffix}.json; an existing file is never overwritten."""
    reports_dir.mkdir(parents=True, exist_ok=True)
    moment = report["timestamp"].replace("-", "").replace(":", "").replace("T", "-")[:15]
    path = reports_dir / f"answers_{moment}{suffix}.json"
    if path.exists():
        raise FileExistsError(f"{path} already exists; choose another --suffix")
    path.write_text(dump_report(report), encoding="utf-8", newline="\n")
    return path


# --- rescore and compare ----------------------------------------------------------------------


def rescore_record(
    record: dict[str, Any], today: date, metadata: Sequence[dict[str, Any]] = ()
) -> dict[str, Any]:
    """Run the checks and the repair decision (generation.answer.settle) again on a record's
    saved outputs, with no API call: the same outputs, judged by the current rules. The answer,
    answerability, sources and citation flags follow the output that is kept. `metadata` fills
    the document fields that older reports did not save, for the source labels."""
    outputs = record.get("outputs") or {}
    if outputs.get("first") is None:
        return record
    context = context_from_entries(record["context"], metadata)
    texts = [record["question"], record["query"]["query"]]
    calls = record.get("tool_calls") or []
    tool_texts = [str(call.get("rendered") or "") for call in calls]
    first_out = AnswerOutput.model_validate(outputs["first"])
    first_checks = check_answer(first_out, context, texts, today, tool_texts)
    repair_out = repair_checks = None
    if outputs.get("repair") is not None:
        repair_out = AnswerOutput.model_validate(outputs["repair"])
        repair_checks = check_answer(repair_out, context, texts, today, tool_texts)
    status, output, checks, kept = settle(first_out, first_checks, repair_out, repair_checks)
    record = dict(record)
    record["outputs"] = {**outputs, "kept": kept}
    record["checks"] = {"first": first_checks.to_dict(), "final": checks.to_dict()}
    if repair_checks is not None:
        record["checks"]["repair"] = repair_checks.to_dict()
    if first_checks.passed and repair_out is not None:
        record["note"] = "the first answer passes the current checks; the saved repair is unused"
    unchanged = output.answer == record.get("answer") and record.get("sources") is not None
    record["status"] = status
    record["answer"] = output.answer
    record["answerability"] = output.answerability
    if not unchanged:  # labels from the live run are kept when the shown answer is the same
        record["sources"] = [
            {"n": s.n, "chunk_id": s.chunk_id, "document": s.document, "provision": s.provision}
            for s in build_sources(output, context) + tool_sources(calls)
        ]
    record["citations"] = citation_flags(output, context)
    return record


def regold_record(record: dict[str, Any], question: dict[str, Any]) -> dict[str, Any]:
    """The record's gold and gold ranks in its saved context, from the test set's question."""
    record = dict(record)
    gold = question["gold"]
    record["gold"] = [{k: v for k, v in g.items() if k != "evidence"} for g in gold]
    record.update({key: question[key] for key in LABEL_FIELDS if key in question})
    if record.get("pipeline") != "agent":
        record["context_gold_ranks"] = (
            gold_ranks(record["context"], gold, k=CONTEXT_K) if gold else []
        )
        return record
    context = record["context"]
    retrieved = record.get("retrieved_k") or 0
    links = (record.get("corrective") or {}).get("after_links_k", retrieved)
    record["context_gold_ranks"] = gold_ranks(context, gold, k=len(context)) if gold else []
    if gold:
        record["retrieval_gold_ranks"] = gold_ranks(context[:retrieved], gold, k=retrieved)
        record["links_gold_ranks"] = gold_ranks(context[:links], gold, k=links)
    else:
        record["retrieval_gold_ranks"] = record["links_gold_ranks"] = []
    return record


def rescore(
    path: Path,
    metadata: Sequence[dict[str, Any]] | None = None,
    testset: Path | Sequence[Path] | None = None,
    end_of_phase: bool = False,
) -> dict[str, Any]:
    """A saved report with every check run again (same day as the run, for "today"), under the
    current check rules (CHECKS_VERSION). `metadata` defaults to data/metadata.yaml. With
    `testset` (one file or several), the gold and its ranks in each saved context come from
    those test sets (the held-out v3 only with `end_of_phase`)."""
    report = dict(json.loads(Path(path).read_text(encoding="utf-8")))
    today = date.fromisoformat(report["timestamp"][:10])
    docs = load_metadata() if metadata is None else metadata
    records = [rescore_record(r, today, docs) for r in report["questions"]]
    if testset is not None:
        paths = [Path(testset)] if isinstance(testset, str | Path) else list(testset)
        questions, held_out, files = load_testsets(paths, end_of_phase=end_of_phase, full_run=True)
        if held_out:
            report["end_of_phase"] = True
        by_id = {q["id"]: q for q in questions}
        records = [regold_record(r, by_id[r["id"]]) if r["id"] in by_id else r for r in records]
        report["testset"] = {**testset_record(files), "regolded": True}
    report["checks_version"] = CHECKS_VERSION
    report["rescored_from"] = Path(path).name
    report["rescored_at"] = now_vn().isoformat(timespec="seconds")
    report["git"] = git_info()
    report["metrics"] = all_metrics(records, report["timestamp"][:10])
    report["questions"] = records
    return report


def over_hedging(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Answers labelled partial among the in-scope questions that are not of type partial."""
    rows = [r for r in records if r["type"] not in ("out_of_scope", "partial")]
    ids = [r["id"] for r in rows if r["answerability"] == "partial"]
    return {"questions": len(rows), "partial": len(ids), "rate": _rate(len(ids), len(rows)),
            "ids": ids}  # fmt: skip


def answerability_flips(a: Sequence[dict[str, Any]], b: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Questions whose answerability changed from run A to run B, by direction."""
    before = {r["id"]: r["answerability"] for r in a}
    flips: dict[str, list[str]] = {}
    for r in b:
        old = before.get(r["id"])
        if r["id"] in before and old != r["answerability"]:
            flips.setdefault(f"{old}->{r['answerability']}", []).append(r["id"])
    return flips


def comparison(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    """Two runs on the same questions (see the module docstring)."""

    def summary(report: dict[str, Any]) -> dict[str, Any]:
        records = report["questions"]
        checked = [r for r in records if r.get("checks")]
        lat = latency_metrics(records)
        ref = refusal_metrics(records)
        oos = ref["out_of_scope"]
        first = sum(r["checks"]["first"]["passed"] for r in checked)
        final = sum(r["checks"]["final"]["passed"] for r in checked)
        config = report.get("config") or {}
        return {
            "prompt": (config.get("prompt_versions") or {}).get("answer"),
            "prompt_hash": config.get("prompt_hash"),
            "effort": config["models"]["answer"].get("effort"),
            "questions": [r["id"] for r in records],
            "over_hedging": over_hedging(records),
            "partial_labelled_partial": {
                "n": ref["partial"]["labelled_partial"],
                "of": ref["partial"]["questions"],
            },
            "out_of_scope_refused": {
                "model": oos["refused_by_model"],
                "gate": oos["refused_by_gate"],
                "either": oos["refused_by_either"],
                "of": oos["questions"],
            },
            "first_pass_checks_passed": first,
            "final_checks_passed": final,
            "checks_pass_rate": {
                "first": _rate(first, len(checked)),
                "final": _rate(final, len(checked)),
            },
            "answerability_as_expected": sum(
                1 for r in records if r["answerability"] == expected_answerability(r["type"])
            ),
            "answerability": {r["id"]: r["answerability"] for r in records},
            "status": {r["id"]: r["status"] for r in records},
            "answer_call_ms": lat.get("answer"),
            "answer_plus_repair_ms": lat.get("answer_plus_repair"),
            "total_ms": lat.get("total"),
            "output_tokens": cost_metrics(records)["output_tokens"],
            "cost_usd": cost_metrics(records)["total_usd"],
        }

    return {
        "a": summary(a),
        "b": summary(b),
        "answerability_flips_a_to_b": answerability_flips(a["questions"], b["questions"]),
    }


# --- printing ---------------------------------------------------------------------------------


def _fmt_rate(row: dict[str, Any]) -> str:
    rate = row.get("rate")
    return f"{row['n']}/{row['of']}" + (f" ({rate:.2f})" if rate is not None else "")


def format_metrics(report: dict[str, Any]) -> str:
    m = report["metrics"]
    q, ref = m["query_step"], m["refusals"]
    lines = [
        f"questions: {len(report['questions'])} ({report['selection']})",
        f"query step: diacritics exact {q['diacritics']['exact_match']}, char score"
        f" {q['diacritics']['char_score_mean']} (n {q['diacritics']['questions']}); accented"
        f" unchanged {q['accented_unchanged']['rate']}; mode accuracy {q['mode']['accuracy']}"
        f" (wrong: {', '.join(q['mode']['wrong_ids']) or 'none'})",
        f"out of scope refused: gate {ref['out_of_scope']['refused_by_gate']}, model"
        f" {ref['out_of_scope']['refused_by_model']}, either"
        f" {ref['out_of_scope']['refused_by_either']} of {ref['out_of_scope']['questions']}",
        f"in scope answered: {ref['in_scope']['answered']} of {ref['in_scope']['questions']};"
        f" partial labelled partial: {ref['partial']['labelled_partial']} of"
        f" {ref['partial']['questions']}; statuses {ref['status']}",
    ]
    for name in ("citations_first_pass", "citations_after_repair"):
        c = m[name]
        parts = [
            f"quotes {_fmt_rate(c['quotes_found'])}",
            f"markers {_fmt_rate(c['markers_in_range'])}",
            f"sentences {_fmt_rate(c['sentences_with_marker'])}"
            + (f" (+{c['sentences_exempt']} exempt)" if c.get("sentences_exempt") else ""),
            f"references {_fmt_rate(c['references_consistent'])}",
            f"numbers {_fmt_rate(c['numbers_supported'])}",
        ]
        lines.append(f"{name}: " + ", ".join(parts) + f"; pass rate {c['pass_rate']}")
    cr = m["context_recall"]
    lines.append(f"context recall@{cr['k']}: {cr['recall']} (hit {cr['hit']}, n {cr['questions']})")
    lat = m["latency_ms"]
    lines.append(
        "latency p50/p95 ms: "
        + "; ".join(f"{k} {v['p50']:,.0f}/{v['p95']:,.0f}" for k, v in lat.items())
    )
    cost = m["cost"]
    lines.append(
        f"cost: ${cost['total_usd']:.4f} total, ${cost['mean_per_question_usd']:.5f} per question,"
        f" {cost['calls']} calls"
    )
    if report.get("estimate_full_run"):
        e = report["estimate_full_run"]
        lines.append(f"estimated full run ({e['questions']} questions): ${e['estimated_cost_usd']}")
    return "\n".join(lines)  # fmt: skip


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_testset_args(parser, TESTSET_PATH)
    parser.add_argument("--pipeline", choices=PIPELINES, default=DEFAULT_PIPELINE)
    parser.add_argument(
        "--no-followup", action="store_true", help="agent: no graded follow-up retrieval"
    )
    parser.add_argument(
        "--agent-version", choices=tuple(AGENT_VERSIONS), default=None, help="agent: its switches"
    )
    parser.add_argument(
        "--ids", default=None, help="comma-separated question ids added to the dry run sample"
    )
    parser.add_argument("--limit", type=int, default=None, help="the first N questions")
    parser.add_argument("--full", action="store_true", help="every question")
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--max-cost", type=float, default=DEFAULT_MAX_COST)
    parser.add_argument("--answer-effort", choices=("low", "medium", "high"), default=None)
    parser.add_argument(
        "--prompt", choices=ANSWER_PROMPT_VERSIONS, default=None, help="default: the pipeline's"
    )
    parser.add_argument(
        "--estimate-from",
        type=Path,
        default=None,
        help="estimate the cost from this answers report (no dry run, e.g. on test set v2)",
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument("--reports-dir", type=Path, default=REPORTS_DIR)
    parser.add_argument("--rescore", type=Path, default=None, help="recheck a saved report")
    parser.add_argument(
        "--suffix",
        default=None,
        help=f"file suffix of a rescore (default _rescored-{CHECKS_VERSION})",
    )
    parser.add_argument("--compare", type=Path, nargs=2, default=None, metavar="REPORT")
    add_end_of_phase(parser)
    args = parser.parse_args(argv)

    if args.compare:
        a, b = (json.loads(p.read_text(encoding="utf-8")) for p in args.compare)
        print(json.dumps(comparison(a, b), ensure_ascii=False, indent=1))
        return 0
    if args.rescore:
        paths = testset_paths(args) if (args.testset or args.dev) else None
        report = rescore(args.rescore, testset=paths, end_of_phase=args.end_of_phase)
        suffix = args.suffix if args.suffix is not None else f"_rescored-{CHECKS_VERSION}"
        try:
            path = write_report(report, args.reports_dir, suffix=suffix)
        except FileExistsError as exc:
            print(f"not written: {exc}")
            return 4
        print(format_metrics(report))
        print(f"\nreport: {path}")
        return 0

    paths = testset_paths(args)
    questions, held_out, files = load_testsets(
        paths, end_of_phase=args.end_of_phase, full_run=args.full and args.limit is None
    )
    dry_run = not args.full and args.limit is None
    if args.full:
        selected, selection = questions, f"all {len(questions)} questions"
    elif args.limit is not None:
        selected, selection = questions[: args.limit], f"the first {args.limit} questions"
    elif args.pipeline == "agent":
        selected, selection = agent_sample(questions), AGENT_DRY_RUN
    else:
        selected = typed_sample(questions)
        selection = "dry run: the first " + ", ".join(DRY_RUN_TYPES) + " question"
    if dry_run and args.ids:
        selected, added = with_ids(questions, selected, args.ids)
        selection += f", plus {', '.join(added)} (--ids)"
    pre = None
    if not dry_run:
        pre = preflight_estimate(
            len(selected), args.reports_dir, args.estimate_from, pipeline=args.pipeline,
            testset=testset_record(files),
        )  # fmt: skip
        print(
            f"estimate: ${pre['estimated_cost_usd']} for {len(selected)} questions ({pre['basis']})"
        )
        if pre["estimated_cost_usd"] > args.max_cost:
            print(f"above the ${args.max_cost:.2f} cap: not started (raise --max-cost to run it)")
            return 3

    started = now_vn()
    t0 = time.perf_counter()
    pipeline = load_pipeline(
        args.device,
        pipeline=args.pipeline,
        answer_effort=args.answer_effort,
        run="answer_eval",
        answer_prompt=args.prompt,
        followup=False if args.no_followup else None,
        agent_version=args.agent_version,
    )
    print(f"models loaded and warmed up in {pipeline.load_seconds} s; {len(selected)} questions")
    records, stopped = run_answers(
        pipeline, selected, concurrency=args.concurrency, max_cost=args.max_cost
    )
    report = build_report(
        pipeline,
        records,
        started=started,
        selection=selection,
        dry_run=dry_run,
        testset=testset_record(files),
        total_questions=len(questions),
        concurrency=args.concurrency,
        max_cost=args.max_cost,
        stopped=stopped,
        questions=questions,
    )
    report["wall_seconds"] = round(time.perf_counter() - t0, 1)
    if held_out:
        report["end_of_phase"] = True
    if pre is not None:
        report["preflight_estimate"] = pre
        if args.estimate_from is not None:
            report["dry_run_note"] = (
                f"no dry run: estimated from {args.estimate_from.name} (mean cost per question),"
                " because a dry run would run held-out questions twice"
            )
    path = write_report(report, args.reports_dir)
    print()
    print(format_metrics(report))
    print(f"\nreport: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
