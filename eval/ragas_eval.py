"""RAGAS on saved answers: faithfulness, response relevancy, context precision, context recall and
factual correctness, on the in-scope questions of an answers report. Nothing is regenerated.

Usage:
    uv run python -m eval.ragas_eval eval/reports/answers_<ts>.json             # dry run: 5
    uv run python -m eval.ragas_eval eval/reports/answers_<ts>.json --limit 10
    uv run python -m eval.ragas_eval eval/reports/answers_<ts>.json --full      # every in-scope

Judge: JUDGE_MODEL (Claude Haiku 5.5) through the project's model factory. RagasChatLLM adapts
make_chat_model("judge") to RAGAS's InstructorBaseRagasLLM, so every judge call goes through
structured_call: native JSON-schema output, retries, the request limiter and the usage ledger.
Embeddings: bge-m3, loaded once, through EmbedderRagasEmbedding (RAGAS's BaseRagasEmbedding).

Metrics (ragas.metrics.collections, with RAGAS's own English prompts, not translated):
- faithfulness: user_input, response, retrieved_contexts;
- answer_relevancy (response relevancy): user_input, response, and the embeddings;
- context_precision_with_reference: user_input, reference, retrieved_contexts;
- context_recall: user_input, retrieved_contexts, reference;
- factual_correctness (F1): response, reference.
Inputs per question:
- user_input: the query step's restored query when it differs from the question as typed (a
  question typed without diacritics or with abbreviations), else the question as typed. Each
  scored row records which one was used (user_input_source).
- response: the answer without its [n] markers.
- retrieved_contexts: the context as the model saw it: the 8 chunks, and for the agent (Task 9)
  also the blocks its corrective step added and its rendered tool results.
- reference: gold_answer from the test set (its sha256 is checked against the answers report).

Caveats, written into the report: the prompts are English while the questions, answers, contexts
and references are Vietnamese; the judge is the same model as the generator (Haiku judging Haiku),
so its scores may favour the answers. Calibrating the judge against Sonnet comes in a later phase.

Cost: the dry run writes estimate_full_run (its mean cost per question × the in-scope questions of
the report). A larger run starts only when that estimate is within --max-cost (default $1), and it
stops starting questions once its spend passes the cap. --estimate-from <ragas report> takes the
estimate from that report's mean cost per question instead (the held-out test set v2 has no dry
run). RAGAS telemetry is turned off.

Output: eval/reports/ragas_{timestamp}.json.
"""

from __future__ import annotations

import os

os.environ.setdefault("RAGAS_DO_NOT_TRACK", "true")

import argparse
import asyncio
import hashlib
import json
import math
import sys
import threading
import time
import warnings
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from langchain_core.messages import HumanMessage

from eval.answer_eval import typed_sample
from eval.retrieval import (
    QUESTION_TYPES,
    TESTSET_PATH,
    add_end_of_phase,
    add_testset_args,
    load_testsets,
    testset_paths,
    testset_record,
)
from generation.llm import (
    LIMITER,
    LLM_PACKAGES,
    RequestLimiter,
    astructured_call,
    make_chat_model,
    model_info,
    structured_call,
)
from generation.settings import get_settings
from generation.usage import UsageRecorder, run_id
from guardrails.citation_check import strip_markers
from retrieval.runtime import PACKAGES, ROOT, git_info, now_vn, package_versions

with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    import ragas
    from ragas.embeddings.base import BaseRagasEmbedding
    from ragas.llms.base import InstructorBaseRagasLLM
    from ragas.metrics.collections import (
        AnswerRelevancy,
        ContextPrecisionWithReference,
        ContextRecall,
        FactualCorrectness,
        Faithfulness,
    )

REPORTS_DIR = ROOT / "eval" / "reports"
DRY_RUN_TYPES = ("lookup", "multi_hop", "temporal", "false_premise", "partial")
METRICS = (
    "faithfulness",
    "answer_relevancy",
    "context_precision_with_reference",
    "context_recall",
    "factual_correctness",
)
DEFAULT_MAX_COST = 1.0
FALLBACK_COST_PER_QUESTION = 0.02  # used only when no RAGAS dry run exists yet
CAVEATS = [
    "RAGAS's built-in English prompts were kept: the questions, answers, contexts and references"
    " are Vietnamese, so the judge reads across languages, and response relevancy compares bge-m3"
    " embeddings of questions the judge writes from the answer with the question as asked (the"
    " restored query when the user typed without diacritics).",
    "The judge (Claude Haiku 5.5) is the same model as the generator, so its scores may favour the"
    " answers. Calibrating the judge against Claude Sonnet 5.5 comes in a later phase.",
]


# --- adapters ---------------------------------------------------------------------------------


class RagasChatLLM(InstructorBaseRagasLLM):
    """A chat model from make_chat_model, as the LLM RAGAS's collections metrics accept. Each call
    is one structured_call; `stage` labels the calls in the ledger (one adapter per metric)."""

    def __init__(
        self,
        chat: Any,
        recorder: Any = None,
        stage: str = "ragas",
        limiter: RequestLimiter | None = None,
        call_options: dict[str, Any] | None = None,
    ) -> None:
        self.chat = chat
        self.recorder = recorder
        self.stage = stage
        self.limiter = limiter
        self.call_options = call_options or {}

    def _check(self, result: Any) -> Any:
        if result.parsed is None:
            raise RuntimeError(f"judge call failed: {result.error}")
        return result.parsed

    def generate(self, prompt: str, response_model: Any) -> Any:
        result = structured_call(
            self.chat,
            response_model,
            [HumanMessage(prompt)],
            recorder=self.recorder,
            stage=self.stage,
            role="judge",
            limiter=self.limiter,
            **self.call_options,
        )
        return self._check(result)

    async def agenerate(self, prompt: str, response_model: Any) -> Any:
        result = await astructured_call(
            self.chat,
            response_model,
            [HumanMessage(prompt)],
            recorder=self.recorder,
            stage=self.stage,
            role="judge",
            limiter=self.limiter,
            **self.call_options,
        )
        return self._check(result)


class EmbedderRagasEmbedding(BaseRagasEmbedding):
    """The project's already loaded Embedder (bge-m3) as RAGAS embeddings. Encodes run one at a
    time in a worker thread, without the chunk cache (these texts are throwaway)."""

    def __init__(self, embedder: Any) -> None:
        super().__init__(cache=None)
        self.embedder = embedder
        self._lock = threading.Lock()

    def embed_texts(self, texts: list[str], **kwargs: Any) -> list[list[float]]:
        with self._lock:
            return self.embedder.encode(list(texts), use_cache=False).tolist()

    def embed_text(self, text: str, **kwargs: Any) -> list[float]:
        return self.embed_texts([text])[0]

    async def aembed_text(self, text: str, **kwargs: Any) -> list[float]:
        return await asyncio.to_thread(self.embed_text, text)

    async def aembed_texts(self, texts: list[str], **kwargs: Any) -> list[list[float]]:
        return await asyncio.to_thread(self.embed_texts, list(texts))


def build_metrics(
    chat: Any,
    embeddings: Any,
    recorder: Any = None,
    limiter: RequestLimiter | None = None,
    call_options: dict[str, Any] | None = None,
) -> dict[str, Any]:
    def llm(name: str) -> RagasChatLLM:
        return RagasChatLLM(chat, recorder, f"ragas:{name}", limiter, call_options)

    return {
        "faithfulness": Faithfulness(llm=llm("faithfulness")),
        "answer_relevancy": AnswerRelevancy(llm=llm("answer_relevancy"), embeddings=embeddings),
        "context_precision_with_reference": ContextPrecisionWithReference(
            llm=llm("context_precision_with_reference")
        ),
        "context_recall": ContextRecall(llm=llm("context_recall")),
        "factual_correctness": FactualCorrectness(llm=llm("factual_correctness"), mode="f1"),
    }


# --- inputs and scoring -----------------------------------------------------------------------


def user_input(record: dict[str, Any]) -> tuple[str, str]:
    """(text, source): the restored query when it differs from the question as typed."""
    restored = ((record.get("query") or {}).get("query") or "").strip()
    if restored and restored != record["question"].strip():
        return restored, "restored_query"
    return record["question"], "question"


def sample_inputs(record: dict[str, Any], reference: str) -> dict[str, Any]:
    """RAGAS inputs from an answers-report record and the question's gold_answer."""
    text, _ = user_input(record)
    return {
        "user_input": text,
        "response": strip_markers(record["answer"]),
        "retrieved_contexts": [c["text"] for c in record["context"]]
        + [str(call.get("rendered") or "") for call in record.get("tool_calls") or []],
        "reference": reference,
    }


METRIC_ARGS = {
    "faithfulness": ("user_input", "response", "retrieved_contexts"),
    "answer_relevancy": ("user_input", "response"),
    "context_precision_with_reference": ("user_input", "reference", "retrieved_contexts"),
    "context_recall": ("user_input", "retrieved_contexts", "reference"),
    "factual_correctness": ("response", "reference"),
}


def _value(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(number) else round(number, 4)


async def score_one(metrics: dict[str, Any], inputs: dict[str, Any]) -> dict[str, Any]:
    async def run(name: str) -> tuple[str, dict[str, Any]]:
        kwargs = {arg: inputs[arg] for arg in METRIC_ARGS[name]}
        try:
            result = await metrics[name].ascore(**kwargs)
        except Exception as exc:  # a failed metric is recorded, not fatal
            return name, {"value": None, "error": f"{type(exc).__name__}: {exc}"[:500]}
        value = _value(result.value)
        row: dict[str, Any] = {"value": value}
        if value is None:
            row["error"] = f"no value ({result.value!r})"
        return name, row

    pairs = await asyncio.gather(*(run(name) for name in metrics))
    return dict(pairs)


async def score_records(
    make_metrics: Any,
    records: Sequence[dict[str, Any]],
    references: dict[str, str],
    recorder: UsageRecorder,
    *,
    concurrency: int = 4,
    max_cost: float | None = None,
    log: Any = print,
) -> tuple[list[dict[str, Any]], bool]:
    """Score records `concurrency` at a time, each with its own metric objects built by
    make_metrics(child_recorder); stop starting new records once the spend passes max_cost."""
    gate = asyncio.Semaphore(concurrency)
    stopped = False
    out: list[dict[str, Any] | None] = [None] * len(records)

    async def one(i: int, record: dict[str, Any]) -> None:
        nonlocal stopped
        async with gate:
            if max_cost is not None and recorder.cost_usd > max_cost:
                if not stopped:
                    log(f"spend ${recorder.cost_usd:.4f} passed the cap ${max_cost:.2f}")
                stopped = True
                return
            child = recorder.child()
            started = time.perf_counter()
            inputs = sample_inputs(record, references[record["id"]])
            scores = await score_one(make_metrics(child), inputs)
            row = {
                "id": record["id"],
                "type": record["type"],
                "status": record["status"],
                "answerability": record["answerability"],
                "user_input_source": user_input(record)[1],
                "scores": scores,
                "seconds": round(time.perf_counter() - started, 1),
                "usage": child.summary(),
            }
            out[i] = row
            values = " ".join(
                f"{name[:12]}={scores[name]['value']}" for name in METRICS if name in scores
            )
            log(f"{record['id']:<8} {values} ${row['usage']['cost_usd']:.4f}")

    await asyncio.gather(*(one(i, r) for i, r in enumerate(records)))
    return [row for row in out if row is not None], stopped


def summarize_scores(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    def mean(values: list[float]) -> float | None:
        return round(sum(values) / len(values), 4) if values else None

    overall, failures = {}, {}
    for name in METRICS:
        values = [r["scores"][name]["value"] for r in rows if r["scores"].get(name)]
        good = [v for v in values if v is not None]
        overall[name] = {"mean": mean(good), "n": len(good)}
        failures[name] = len(values) - len(good)
    by_type: dict[str, dict[str, Any]] = {}
    for qtype in QUESTION_TYPES:
        group = [r for r in rows if r["type"] == qtype]
        if group:
            by_type[qtype] = {"questions": len(group)}
            for name in METRICS:
                good = [
                    r["scores"][name]["value"]
                    for r in group
                    if r["scores"].get(name) and r["scores"][name]["value"] is not None
                ]
                by_type[qtype][name] = mean(good)
    costs = [r["usage"]["cost_usd"] for r in rows]
    return {
        "overall": overall,
        "failures": failures,
        "by_type": by_type,
        "cost": {
            "questions": len(rows),
            "total_usd": round(sum(costs), 6),
            "mean_per_question_usd": round(sum(costs) / len(costs), 6) if costs else None,
        },
    }


# --- selection, preflight, report -------------------------------------------------------------


def in_scope_records(answers: dict[str, Any]) -> list[dict[str, Any]]:
    """The in-scope records with an answer to score: records whose answer call failed, and the
    agent's records with no context at all (refused by the route), are left out."""
    return [
        r
        for r in answers["questions"]
        if r["type"] != "out_of_scope"
        and r["status"] != "error"
        and (r.get("context") or r.get("tool_calls"))
    ]


def unscored_in_scope(answers: dict[str, Any]) -> list[str]:
    """In-scope questions left out: an answer-call error or no context (refused by the route)."""
    kept = {r["id"] for r in in_scope_records(answers)}
    return [r["id"] for r in answers["questions"]
            if r["type"] != "out_of_scope" and r["id"] not in kept]  # fmt: skip


def latest_dry_run(reports_dir: Path) -> dict[str, Any] | None:
    for path in sorted(reports_dir.glob("ragas_*.json"), reverse=True):
        report = json.loads(path.read_text(encoding="utf-8"))
        if report.get("dry_run") and report.get("estimate_full_run"):
            report["_path"] = path.name
            return report
    return None


def preflight_estimate(n: int, reports_dir: Path, source: Path | None = None) -> dict[str, Any]:
    """The estimated cost of n questions: the mean cost per question of `source` (any RAGAS
    report) when given, else of the latest dry run, else a fallback."""
    if source is not None:
        report = json.loads(Path(source).read_text(encoding="utf-8"))
        per = report["scores"]["cost"]["mean_per_question_usd"]
        return {"questions": n, "estimated_cost_usd": round(per * n, 4),
                "basis": f"mean cost per question of {Path(source).name}",
                "source": Path(source).name, "per_question_usd": per}  # fmt: skip
    dry = latest_dry_run(reports_dir)
    if dry is None:
        per, basis = FALLBACK_COST_PER_QUESTION, "no RAGAS dry run yet"
    else:
        per = dry["estimate_full_run"]["mean_cost_per_question_usd"]
        basis = f"mean cost per question of {dry['_path']}"
    return {"questions": n, "estimated_cost_usd": round(per * n, 4), "basis": basis}


def references_for(
    answers: dict[str, Any],
    testset: Path | Sequence[Path],
    end_of_phase: bool = False,
    full_run: bool = True,
) -> tuple[dict[str, str], bool, bool]:
    """gold_answer by question id, whether the test set(s) match the answers report's, and
    whether they hold held-out v3 questions (allowed only with end_of_phase, then as a full
    run)."""
    paths = [Path(testset)] if isinstance(testset, str | Path) else list(testset)
    questions, held_out, files = load_testsets(paths, end_of_phase=end_of_phase, full_run=full_run)
    matches = testset_record(files)["sha256"] == answers.get("testset", {}).get("sha256")
    return {q["id"]: q["gold_answer"] for q in questions}, matches, held_out


def report_testsets(answers: dict[str, Any]) -> list[Path] | None:
    """The test set files an answers report names, when they are all in eval/testset/."""
    info = answers.get("testset") or {}
    names = [f["path"] for f in info.get("files") or []] or (
        [info["path"]] if info.get("path") else []
    )
    paths = [TESTSET_PATH.parent / name for name in names]
    return paths if paths and all(p.exists() for p in paths) else None


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("answers", type=Path, help="an eval/reports/answers_*.json report")
    add_testset_args(parser, TESTSET_PATH)
    parser.add_argument("--limit", type=int, default=None, help="the first N in-scope questions")
    parser.add_argument("--full", action="store_true", help="every in-scope question")
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--max-cost", type=float, default=DEFAULT_MAX_COST)
    parser.add_argument(
        "--estimate-from",
        type=Path,
        default=None,
        help="estimate the cost from this RAGAS report (no dry run, e.g. on test set v2)",
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument("--reports-dir", type=Path, default=REPORTS_DIR)
    add_end_of_phase(parser)
    args = parser.parse_args(argv)

    answers = json.loads(args.answers.read_text(encoding="utf-8"))
    if args.testset or args.dev:
        paths = testset_paths(args)
    else:  # the answers report's own test set(s), else v1
        paths = report_testsets(answers) or [TESTSET_PATH]
    references, testset_matches, held_out = references_for(
        answers,
        paths,
        end_of_phase=args.end_of_phase,
        full_run=args.full and args.limit is None,
    )
    if not testset_matches:
        print("WARNING: the test set differs from the one the answers report used")
    candidates = in_scope_records(answers)
    dry_run = not args.full and args.limit is None
    if args.full:
        records, selection = candidates, f"all {len(candidates)} in-scope questions"
    elif args.limit is not None:
        records = candidates[: args.limit]
        selection = f"the first {args.limit} in-scope questions"
    elif answers.get("dry_run") and answers.get("pipeline") == "agent":
        records = candidates
        selection = "dry run: every in-scope question of an agent dry-run answers report"
    else:
        records = typed_sample(candidates, DRY_RUN_TYPES)
        selection = "dry run: the first " + ", ".join(DRY_RUN_TYPES) + " question"
    pre = None
    if not dry_run:
        pre = preflight_estimate(len(records), args.reports_dir, args.estimate_from)
        print(
            f"estimate: ${pre['estimated_cost_usd']} for {len(records)} questions ({pre['basis']})"
        )
        if pre["estimated_cost_usd"] > args.max_cost:
            print(f"above the ${args.max_cost:.2f} cap: not started (raise --max-cost to run it)")
            return 3

    from retrieval.embedder import Embedder

    started = now_vn()
    t0 = time.perf_counter()
    embedder = Embedder(device=args.device)
    embedder.load()
    settings = get_settings()
    recorder = UsageRecorder(run_id("ragas_eval"))
    judge = make_chat_model("judge", settings)
    embeddings = EmbedderRagasEmbedding(embedder)
    print(f"bge-m3 loaded in {embedder.load_seconds:.1f} s; {len(records)} questions")
    rows, stopped = asyncio.run(
        score_records(
            lambda child: build_metrics(judge, embeddings, child),
            records,
            references,
            recorder,
            concurrency=args.concurrency,
            max_cost=args.max_cost,
        )
    )
    summary = summarize_scores(rows)
    report: dict[str, Any] = {
        "experiment": "ragas",
        "timestamp": started.isoformat(timespec="seconds"),
        "finished": now_vn().isoformat(timespec="seconds"),
        "wall_seconds": round(time.perf_counter() - t0, 1),
        "git": git_info(),
        "dry_run": dry_run,
        "selection": selection,
        "stopped_by_cost_cap": stopped,
        "answers_report": args.answers.name,
        "answers_report_sha256": hashlib.sha256(args.answers.read_bytes()).hexdigest(),
        "pipeline": answers.get("pipeline", "classic"),
        "testset": {
            "path": "+".join(p.name for p in paths),
            "matches_answers_report": testset_matches,
        },
        "unscored_in_scope": unscored_in_scope(answers),
        "config": {
            "judge": model_info("judge", settings),
            "embeddings": {
                "model": embedder.model_name,
                "max_seq_length": embedder.max_seq_length,
                "device": embedder.device,
            },  # fmt: skip
            "ragas_version": ragas.__version__,
            "metrics": list(METRICS),
            "metric_api": "ragas.metrics.collections (ascore), RAGAS's own English prompts",
            "inputs": {
                "user_input": "the restored query when it differs from the question as typed,"
                " else the question as typed (user_input_source per question)",
                "response": "the answer without its [n] markers",
                "retrieved_contexts": "the context as the model saw it (agent: with the added"
                " blocks and the rendered tool results)",
                "reference": "gold_answer",
            },
            "concurrency": args.concurrency,
            "max_cost_usd": args.max_cost,
            "limiter": LIMITER.report(),
        },
        "caveats": CAVEATS,
        "preflight_estimate": pre,
        "user_input_sources": {
            source: sum(1 for r in rows if r.get("user_input_source") == source)
            for source in ("restored_query", "question")
        },
        "versions": package_versions((*PACKAGES, *LLM_PACKAGES)),
        "usage": recorder.summary(),
        "scores": summary,
        "questions": rows,
    }
    if held_out:
        report["end_of_phase"] = True
    if dry_run:
        report["estimate_full_run"] = {
            "questions": len(candidates),
            "mean_cost_per_question_usd": summary["cost"]["mean_per_question_usd"],
            "estimated_cost_usd": round(
                (summary["cost"]["mean_per_question_usd"] or 0.0) * len(candidates), 4
            ),
        }
    args.reports_dir.mkdir(parents=True, exist_ok=True)
    moment = report["timestamp"].replace("-", "").replace(":", "").replace("T", "-")[:15]
    path = args.reports_dir / f"ragas_{moment}.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print()
    for name in METRICS:
        row = summary["overall"][name]
        print(f"{name:<34} {row['mean']} (n {row['n']}, failed {summary['failures'][name]})")
    print(f"cost ${summary['cost']['total_usd']:.4f}")
    if dry_run:
        e = report["estimate_full_run"]
        print(f"estimated full run ({e['questions']} questions): ${e['estimated_cost_usd']}")
    print(f"report: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
