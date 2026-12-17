"""Answer step: retrieval, the gate, the answer call, the checks and at most one repair call.

answer_question(question, mode=None, pipeline="agent") -> AnswerResult is the function the demo
calls (the agent since Task 10; "classic" is the one-pass pipeline below). Its steps:
1. the query step (generation.query): diacritics, abbreviations and the mode (a given mode wins);
2. hybrid_noaccent retrieval of the top 8 chunks in that mode, on the restored query. The reranker
   runs only with rerank=True (top 10 at max_length 512; slow on a laptop CPU);
3. the gate: when the dense top-1 cosine is below GATE_THRESHOLD, a fixed refusal and no answer
   call. gate=False skips the refusal but still records the decision (the evaluation does this);
4. the answer call (role "answer"): AnswerOutput {answer with [n] markers, citations {id, quote},
   answerability full/partial/none};
5. the citation and number checks (guardrails, check rules CHECKS_VERSION). When they fail on an
   answer that is not a refusal, one repair call gets the same context plus the problems, and the
   checks run again.

Statuses: answered; refused_by_gate; refused_by_model (answerability "none"); repaired (the checks
failed, then passed after the repair); failed_checks (still failing after the repair: the output
with fewer problems is returned with its checks, the first answer on a tie); error (the answer call
failed). The source list under the answer is built by code from chunk metadata, never by the model.

Progress: answer(..., on_stage=callback) calls callback(stage, state, data) from the thread that
runs the question, with state "start" or "end", for the stages query, retrieve, answer, check and
repair (only when a repair runs). A gate refusal ends after retrieve, an answer-call error after
answer. The demo turns these into steps; a callback that raises is logged and ignored. Only the
query step's end event carries text from the question: the restored query, for display.

The agent (Task 9, generation.agent, --pipeline agent) reuses these steps in a LangGraph graph: an
understand step that also routes, tools, a corrective round and the gate on the documents route
only. Since the Task 9 decision it is the default of this CLI and of the eval scripts, and since
Task 10 of the demo (load_pipelines builds both pipelines on one load of the index).

Usage:
    uv run python -m generation.answer "câu hỏi" [--pipeline classic|agent] [--mode current|all]
        [--json] [--no-gate] [--no-followup] [--rerank] [--answer-effort low|medium]
        [--prompt a2|a3|a3t|a4t] [--agent-version ag1|ag2] [--device auto]
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from datetime import date
from typing import Any, Literal

from pydantic import BaseModel, Field

from generation.llm import RequestLimiter, make_chat_model, structured_call
from generation.prompts import (
    ANSWER_PROMPT_VERSION,
    ANSWER_PROMPT_VERSIONS,
    ERROR_TEXT,
    GATE_REFUSAL_TEXT,
    ContextChunk,
    answer_messages,
    answer_system,
    document_label,
    prompt_hash,
    provision_label,
    render_context,
    render_tool_results,
    repair_messages,
)
from generation.query import QueryCache, QueryResult, rewrite_query
from generation.usage import UsageRecorder, run_id
from guardrails.citation_check import CheckReport, check_citations, parse_markers, quote_found
from guardrails.number_check import check_numbers, question_numbers
from retrieval.hybrid import MODES, HybridRetriever
from retrieval.runtime import now_vn

# The check rules: c1 (Task 5) = citation rules 1-5 and the number check; c2 (Task 6) = c1 with
# the marker exemption: a sentence that names no provision and whose numbers all come from the
# question, the restored query or today's date needs no [n]; c3 (Task 9) = c2 where a number may
# also come from a tool result: tool results count like the question (a source for every
# sentence, and the marker exemption), and an answer that rests on tool results alone (no context
# chunk to cite) is not asked for a [n]; "khoản" before an amount ("khoản 20 triệu đồng") is a sum,
# not a clause reference (guardrails.references). The classic reports are rescored under c3.
CHECKS_VERSION = "c3"
PIPELINES = ("classic", "agent")
# The agent since the Task 9 decision: every criterion of the rule fixed before the full runs held
# on the development set (eval/reports/decision_20261217-121833.json). The demo has used it since
# Task 10 (load_pipelines), with a switch back to classic.
DEFAULT_PIPELINE = "agent"
TOP_K = 8
RERANK_TOP = 10
RERANK_MAX_LENGTH = 512
MAX_PROBLEMS = 20  # problems listed in the repair prompt
WARMUP_TEXT = "khởi động mô hình"
# Dense top-1 cosine below which the gate refuses: the lowest in-scope score on test set v1
# (q24, 0.599) − 0.02, from eval/reports/gate_20261212-222810.json. It catches 4 of the 8
# out-of-scope questions and was picked on the same questions (optimistic). None turns it off.
GATE_THRESHOLD: float | None = 0.579
STATUSES = (
    "answered",
    "refused_by_gate",
    "refused_by_model",
    "repaired",
    "failed_checks",
    "error",
)
STAGES = ("query", "retrieve", "answer", "check", "repair")
SNIPPET_CHARS = 160

# on_stage(stage, state, data): see the module docstring.
StageCallback = Callable[[str, str, dict[str, Any]], None]
log = logging.getLogger(__name__)


class Citation(BaseModel):
    id: int = Field(description="The number n of the context chunk the quote comes from")
    quote: str = Field(description="A sentence or short phrase copied word for word from chunk n")


class AnswerOutput(BaseModel):
    answer: str = Field(description="The answer in Vietnamese, with [n] after each claim")
    citations: list[Citation] = Field(description="One or more word-for-word quotes per chunk")
    answerability: Literal["full", "partial", "none"]


@dataclass
class Source:
    n: int
    chunk_id: str
    document: str
    provision: str
    status: str
    effective_from: str | None
    url: str | None

    @property
    def label(self) -> str:
        if self.n == 0:  # a tool call (agent)
            return f"{self.document}: {self.provision}"
        return f"[{self.n}] {self.document}, {self.provision}"


@dataclass
class Checks:
    citations: CheckReport
    numbers: CheckReport

    @property
    def passed(self) -> bool:
        return self.citations.passed and self.numbers.passed

    def problems(self) -> list[str]:
        return [issue.message for issue in self.citations.issues + self.numbers.issues]

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "citations": self.citations.to_dict(),
            "numbers": self.numbers.to_dict(),
        }


def check_answer(
    output: AnswerOutput,
    context: Sequence[ContextChunk],
    question_texts: Sequence[str],
    today: date,
    tool_texts: Sequence[str] = (),
) -> Checks:
    """The checks (CHECKS_VERSION). tool_texts: the rendered tool results, which count like the
    question's numbers (c3); with tool results and no context, the answer needs no [n]."""
    sources = [*question_texts, *tool_texts]
    tool_only = bool(tool_texts) and not context
    return Checks(
        check_citations(
            output.answer,
            output.citations,
            context,
            None if tool_only else output.answerability,
            exempt=question_numbers(sources, today),
        ),
        check_numbers(output.answer, context, sources, today),
    )


def settle(
    first: AnswerOutput,
    first_checks: Checks,
    repair: AnswerOutput | None = None,
    repair_checks: Checks | None = None,
) -> tuple[str, AnswerOutput, Checks, str]:
    """The status, the output to show, its checks, and which one was kept ("first"/"repair").

    A refusal or a first answer that passes is kept as is. A repair that passes replaces the first
    answer. When both fail, the one with fewer problems is kept and a tie keeps the first: a
    repair can come back worse (a cut-off answer with nothing left to check)."""
    if first.answerability == "none":
        return "refused_by_model", first, first_checks, "first"
    if first_checks.passed:
        return "answered", first, first_checks, "first"
    if repair is None or repair_checks is None:
        return "failed_checks", first, first_checks, "first"
    if repair.answerability == "none":
        return "refused_by_model", repair, repair_checks, "repair"
    if repair_checks.passed:
        return "repaired", repair, repair_checks, "repair"
    if len(repair_checks.problems()) < len(first_checks.problems()):
        return "failed_checks", repair, repair_checks, "repair"
    return "failed_checks", first, first_checks, "first"


@dataclass
class AnswerResult:
    question: str
    mode: str
    status: str
    answer: str
    answerability: str | None
    sources: list[Source] = field(default_factory=list)
    citations: list[dict[str, Any]] = field(default_factory=list)
    checks: dict[str, Any] = field(default_factory=dict)  # {"first": ..., "final": ...}
    gate: dict[str, Any] = field(default_factory=dict)
    query: dict[str, Any] = field(default_factory=dict)
    context: list[dict[str, Any]] = field(default_factory=list)
    retrieval: dict[str, Any] = field(default_factory=dict)
    timings_ms: dict[str, float] = field(default_factory=dict)
    usage: dict[str, Any] = field(default_factory=dict)
    outputs: dict[str, Any] = field(default_factory=dict)  # parsed model outputs, first and repair
    error: str | None = None
    # Task 9 (the agent; empty for the classic pipeline):
    pipeline: str = "classic"
    route: dict[str, Any] = field(default_factory=dict)  # route, tool, raw output
    corrective: dict[str, Any] = field(default_factory=dict)  # blocks added and the follow-up
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    retrieved_k: int | None = None  # how many context entries retrieval gave (before additions)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


CONTEXT_META = (
    "slug",
    "doc_id",
    "doc_type",
    "doc_title",
    "consolidated",
    "kind",
    "article",
    "clause",
    "appendix",
    "part",
    "doc_status",
    "effective_from",
    "repealed",
    "added_by",  # the agent's corrective step: appendix_link, reference_link or followup
)


def context_entry(chunk: ContextChunk) -> dict[str, Any]:
    """A context chunk for reports: its number, id, the metadata gold matching needs, and the
    rendered text the model saw."""
    entry: dict[str, Any] = {"n": chunk.n, "chunk_id": chunk.chunk_id}
    entry.update({key: chunk.meta.get(key) for key in CONTEXT_META})
    entry["status"] = chunk.status
    entry["text"] = chunk.text
    return entry


# Document fields of a chunk's metadata and the data/metadata.yaml keys they come from.
DOC_FIELDS = {
    "doc_type": "doc_type",
    "doc_title": "title",
    "consolidated": "consolidated",
    "doc_status": "status",
}


def context_from_entries(
    entries: Sequence[dict[str, Any]], metadata: Sequence[dict[str, Any]] | None = None
) -> list[ContextChunk]:
    """ContextChunk objects back from report entries (for rescoring saved answers). Reports
    written before the entries carried the document fields get them from `metadata` by slug, so
    source labels read "Thông tư 40/2024/TT-NHNN (văn bản hợp nhất)" again."""
    by_slug = {d["slug"]: d for d in metadata or [] if d.get("slug")}
    chunks = []
    for e in entries:
        meta = {key: e.get(key) for key in CONTEXT_META}
        doc = by_slug.get(meta.get("slug") or "")
        if doc is not None:
            for key, source in DOC_FIELDS.items():
                if meta.get(key) is None and doc.get(source) is not None:
                    meta[key] = bool(doc[source]) if key == "consolidated" else doc[source]
        meta["chunk_id"] = e["chunk_id"]
        chunks.append(ContextChunk(e["n"], e["chunk_id"], meta, e["text"], e.get("status", "")))
    return chunks


def _ms(start: float) -> float:
    return round((time.perf_counter() - start) * 1000.0, 1)


def snippet(text: str, limit: int = SNIPPET_CHARS) -> str:
    """The start of a rendered chunk's body on one line, without the breadcrumb and the status
    line, cut at a word boundary."""
    lines = text.split("\n")
    body = " ".join(line for line in lines[1:] if not line.startswith("Tình trạng:"))
    body = " ".join(body.split())
    if len(body) <= limit:
        return body
    return body[:limit].rsplit(" ", 1)[0] + "…"


def stage_chunks(context: Sequence[ContextChunk]) -> list[dict[str, Any]]:
    """The retrieved chunks for the retrieve stage's end event."""
    return [
        {
            "n": c.n,
            "chunk_id": c.chunk_id,
            "document": document_label(c.meta),
            "provision": provision_label(c.meta, c.text),
            "status": c.status,
            "snippet": snippet(c.text),
        }
        for c in context
    ]


def error_kind(error: str | None) -> str | None:
    """A short kind for an error message: 'APIStatusError', 'parse error', ..."""
    if not error:
        return None
    if error.startswith("parse error"):
        return "parse error"
    if error.startswith("no parsed output"):
        return "no parsed output"
    if error.startswith("repair failed: "):
        return error_kind(error.removeprefix("repair failed: "))
    return error.split(":", 1)[0].strip()[:60]


def _emit(
    on_stage: StageCallback | None, stage: str, state: str, data: dict[str, Any] | None = None
) -> None:
    if on_stage is None:
        return
    try:
        on_stage(stage, state, data or {})
    except Exception:  # a display problem must not lose the answer
        log.warning("on_stage callback failed at %s %s", stage, state, exc_info=True)


def _check_data(checks: Checks) -> dict[str, Any]:
    return {
        "passed": checks.passed,
        "stats": {**checks.citations.stats, **checks.numbers.stats},
        "problems": checks.problems(),
    }


def build_sources(output: AnswerOutput, context: Sequence[ContextChunk]) -> list[Source]:
    """The chunks the answer cites, in order of first citation, labelled from their metadata."""
    by_n = {chunk.n: chunk for chunk in context}
    order = [n for n in parse_markers(output.answer) if n in by_n]
    order += [c.id for c in output.citations if c.id in by_n]
    sources = []
    for n in dict.fromkeys(order):
        chunk = by_n[n]
        meta = chunk.meta
        sources.append(
            Source(
                n=n,
                chunk_id=chunk.chunk_id,
                document=document_label(meta),
                provision=provision_label(meta, chunk.text),
                status=chunk.status,
                effective_from=meta.get("effective_from"),
                url=meta.get("source_url"),
            )
        )
    return sources


def tool_summary(name: str, args: dict[str, Any], result: dict[str, Any]) -> str:
    """One line for the source list: '15.000.000 đồng, 20%/năm, 6 tháng, trả góp đều'."""
    from generation.prompts import LIMIT_KIND_LABELS, vn_amount, vn_date, vn_rate

    def amount(key: str) -> str | None:
        value = args.get(key)
        return vn_amount(value) if isinstance(value, int) and not isinstance(value, bool) else None

    def rate() -> str | None:
        value = args.get("annual_rate_percent")
        return vn_rate(str(value)) if isinstance(value, int | float) else None

    if name == "calc_installment":
        methods = {
            "equal_payment": "trả góp đều",
            "declining_balance": "trả gốc đều",
            "flat_rate": "lãi phẳng",
        }
        months = args.get("months")
        parts = [
            amount("principal"),
            rate(),
            f"{months} tháng" if isinstance(months, int) else None,
            methods.get(str(args.get("method")), args.get("method")),
        ]
    elif name == "calc_savings_interest":
        months, days = args.get("months"), args.get("days")
        term = f"{months} tháng" if months is not None else f"{days} ngày"
        parts = [amount("deposit"), rate(), term]
    elif name == "check_limit":
        kind = LIMIT_KIND_LABELS.get(str(args.get("limit_kind")), args.get("limit_kind"))
        day = result.get("as_of") or args.get("as_of")
        used, planned = amount("used_this_month"), amount("planned_amount")
        parts = [
            str(kind).split(" (")[0],
            f"đã dùng {used}" if used else None,
            f"sắp chi {planned}" if planned else None,
            f"ngày {vn_date(day)}" if day else None,
        ]
    else:
        parts = [", ".join(f"{k}={v}" for k, v in args.items())]
    text = ", ".join(str(p) for p in parts if p)
    if not result.get("ok"):
        text += f" (lỗi: {result.get('message')})"
    return text


def tool_headline(name: str, result: dict[str, Any]) -> str:
    """A tool result's main figures in one line, for display: 'kỳ đầu trả 2.647.842 đồng, ...'."""
    from generation.prompts import vn_amount

    if not result.get("ok"):
        return f"lỗi: {result.get('message')}"
    if name == "calc_installment":
        return (
            f"kỳ đầu trả {vn_amount(result['first_payment'])}, kỳ cuối trả"
            f" {vn_amount(result['last_payment'])}, tổng tiền lãi"
            f" {vn_amount(result['total_interest'])}"
        )
    if name == "calc_savings_interest":
        return (
            f"tiền lãi {vn_amount(result['interest'])}, nhận khi đáo hạn"
            f" {vn_amount(result['total_at_maturity'])}"
        )
    if name == "check_limit":
        verdict = "không vượt" if result.get("fits") else "vượt"
        return (
            f"{verdict} hạn mức {vn_amount(result['limit'])} một tháng; còn lại"
            f" {vn_amount(result['remaining'])}"
        )
    return json.dumps(result, ensure_ascii=False)[:200]


def tool_sources(calls: Sequence[dict[str, Any]]) -> list[Source]:
    """One source entry per tool call (n 0, no chunk), after the cited chunks."""
    out = []
    for call in calls:
        summary = tool_summary(call["name"], call.get("args") or {}, call.get("result") or {})
        out.append(
            Source(
                n=0,
                chunk_id=f"tool:{call['name']}",
                document="Công cụ tính toán",
                provision=f"{call['name']}, {summary}",
                status="",
                effective_from=None,
                url=None,
            )
        )
    return out


def citation_flags(output: AnswerOutput, context: Sequence[ContextChunk]) -> list[dict[str, Any]]:
    """Each citation with whether its quote is found in its chunk."""
    by_n = {chunk.n: chunk for chunk in context}
    return [
        {
            "id": c.id,
            "quote": c.quote,
            "found": c.id in by_n and quote_found(c.quote, by_n[c.id].text),
        }
        for c in output.citations
    ]


class AnswerPipeline:
    """Loaded resources (index, embedder, chat models, query cache) shared by every question."""

    def __init__(
        self,
        index: Any,
        embedder: Any,
        *,
        metadata: Sequence[dict[str, Any]],
        chat_factory: Callable[..., Any] = make_chat_model,
        query_cache: QueryCache | None = None,
        gate_threshold: float | None = GATE_THRESHOLD,
        top_k: int = TOP_K,
        rerank: bool = False,
        reranker: Any = None,
        answer_effort: str | None = None,
        recorder: UsageRecorder | None = None,
        limiter: RequestLimiter | None = None,
        today: date | None = None,
        call_options: dict[str, Any] | None = None,
        answer_prompt: str = ANSWER_PROMPT_VERSION,
    ) -> None:
        if rerank and reranker is None:
            raise ValueError("rerank=True needs a reranker")
        answer_system(answer_prompt)  # an unknown version fails here, not on the first question
        self.answer_prompt = answer_prompt
        self.index = index
        self.embedder = embedder
        self.metadata = list(metadata)
        self.source_urls = {d["slug"]: d.get("source_url") or None for d in self.metadata}
        self.query_chat = chat_factory("query")
        self.answer_chat = (
            chat_factory("answer", effort=answer_effort)
            if answer_effort
            else chat_factory("answer")
        )
        self.answer_effort = answer_effort
        self.query_cache = query_cache
        self.gate_threshold = gate_threshold
        self.top_k = top_k
        self.rerank = rerank
        self.reranker = reranker
        self.recorder = recorder or UsageRecorder(run_id("answer"))
        self.limiter = limiter
        self.today = today
        self.call_options = call_options or {}
        self.load_seconds: float | None = None
        self._retrieval_lock = threading.Lock()

    def warm_up(self) -> float:
        """Load bge-m3 (and the reranker) and encode once, so query timings exclude loading."""
        start = time.perf_counter()
        self.embedder.load()
        self.embedder.encode([WARMUP_TEXT], use_cache=False)
        if self.rerank and self.reranker is not None:
            self.reranker.load()
            self.reranker.score(WARMUP_TEXT, [WARMUP_TEXT])
        self.load_seconds = round(time.perf_counter() - start, 2)
        return self.load_seconds

    def settings(self) -> dict[str, Any]:
        return {
            "retrieval": "hybrid_noaccent" + ("+rerank" if self.rerank else ""),
            "top_k": self.top_k,
            "rerank": self.rerank,
            "rerank_top": RERANK_TOP if self.rerank else None,
            "rerank_max_length": RERANK_MAX_LENGTH if self.rerank else None,
            "gate_threshold": self.gate_threshold,
            "answer_effort": self.answer_effort,
            "answer_prompt": self.answer_prompt,
            "prompt_hash": prompt_hash(self.answer_prompt),
            "max_problems_in_repair": MAX_PROBLEMS,
            "checks_version": CHECKS_VERSION,
        }

    # --- steps --------------------------------------------------------------------------------

    def retrieve(self, query: str, mode: str) -> tuple[list[tuple[dict, str]], dict[str, Any]]:
        retriever = HybridRetriever(
            self.index,
            self.embedder,
            self.reranker,
            mode=mode,
            k=self.top_k,
            use_reranker=self.rerank,
            accent_insensitive=True,
            bm25_tokenizer="syllable",
            rerank_top=RERANK_TOP if self.rerank else None,
            rerank_max_length=RERANK_MAX_LENGTH if self.rerank else None,
        )
        with self._retrieval_lock:
            nodes = retriever.retrieve(query)
            trace = retriever.last_trace
        assert trace is not None
        chunks = []
        for node in nodes:
            meta = {k: v for k, v in node.node.metadata.items() if k != "retrieval"}
            meta["source_url"] = self.source_urls.get(meta.get("slug") or "")
            chunks.append((meta, node.node.text))
        top_id, top_score = trace.dense[0] if trace.dense else (None, None)
        info = {
            "mode": mode,
            "k": self.top_k,
            "bm25_index": trace.bm25_index,
            "candidates": len(trace.fused),
            "dense_top1_chunk": top_id,
            "dense_top1_cosine": round(float(top_score), 4) if top_score is not None else None,
            "timings_ms": {k: round(v, 1) for k, v in trace.timings_ms.items()},
        }
        return chunks, info

    def _call(self, messages: list[Any], stage: str, recorder: UsageRecorder):
        return structured_call(
            self.answer_chat,
            AnswerOutput,
            messages,
            recorder=recorder,
            stage=stage,
            role="answer",
            limiter=self.limiter,
            **self.call_options,
        )

    def answer(
        self,
        question: str,
        mode: str | None = None,
        gate: bool = True,
        on_stage: StageCallback | None = None,
    ) -> AnswerResult:
        if mode is not None and mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, not {mode!r}")
        started = time.perf_counter()
        today = self.today or now_vn().date()
        recorder = self.recorder.child()
        timings: dict[str, float] = {}

        _emit(on_stage, "query", "start", {"mode": mode})
        step = time.perf_counter()
        query: QueryResult = rewrite_query(
            question,
            self.query_chat,
            cache=self.query_cache,
            recorder=recorder,
            today=today,
            limiter=self.limiter,
            **self.call_options,
        )
        timings["query"] = _ms(step)
        used_mode = mode or query.mode
        _emit(
            on_stage,
            "query",
            "end",
            {
                "query": query.query,
                "changed": query.query != query.question,
                "mode": used_mode,
                "mode_source": "setting" if mode else "query_step",
                "source": query.source,
                "ms": timings["query"],
            },
        )

        _emit(on_stage, "retrieve", "start", {"mode": used_mode})
        step = time.perf_counter()
        chunks, retrieval = self.retrieve(query.query, used_mode)
        timings["retrieve"] = _ms(step)
        context = render_context(chunks, self.metadata, today)
        top1 = retrieval["dense_top1_cosine"]
        would_refuse = self.gate_threshold is not None and (
            top1 is None or top1 < self.gate_threshold
        )
        gate_info = {
            "threshold": self.gate_threshold,
            "top1_cosine": top1,
            "top1_chunk": retrieval["dense_top1_chunk"],
            "would_refuse": would_refuse,
            "applied": gate,
        }
        result = AnswerResult(
            question=question,
            mode=used_mode,
            status="answered",
            answer="",
            answerability=None,
            gate=gate_info,
            query=query.to_dict(),
            context=[context_entry(c) for c in context],
            retrieval=retrieval,
            timings_ms=timings,
        )
        _emit(
            on_stage,
            "retrieve",
            "end",
            {"chunks": stage_chunks(context), "gate": gate_info, "ms": timings["retrieve"]},
        )
        if gate and would_refuse:
            result.status = "refused_by_gate"
            result.answer = GATE_REFUSAL_TEXT
            result.answerability = "none"
            return self._finish(result, recorder, started)

        self._respond(result, question, query.query, context, today, recorder, timings, on_stage)
        return self._finish(result, recorder, started)

    def _respond(
        self,
        result: AnswerResult,
        question: str,
        query_text: str,
        context: Sequence[ContextChunk],
        today: date,
        recorder: UsageRecorder,
        timings: dict[str, float],
        on_stage: StageCallback | None,
        *,
        prompt: str | None = None,
        tool_calls: Sequence[dict[str, Any]] = (),
    ) -> None:
        """The answer call, the checks, at most one repair, and the result's answer fields. With
        tool calls (the agent), their rendered results go into <ket_qua_cong_cu>, count like the
        question in the checks (c3) and are listed after the cited chunks."""
        prompt = prompt or self.answer_prompt
        tool_results = render_tool_results(tool_calls) if tool_calls else None
        tool_texts = [str(call.get("rendered") or "") for call in tool_calls]
        question_texts = [question, query_text]
        _emit(on_stage, "answer", "start")
        step = time.perf_counter()
        messages = answer_messages(question, query_text, context, today, prompt, tool_results)
        first = self._call(messages, "answer", recorder)
        timings["answer"] = _ms(step)
        if not isinstance(first.parsed, AnswerOutput):
            result.status = "error"
            result.answer = ERROR_TEXT
            result.error = first.error
            result.outputs = {"first": None, "first_raw_text": first.raw_text}
            _emit(
                on_stage,
                "answer",
                "end",
                {
                    "ok": False,
                    "answerability": None,
                    "error": error_kind(first.error),
                    "ms": timings["answer"],
                },
            )
            return

        first_out: AnswerOutput = first.parsed
        _emit(
            on_stage,
            "answer",
            "end",
            {
                "ok": True,
                "answerability": first_out.answerability,
                "error": None,
                "ms": timings["answer"],
            },
        )
        _emit(on_stage, "check", "start")
        step = time.perf_counter()
        first_checks = check_answer(first_out, context, question_texts, today, tool_texts)
        timings["checks"] = _ms(step)
        result.outputs = {"first": first_out.model_dump(), "repair": None}
        repair_out: AnswerOutput | None = None
        repair_checks: Checks | None = None
        will_repair = first_out.answerability != "none" and not first_checks.passed
        _emit(on_stage, "check", "end", {**_check_data(first_checks), "repair": will_repair})
        if will_repair:
            _emit(on_stage, "repair", "start", {"problems": first_checks.problems()[:MAX_PROBLEMS]})
            step = time.perf_counter()
            messages = repair_messages(
                question,
                query_text,
                context,
                today,
                first_out.model_dump(),
                first_checks.problems()[:MAX_PROBLEMS],
                prompt,
                tool_results,
            )
            repair = self._call(messages, "repair", recorder)
            timings["repair"] = _ms(step)
            if isinstance(repair.parsed, AnswerOutput):
                repair_out = repair.parsed
                step = time.perf_counter()
                repair_checks = check_answer(repair_out, context, question_texts, today, tool_texts)
                timings["checks"] += _ms(step)
                result.outputs["repair"] = repair_out.model_dump()
            else:
                result.error = f"repair failed: {repair.error}"
                result.outputs["repair_raw_text"] = repair.raw_text
        status, output, checks, kept = settle(first_out, first_checks, repair_out, repair_checks)
        if will_repair:
            repaired = _check_data(repair_checks) if repair_checks is not None else {}
            _emit(
                on_stage,
                "repair",
                "end",
                {
                    "ok": repair_out is not None,
                    "passed": repaired.get("passed"),
                    "problems": repaired.get("problems", []),
                    "error": error_kind(result.error),
                    "status": status,
                    "kept": kept,
                    "ms": timings.get("repair"),
                },
            )
        result.outputs["kept"] = kept
        result.checks = {"first": first_checks.to_dict(), "final": checks.to_dict()}
        if repair_checks is not None:
            result.checks["repair"] = repair_checks.to_dict()
        result.status = status
        result.answer = output.answer
        result.answerability = output.answerability
        result.sources = build_sources(output, context) + tool_sources(tool_calls)
        result.citations = citation_flags(output, context)

    def _finish(
        self, result: AnswerResult, recorder: UsageRecorder, started: float
    ) -> AnswerResult:
        result.timings_ms["total"] = _ms(started)
        result.usage = recorder.summary()
        return result


# --- default pipeline for the demo and the CLI -------------------------------------------------


DEFAULT_GATE = "default"  # load_pipeline: the pipeline's own threshold


def load_pipeline(
    device: str = "auto",
    *,
    pipeline: str = "classic",
    rerank: bool = False,
    answer_effort: str | None = None,
    gate_threshold: float | str | None = DEFAULT_GATE,
    run: str = "answer",
    limiter: RequestLimiter | None = None,
    warm_up: bool = True,
    read_only_cache: bool = False,
    answer_prompt: str | None = None,
    followup: bool | None = None,
    agent_version: str | None = None,
) -> AnswerPipeline:
    """Load the structured index, bge-m3 (and the reranker when asked) and the chat models.
    With warm_up, the models are loaded and run once here, not on the first question. With
    read_only_cache, the query step uses the cache but stores no new question text.

    pipeline: "classic" (the default here) or "agent" (generation.agent, which also loads the
    article store for get_article; `followup` switches its graded follow-up, default per the
    Task 9 decision; `agent_version` picks its switches, default generation.agent's
    DEFAULT_AGENT_VERSION). gate_threshold and answer_prompt are the pipeline's own unless given
    (the agent's prompt is its version's); a gate_threshold of None turns the gate off."""
    from ingestion.metadata import load_metadata
    from retrieval.embedder import Embedder
    from retrieval.hybrid import RetrievalIndex
    from retrieval.reranker import Reranker

    if pipeline not in PIPELINES:
        raise ValueError(f"pipeline must be one of {PIPELINES}, not {pipeline!r}")
    metadata = load_metadata()
    embedder = Embedder(device=device)
    index = RetrievalIndex.load("structured", metadata=metadata, embedder=embedder)
    reranker = Reranker(device=device) if rerank else None
    common: dict[str, Any] = {
        "metadata": metadata,
        "query_cache": QueryCache(read_only=read_only_cache),
        "rerank": rerank,
        "reranker": reranker,
        "answer_effort": answer_effort,
        "recorder": UsageRecorder(run_id(run)),
        "limiter": limiter,
    }
    built: AnswerPipeline
    if pipeline == "agent":
        from generation.agent import (
            AGENT_GATE_THRESHOLD,
            DEFAULT_AGENT_VERSION,
            FOLLOWUP_DEFAULT,
            AgentPipeline,
        )
        from tools.articles import ArticleStore

        threshold = AGENT_GATE_THRESHOLD if gate_threshold == DEFAULT_GATE else gate_threshold
        built = AgentPipeline(
            index,
            embedder,
            store=ArticleStore.load(metadata=metadata),
            followup=FOLLOWUP_DEFAULT if followup is None else followup,
            gate_threshold=threshold,  # type: ignore[arg-type]
            version=agent_version or DEFAULT_AGENT_VERSION,
            answer_prompt=answer_prompt,
            **common,
        )
    else:
        threshold = GATE_THRESHOLD if gate_threshold == DEFAULT_GATE else gate_threshold
        built = AnswerPipeline(
            index,
            embedder,
            gate_threshold=threshold,  # type: ignore[arg-type]
            answer_prompt=answer_prompt or ANSWER_PROMPT_VERSION,
            **common,
        )
    if warm_up:
        built.warm_up()
    return built


def classic_beside(agent: AnswerPipeline) -> AnswerPipeline:
    """The classic pipeline on the agent's loaded resources (index, bge-m3, query cache, usage
    recorder, limiter): prompt a3 and its own gate (GATE_THRESHOLD), with no second load."""
    classic = AnswerPipeline(
        agent.index,
        agent.embedder,
        metadata=agent.metadata,
        query_cache=agent.query_cache,
        gate_threshold=GATE_THRESHOLD,
        top_k=agent.top_k,
        recorder=agent.recorder,
        limiter=agent.limiter,
        today=agent.today,
        answer_prompt=ANSWER_PROMPT_VERSION,
    )
    classic.load_seconds = agent.load_seconds
    return classic


def load_pipelines(run: str = "demo", device: str = "auto") -> dict[str, AnswerPipeline]:
    """The demo's two pipelines on one load of the index and bge-m3: "agent" (its default
    version, gate on) and "classic", reranker off, and a read-only query cache, so no question
    text is written to disk."""
    agent = load_pipeline(device, pipeline="agent", run=run, read_only_cache=True)
    return {"agent": agent, "classic": classic_beside(agent)}


_DEFAULT: dict[str, AnswerPipeline] | None = None
_DEFAULT_LOCK = threading.Lock()


def default_pipelines() -> dict[str, AnswerPipeline]:
    """The demo's pipelines (load_pipelines), loaded once."""
    global _DEFAULT
    with _DEFAULT_LOCK:
        if _DEFAULT is None:
            _DEFAULT = load_pipelines()
        return _DEFAULT


def answer_question(
    question: str, mode: str | None = None, pipeline: str = "agent", **kwargs: Any
) -> AnswerResult:
    """Answer one question with one of the demo's pipelines (loaded on first use): the agent by
    default, or "classic"."""
    if pipeline not in PIPELINES:
        raise ValueError(f"pipeline must be one of {PIPELINES}, not {pipeline!r}")
    return default_pipelines()[pipeline].answer(question, mode=mode, **kwargs)


# --- CLI --------------------------------------------------------------------------------------


def _check_line(checks: dict[str, Any]) -> str:
    c, n = checks["citations"]["stats"], checks["numbers"]["stats"]
    parts = [
        f"quotes {c['quotes_found']}/{c['citations']}",
        f"markers in range {c['markers_in_range']}/{c['markers']}",
        f"sentences with a marker {c['sentences_with_marker']}/{c['sentences_needing_marker']}",
        f"references {c['references_consistent']}/{c['references']}",
        f"numbers {n['numbers_supported']}/{n['numbers']}",
    ]
    verdict = "passed" if checks["passed"] else "FAILED"
    return f"{verdict}: " + ", ".join(parts)


def format_result(result: AnswerResult) -> str:
    q = result.query
    lines = [
        f"=== {result.question}",
        f"query step ({q['source']}): {q['query']} | mode {result.mode}",
    ]
    gate = result.gate
    if gate.get("threshold") is not None:
        verdict = "would refuse" if gate["would_refuse"] else "passes"
        lines.append(
            f"gate: dense top-1 cosine {gate['top1_cosine']} vs {gate['threshold']} -> {verdict}"
            + ("" if gate["applied"] else " (gate off)")
        )
    else:
        lines.append(f"gate: not calibrated (dense top-1 cosine {gate.get('top1_cosine')})")
    if result.pipeline == "agent":
        route = result.route
        lines.append(f"route: {route.get('route')} | tool hint: {route.get('tool')}")
        corrective = result.corrective
        for block in corrective.get("added", []):
            lines.append(f"added [{block['n']}] {block['chunk_id']} ({block['source']})")
        followup = corrective.get("followup") or {}
        if followup.get("ran"):
            lines.append(
                f"follow-up: complete={followup.get('complete')} query={followup.get('query')!r}"
            )
        for call in result.tool_calls:
            verdict = "ok" if call["result"].get("ok") else call["result"].get("error")
            lines.append(f"tool {call['name']} {json.dumps(call['args'], ensure_ascii=False)}"
                         f" -> {verdict}")  # fmt: skip
    lines += [f"status: {result.status} | answerability: {result.answerability}", "", result.answer]
    if result.sources:
        lines += ["", "Nguồn:"]
        for s in result.sources:
            lines.append(f"{s.label} ({s.status})" if s.status else s.label)
    if result.checks:
        lines += ["", f"checks, first pass: {_check_line(result.checks['first'])}"]
        if result.outputs.get("repair") is not None:
            lines.append(f"checks, after repair: {_check_line(result.checks['final'])}")
        for name in ("citations", "numbers"):
            for issue in result.checks["final"][name]["issues"]:
                lines.append(f"  - {issue['rule']}: {issue['message']}")
    if result.error:
        lines.append(f"error: {result.error}")
    timings = " | ".join(f"{k} {v:,.0f}" for k, v in result.timings_ms.items())
    u = result.usage
    lines += [
        "",
        f"timings (ms): {timings}",
        f"usage: {u.get('calls', 0)} calls, {u.get('input_tokens', 0):,} input and"
        f" {u.get('output_tokens', 0):,} output tokens, ${u.get('cost_usd', 0.0):.5f}",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Answer one question with citations")
    parser.add_argument("question")
    parser.add_argument("--pipeline", choices=PIPELINES, default=DEFAULT_PIPELINE)
    parser.add_argument("--mode", choices=MODES, default=None, help="override the query step")
    parser.add_argument("--json", action="store_true", help="print the whole result as JSON")
    parser.add_argument("--no-gate", action="store_true", help="answer even below the gate")
    parser.add_argument(
        "--no-followup", action="store_true", help="agent: no graded follow-up retrieval"
    )
    parser.add_argument("--rerank", action="store_true", help="rerank the top 10 (slow on CPU)")
    parser.add_argument("--answer-effort", choices=("low", "medium", "high"), default=None)
    parser.add_argument(
        "--prompt", choices=ANSWER_PROMPT_VERSIONS, default=None, help="default: the pipeline's"
    )
    from generation.agent import AGENT_VERSIONS  # here: generation.agent imports this module

    parser.add_argument(
        "--agent-version", choices=tuple(AGENT_VERSIONS), default=None, help="agent: its switches"
    )
    parser.add_argument("--device", default="auto")
    args = parser.parse_args(argv)
    pipeline = load_pipeline(
        args.device,
        pipeline=args.pipeline,
        rerank=args.rerank,
        answer_effort=args.answer_effort,
        run="cli",
        answer_prompt=args.prompt,
        followup=False if args.no_followup else None,
        agent_version=args.agent_version,
    )
    print(f"models loaded and warmed up in {pipeline.load_seconds} s", file=sys.stderr)
    result = pipeline.answer(args.question, mode=args.mode, gate=not args.no_gate)
    if args.json:
        print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
    else:
        print(format_result(result))
    return 0 if result.status != "error" else 2


if __name__ == "__main__":
    raise SystemExit(main())
