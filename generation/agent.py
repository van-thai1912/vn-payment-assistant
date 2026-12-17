"""The agent (Task 9): a LangGraph graph over the answer steps, with routing, tools, one corrective
round, and the gate on the documents route only.

    understand ─┬─ out_of_scope ──────────────────────► refuse
                ├─ calculation, no documents ─────────► call_tools ─► answer
                └─ documents or check_limit ─► retrieve ─► gate ─┬─ refuses ─► refuse
                                                                 └─ correct ─► (*)
    (*) correct ─┬─ calculation (check_limit) ─► call_tools ─► answer
                 └─ documents ─────────────────────────────────► answer

- understand: generation.query.understand_query (prompt q3): the query step plus a route
  (documents, calculation, out_of_scope) and, for a calculation, its tool. check_limit needs the
  documents (Điều 26); the installment and savings calculators need none.
- retrieve: hybrid_noaccent top 8, as the classic pipeline.
- gate: the dense top-1 cosine against AGENT_GATE_THRESHOLD. It refuses only on the documents
  route (and only with gate=True); on a calculation route its decision is recorded, never applied.
- correct (generation.corrective): one round, at most MAX_ADDED blocks after the retrieved 8:
  appendix links, reference links (get_article), then, on the documents route with `followup`
  on, one grader call (role "grade", prompt g1) and, when the grader finds a part of the question
  uncovered, one retrieval of its query adding at most MAX_FOLLOWUP chunks.
- call_tools: one call (role "answer", usage stage "tools") with the three calculators bound,
  tool_choice auto; at most MAX_TOOL_CALLS calls are run with tools.run_tool. A turn without a
  call goes on to the answer with no tool result.
- answer: AnswerPipeline._respond with prompt a3t: the answer call, checks c3 (tool results count
  like the question), at most one repair; the source list adds one entry per tool call.
- refuse: refused_by_route (the out_of_scope route; no retrieval and no answer call) or
  refused_by_gate, with the classic refusal text.

on_stage events: query, retrieve, correct, tools, answer, check, repair. The correct event
carries the added blocks' labels and the tools event each call's summary, for display. The
result's pipeline is "agent"; route, corrective and tool_calls say what the graph did, and its
context lists the retrieved chunks first, then the added blocks (`added_by`).

Versions (AGENT_VERSIONS; reports record the version and its switches): ag1 is Task 9's agent;
ag2 (Task 10) has the three fixes of the Task 9 report, section 9.1: the links follow the card
rows only for a card question and keep one of the six slots for the follow-up (generation.
corrective), the answer prompt is a4t (a missing answer is "not found in the passages", naming
what is missing) and the tool results are rendered as r2 (with the values the model used to
work out itself). ag3 (Task 10's second run) is ag2 with Task 9's answer prompt a3t, since a4t
raised the partial labels. DEFAULT_AGENT_VERSION is the one the CLI, the evaluations and the
demo use.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import date
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from generation import corrective
from generation.answer import (
    AnswerPipeline,
    AnswerResult,
    StageCallback,
    _emit,
    _ms,
    context_entry,
    stage_chunks,
    tool_headline,
    tool_summary,
)
from generation.llm import make_chat_model, structured_call, tool_turn
from generation.prompts import (
    AGENT_ANSWER_PROMPT_V2,
    AGENT_ANSWER_PROMPT_VERSION,
    GATE_REFUSAL_TEXT,
    GRADE_PROMPT_VERSION,
    UNDERSTAND_PROMPT_VERSION,
    ContextChunk,
    agent_prompt_hash,
    answer_messages,
    grade_messages,
    render_chunk,
    render_context,
    render_tool_result,
)
from generation.query import QueryResult, understand_query
from generation.usage import UsageRecorder
from retrieval.hybrid import MODES
from retrieval.runtime import now_vn
from tools import CALC_TOOLS, run_tool, tool_specs

# The agent's gate: the dense top-1 cosine below which the documents route refuses. Set in Task 9
# by the rule fixed before any score was seen: the lowest in-scope score of the questions the
# agent routes to documents on the development set (calculation-only questions left out), minus
# 0.02. That is 0.5227 (p2-32) - 0.02 = 0.5027, rounded to 0.503: no development score lies
# between the two (eval/reports/gate_20261217-031818.json).
AGENT_GATE_THRESHOLD: float | None = 0.503
# The graded follow-up stays on: by the Task 9 grader rule, on the development set it raised
# recall where it added chunks (0.815 to 0.885) and its grade call's p50 was 2.38 s, under 3 s
# (eval/reports/decision_20261217-121833.json). --no-followup turns it off.
FOLLOWUP_DEFAULT = True
MAX_TOOL_CALLS = 3
# The on_stage stages of the agent, in order (the classic pipeline's are generation.answer.STAGES).
AGENT_STAGES = ("query", "retrieve", "correct", "tools", "answer", "check", "repair")


@dataclass(frozen=True)
class AgentVersion:
    """A frozen set of the agent's switches; a measured version is never changed afterwards.

    links: "all" (follow every appendix row the context names) or "fit" (the card pair only for
    a card question); followup_slot: keep corrective.FOLLOWUP_SLOTS of the slots for the graded
    follow-up when it will run; answer_prompt: the answer prompt version; tool_results: the
    tool-result rendering (generation.prompts.TOOL_RESULT_VERSIONS)."""

    name: str
    links: str
    followup_slot: bool
    answer_prompt: str
    tool_results: str

    def describe(self) -> dict[str, Any]:
        return asdict(self)


# ag1: Task 9's agent, as measured then. ag2: the three Task 10 fixes (Task 9 report, 9.1).
# ag3: Task 10's second run, ag2 without its answer prompt (a4t raised the partial labels): the
# links that fit, the reserved slot and tool results r2, with Task 9's prompt a3t.
AGENT_VERSIONS = {
    "ag1": AgentVersion("ag1", "all", False, AGENT_ANSWER_PROMPT_VERSION, "r1"),
    "ag2": AgentVersion("ag2", "fit", True, AGENT_ANSWER_PROMPT_V2, "r2"),
    "ag3": AgentVersion("ag3", "fit", True, AGENT_ANSWER_PROMPT_VERSION, "r2"),
}
DEFAULT_AGENT_VERSION = "ag1"


class AgentState(TypedDict, total=False):
    question: str
    mode_override: str | None
    gate_on: bool
    on_stage: StageCallback | None
    today: date
    recorder: UsageRecorder
    result: AnswerResult
    query: QueryResult
    route: str
    tool: str | None
    mode: str
    context: list[ContextChunk]
    tool_calls: list[dict[str, Any]]
    refuse: str | None  # "route" or "gate"


class AgentPipeline(AnswerPipeline):
    """The agent over the classic pipeline's resources (index, embedder, chat models, cache,
    recorder, limiter) plus the article store (get_article) and the grade model."""

    def __init__(
        self,
        index: Any,
        embedder: Any,
        *,
        metadata: Sequence[dict[str, Any]],
        store: Any = None,
        followup: bool = FOLLOWUP_DEFAULT,
        gate_threshold: float | None = AGENT_GATE_THRESHOLD,
        version: str = DEFAULT_AGENT_VERSION,
        answer_prompt: str | None = None,
        chat_factory: Any = make_chat_model,
        **kwargs: Any,
    ) -> None:
        if version not in AGENT_VERSIONS:
            raise ValueError(f"unknown agent version {version!r}; known: {tuple(AGENT_VERSIONS)}")
        self.version = AGENT_VERSIONS[version]
        super().__init__(
            index,
            embedder,
            metadata=metadata,
            chat_factory=chat_factory,
            gate_threshold=gate_threshold,
            answer_prompt=answer_prompt or self.version.answer_prompt,
            **kwargs,
        )
        self.store = store
        self.followup = followup
        self.grade_chat = chat_factory("grade")
        self.graph = self._build_graph()

    def settings(self) -> dict[str, Any]:
        out = super().settings()
        out.update(
            {
                "pipeline": "agent",
                "agent_version": self.version.name,
                "agent_switches": self.version.describe(),
                "understand_prompt": UNDERSTAND_PROMPT_VERSION,
                "grade_prompt": GRADE_PROMPT_VERSION,
                "prompt_hash": agent_prompt_hash(self.answer_prompt),
                "gate": "documents route only",
                "followup": self.followup,
                "corrective": {
                    "max_added": corrective.MAX_ADDED,
                    "max_appendix_links": corrective.MAX_APPENDIX_LINKS,
                    "max_reference_links": corrective.MAX_REFERENCE_LINKS,
                    "reference_source_top": corrective.REFERENCE_SOURCE_TOP,
                    "max_followup": corrective.MAX_FOLLOWUP,
                    "links": self.version.links,
                    "followup_slots": corrective.FOLLOWUP_SLOTS
                    if self.version.followup_slot
                    else 0,
                },
                "tools": list(CALC_TOOLS),
                "tool_results": self.version.tool_results,
                "max_tool_calls": MAX_TOOL_CALLS,
            }
        )
        return out

    # --- the graph ----------------------------------------------------------------------------

    def _build_graph(self) -> Any:
        graph = StateGraph(AgentState)
        graph.add_node("understand", self._understand)
        graph.add_node("retrieve", self._retrieve)
        graph.add_node("gate", self._gate)
        graph.add_node("correct", self._correct)
        graph.add_node("call_tools", self._call_tools)
        graph.add_node("answer", self._answer_node)
        graph.add_node("refuse", self._refuse)
        graph.add_edge(START, "understand")
        graph.add_conditional_edges(
            "understand", self._after_understand, ["refuse", "call_tools", "retrieve"]
        )
        graph.add_edge("retrieve", "gate")
        graph.add_conditional_edges("gate", self._after_gate, ["refuse", "correct"])
        graph.add_conditional_edges("correct", self._after_correct, ["call_tools", "answer"])
        graph.add_edge("call_tools", "answer")
        graph.add_edge("answer", END)
        graph.add_edge("refuse", END)
        return graph.compile()

    @staticmethod
    def _after_understand(state: AgentState) -> str:
        if state["route"] == "out_of_scope":
            return "refuse"
        if state["route"] == "calculation" and state.get("tool") != "check_limit":
            return "call_tools"
        return "retrieve"

    @staticmethod
    def _after_gate(state: AgentState) -> str:
        return "refuse" if state.get("refuse") else "correct"

    @staticmethod
    def _after_correct(state: AgentState) -> str:
        return "call_tools" if state["route"] == "calculation" else "answer"

    # --- nodes --------------------------------------------------------------------------------

    def _understand(self, state: AgentState) -> dict[str, Any]:
        result, on_stage = state["result"], state.get("on_stage")
        mode = state.get("mode_override")
        _emit(on_stage, "query", "start", {"mode": mode})
        step = time.perf_counter()
        query = understand_query(
            state["question"],
            self.query_chat,
            cache=self.query_cache,
            recorder=state["recorder"],
            today=state["today"],
            limiter=self.limiter,
            **self.call_options,
        )
        result.timings_ms["query"] = _ms(step)
        used_mode = mode or query.mode
        route = query.route or "documents"
        result.mode = used_mode
        result.query = query.to_dict()
        result.route = {"route": route, "tool": query.tool, "raw": query.route_raw}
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
                "route": route,
                "tool": query.tool,
                "ms": result.timings_ms["query"],
            },
        )
        return {"query": query, "route": route, "tool": query.tool, "mode": used_mode}

    def _retrieve(self, state: AgentState) -> dict[str, Any]:
        result, on_stage = state["result"], state.get("on_stage")
        _emit(on_stage, "retrieve", "start", {"mode": state["mode"]})
        step = time.perf_counter()
        chunks, retrieval = self.retrieve(state["query"].query, state["mode"])
        result.timings_ms["retrieve"] = _ms(step)
        context = render_context(chunks, self.metadata, state["today"])
        result.retrieval = retrieval
        result.retrieved_k = len(context)
        return {"context": context}

    def _gate(self, state: AgentState) -> dict[str, Any]:
        result, on_stage = state["result"], state.get("on_stage")
        top1 = result.retrieval.get("dense_top1_cosine")
        would_refuse = self.gate_threshold is not None and (
            top1 is None or top1 < self.gate_threshold
        )
        gated_route = state["route"] == "documents"
        applied = bool(state.get("gate_on")) and gated_route
        result.gate = {
            "threshold": self.gate_threshold,
            "top1_cosine": top1,
            "top1_chunk": result.retrieval.get("dense_top1_chunk"),
            "would_refuse": would_refuse,
            "applied": applied,
            "route_gated": gated_route,
        }
        _emit(
            on_stage,
            "retrieve",
            "end",
            {
                "chunks": stage_chunks(state["context"]),
                "gate": result.gate,
                "ms": result.timings_ms["retrieve"],
            },
        )
        return {"refuse": "gate" if applied and would_refuse else None}

    def _extend(
        self, context: list[ContextChunk], additions: Sequence[corrective.Addition], today: date
    ) -> list[ContextChunk]:
        out = list(context)
        for addition in additions:
            meta = dict(addition.meta)
            meta["added_by"] = addition.source
            meta["source_url"] = self.source_urls.get(meta.get("slug") or "")
            out.append(render_chunk(len(out) + 1, meta, addition.text, self.metadata, today))
        return out

    def _correct(self, state: AgentState) -> dict[str, Any]:
        result, on_stage = state["result"], state.get("on_stage")
        today, mode = state["today"], state["mode"]
        context = list(state["context"])
        retrieved_k = len(context)
        _emit(on_stage, "correct", "start", {"route": state["route"]})
        step = time.perf_counter()
        will_follow_up = state["route"] == "documents" and self.followup
        reserved = corrective.FOLLOWUP_SLOTS if self.version.followup_slot and will_follow_up else 0
        additions, links = corrective.follow_links(
            context,
            state["question"],
            state["query"].query,
            self.index.nodes,
            self.index.allowed.get(mode),
            self.store,
            fit=self.version.links == "fit",
            budget=corrective.MAX_ADDED - reserved,
        )
        budget = corrective.MAX_ADDED - len(additions)
        context = self._extend(context, additions, today)
        after_links_k = len(context)
        followup: dict[str, Any] = {"ran": False}
        if will_follow_up and budget > 0:
            query = state["query"]
            grade = structured_call(
                self.grade_chat,
                corrective.GradeOutput,
                grade_messages(state["question"], query.query, context, today),
                recorder=state["recorder"],
                stage="grade",
                role="grade",
                limiter=self.limiter,
                **self.call_options,
            )
            result.timings_ms["grade"] = grade.latency_ms
            followup = {"ran": True, "ms": grade.latency_ms, "error": grade.error}
            if isinstance(grade.parsed, corrective.GradeOutput):
                verdict = grade.parsed
                followup.update(
                    complete=verdict.complete, missing=verdict.missing, query=verdict.query
                )
                if not verdict.complete and verdict.query.strip():
                    started = time.perf_counter()
                    hits, _ = self.retrieve(verdict.query.strip(), mode)
                    followup["retrieval_ms"] = _ms(started)
                    picks = corrective.followup_picks(
                        hits, context, limit=min(corrective.MAX_FOLLOWUP, budget)
                    )
                    context = self._extend(context, picks, today)
                    additions = additions + picks
        added = [
            {"n": retrieved_k + i, "chunk_id": a.chunk_id, "source": a.source, **a.detail}
            for i, a in enumerate(additions, start=1)
        ]
        result.corrective = {
            "rounds": 1 if additions or followup["ran"] else 0,
            "retrieved_k": retrieved_k,
            "after_links_k": after_links_k,
            "final_k": len(context),
            "added": added,
            "links": links,
            "followup": followup,
        }
        result.timings_ms["correct"] = _ms(step)
        _emit(
            on_stage,
            "correct",
            "end",
            {
                "added": added,
                "chunks": stage_chunks(context[retrieved_k:]),  # their labels, for display
                "followup": followup,
                "ms": result.timings_ms["correct"],
            },
        )
        return {"context": context}

    def _call_tools(self, state: AgentState) -> dict[str, Any]:
        result, on_stage = state["result"], state.get("on_stage")
        today = state["today"]
        context = state.get("context") or []
        _emit(on_stage, "tools", "start", {"tool": state.get("tool")})
        step = time.perf_counter()
        messages = answer_messages(
            state["question"], state["query"].query, context, today, self.answer_prompt
        )
        turn = tool_turn(
            self.answer_chat,
            tool_specs(CALC_TOOLS),
            messages,
            recorder=state["recorder"],
            stage="tools",
            role="answer",
            limiter=self.limiter,
            **self.call_options,
        )
        calls = []
        for call in turn.calls[:MAX_TOOL_CALLS]:
            started = time.perf_counter()
            name, args = str(call.get("name")), dict(call.get("args") or {})
            if name in CALC_TOOLS:
                output = run_tool(name, args, today=today)
            else:
                output = {"ok": False, "error": "unknown_tool", "message": f"Không có {name}."}
            rendered = render_tool_result(name, args, output, self.version.tool_results)
            calls.append(
                {
                    "name": name,
                    "args": args,
                    "id": call.get("id"),
                    "result": output,
                    "rendered": "\n".join(rendered),
                    "ms": _ms(started),
                }
            )
        result.tool_calls = calls
        result.timings_ms["tools"] = _ms(step)
        result.route["tool_turn"] = {
            "calls_asked": len(turn.calls),
            "calls_run": len(calls),
            "error": turn.error,
            "stop_reason": turn.stop_reason,
            "ms": turn.latency_ms,
        }
        _emit(
            on_stage,
            "tools",
            "end",
            {
                "calls": [
                    {
                        "name": c["name"],
                        "ok": c["result"].get("ok"),
                        "summary": tool_summary(c["name"], c["args"], c["result"]),
                        "result": tool_headline(c["name"], c["result"]),
                    }
                    for c in calls
                ],
                "error": turn.error,
                "ms": result.timings_ms["tools"],
            },
        )
        return {"tool_calls": calls}

    def _answer_node(self, state: AgentState) -> dict[str, Any]:
        result = state["result"]
        self._respond(
            result,
            state["question"],
            state["query"].query,
            state.get("context") or [],
            state["today"],
            state["recorder"],
            result.timings_ms,
            state.get("on_stage"),
            prompt=self.answer_prompt,
            tool_calls=state.get("tool_calls") or [],
        )
        return {"result": result}

    def _refuse(self, state: AgentState) -> dict[str, Any]:
        result = state["result"]
        by_route = state.get("refuse") != "gate"
        result.status = "refused_by_route" if by_route else "refused_by_gate"
        result.answer = GATE_REFUSAL_TEXT
        result.answerability = "none"
        return {"result": result}

    # --- one question -------------------------------------------------------------------------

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
        result = AnswerResult(
            question=question,
            mode=mode or "current",
            status="answered",
            answer="",
            answerability=None,
            pipeline="agent",
            gate={
                "threshold": self.gate_threshold,
                "top1_cosine": None,
                "top1_chunk": None,
                "would_refuse": False,
                "applied": False,
                "route_gated": False,
            },
        )
        state = self.graph.invoke(
            {
                "question": question,
                "mode_override": mode,
                "gate_on": gate,
                "on_stage": on_stage,
                "today": today,
                "recorder": recorder,
                "result": result,
                "context": [],
                "tool_calls": [],
                "refuse": None,
            }
        )
        result.context = [context_entry(c) for c in state.get("context") or []]
        return self._finish(result, recorder, started)
