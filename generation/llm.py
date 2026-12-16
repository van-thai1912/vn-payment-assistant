"""The one chat-model factory, structured calls with retries, and the request limiter.

make_chat_model(role) builds every chat model of the project, from generation.settings:
- LLM_PROVIDER=anthropic: ChatAnthropic with LLM_API_KEY passed explicitly (it refuses to build
  without one, so the SDK never falls back to another credential), the base URL fixed to
  https://api.anthropic.com, max_retries=0 (structured_call retries, where attempts can be
  counted) and a 120 s timeout. It sets no temperature, top_p or top_k: Claude Haiku 5.5 and
  Sonnet 5.5 return a 400 for non-default values, and langchain-anthropic sends
  anthropic-version 2023-06-01, where only temperature 1 is accepted. Thinking stays at the
  model's default (adaptive); the role sets effort and max_tokens, and thinking tokens count as
  output and toward max_tokens.
- LLM_PROVIDER=openai_compat: ChatOpenAI against LLM_BASE_URL (a vLLM server, say), temperature 0.

Roles: query (the query step and the agent's understand step), answer (answers, repairs and the
agent's tool turn), grade (the agent's graded follow-up, Task 9), judge (RAGAS), calibration
(judge calibration, a later phase).

structured_call() asks for a pydantic schema through native structured output
(with_structured_output(method="json_schema", include_raw=True)) and retries rate limits (429),
overload (529), other server errors and connection errors with exponential jitter: 2 s doubling,
at most 60 s per wait, 6 attempts. Each attempt holds a slot of the process-wide RequestLimiter:
at most 4 requests in flight, lowered to 2 after 3 rate-limit errors in a run.

tool_turn() (Task 9) is one call with tools bound (bind_tools, tool_choice auto by default), with
the same retries, limiter and usage recording; it returns the tool calls the model asked for and
never executes them.

LangSmith tracing stays off unless LANGSMITH_TRACING is set explicitly.
"""

from __future__ import annotations

import asyncio
import os
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, SecretStr

from generation.settings import Settings, get_settings
from retrieval.runtime import now_vn

os.environ.setdefault("LANGSMITH_TRACING", "false")
os.environ.setdefault("LANGCHAIN_TRACING_V2", "false")

ANTHROPIC_BASE_URL = "https://api.anthropic.com"
REQUEST_TIMEOUT_S = 120.0
RETRY_ATTEMPTS = 6
RETRY_WAIT = {"multiplier": 2.0, "max": 60.0, "exp_base": 2.0, "jitter": 1.0}
MAX_IN_FLIGHT = 4
LOWERED_IN_FLIGHT = 2
RATE_LIMIT_STRIKES = 3
EFFORTS = ("low", "medium", "high", "xhigh", "max")
LLM_PACKAGES = ("langchain-core", "langchain-anthropic", "langchain-openai", "anthropic", "ragas")


@dataclass(frozen=True)
class RoleSpec:
    model_setting: str  # the Settings attribute holding the model id
    max_tokens: int
    effort: str


ROLES: dict[str, RoleSpec] = {
    "query": RoleSpec("llm_model", 2048, "low"),
    "answer": RoleSpec("llm_model", 8192, "medium"),
    "grade": RoleSpec("llm_model", 2048, "low"),
    "judge": RoleSpec("judge_model", 8192, "low"),
    "calibration": RoleSpec("calibration_model", 8192, "medium"),
}


class MissingAPIKeyError(RuntimeError):
    pass


def _spec(role: str) -> RoleSpec:
    if role not in ROLES:
        raise ValueError(f"role must be one of {sorted(ROLES)}, not {role!r}")
    return ROLES[role]


def model_info(role: str, settings: Settings | None = None, effort: str | None = None) -> dict:
    """What make_chat_model(role) builds, for reports."""
    settings = settings or get_settings()
    spec = _spec(role)
    info: dict[str, Any] = {
        "role": role,
        "provider": settings.llm_provider,
        "model": getattr(settings, spec.model_setting),
        "max_tokens": spec.max_tokens,
    }
    if settings.llm_provider == "anthropic":
        info["effort"] = effort or spec.effort
        info["sampling"] = "model defaults (no temperature, top_p or top_k)"
    else:
        info["temperature"] = 0
    return info


def make_chat_model(role: str, settings: Settings | None = None, *, effort: str | None = None):
    """The chat model for a role. `effort` overrides the role's default (Anthropic only)."""
    settings = settings or get_settings()
    spec = _spec(role)
    model = getattr(settings, spec.model_setting)
    if effort is not None and effort not in EFFORTS:
        raise ValueError(f"effort must be one of {EFFORTS}, not {effort!r}")
    if settings.llm_provider == "anthropic":
        if not settings.has_api_key:
            raise MissingAPIKeyError(
                "LLM_API_KEY is not set in .env; the factory passes the key explicitly and will"
                " not let the SDK pick up another credential"
            )
        from langchain_anthropic import ChatAnthropic

        return ChatAnthropic(
            model=model,
            api_key=settings.llm_api_key,
            base_url=ANTHROPIC_BASE_URL,
            max_tokens=spec.max_tokens,
            effort=effort or spec.effort,
            max_retries=0,
            timeout=REQUEST_TIMEOUT_S,
        )
    if settings.llm_provider == "openai_compat":
        if not settings.llm_base_url:
            raise ValueError("LLM_PROVIDER=openai_compat needs LLM_BASE_URL")
        from langchain_openai import ChatOpenAI

        key = settings.llm_api_key if settings.has_api_key else SecretStr("EMPTY")
        return ChatOpenAI(
            model=model,
            base_url=settings.llm_base_url,
            api_key=key,
            temperature=0,
            max_tokens=spec.max_tokens,
            max_retries=0,
            timeout=REQUEST_TIMEOUT_S,
        )
    raise ValueError(f"unknown LLM_PROVIDER {settings.llm_provider!r}")


def retryable_errors() -> tuple[type[BaseException], ...]:
    """Errors worth another attempt: rate limits, overload, server and connection errors."""
    errors: list[type[BaseException]] = [TimeoutError, ConnectionError]
    try:
        import anthropic
    except ImportError:
        pass
    else:
        errors += [
            anthropic.RateLimitError,
            anthropic.OverloadedError,
            anthropic.InternalServerError,
            anthropic.APIConnectionError,
        ]
    try:
        import openai
    except ImportError:
        pass
    else:
        errors += [openai.RateLimitError, openai.InternalServerError, openai.APIConnectionError]
    return tuple(errors)


# --- request limiter --------------------------------------------------------------------------


class RequestLimiter:
    """At most `limit` requests in flight across threads and event loops. After
    `strikes` rate-limit errors the limit drops to `lowered` for the rest of the process."""

    def __init__(
        self,
        limit: int = MAX_IN_FLIGHT,
        lowered: int = LOWERED_IN_FLIGHT,
        strikes: int = RATE_LIMIT_STRIKES,
        log: Callable[[str], Any] = print,
    ) -> None:
        self.initial_limit = limit
        self.limit = limit
        self.lowered = lowered
        self.strikes = strikes
        self.log = log
        self.active = 0
        self.rate_limits = 0
        self.lowered_at: str | None = None
        self._cond = threading.Condition()

    def note_rate_limit(self) -> None:
        with self._cond:
            self.rate_limits += 1
            if self.rate_limits >= self.strikes and self.limit > self.lowered:
                self.limit = self.lowered
                self.lowered_at = now_vn().isoformat(timespec="seconds")
                self.log(
                    f"[limiter] {self.rate_limits} rate-limit errors: at most {self.limit}"
                    " requests in flight from now on"
                )

    def _try_acquire(self) -> bool:
        if self.active < self.limit:
            self.active += 1
            return True
        return False

    def _release(self) -> None:
        with self._cond:
            self.active -= 1
            self._cond.notify_all()

    @contextmanager
    def slot(self) -> Iterator[None]:
        with self._cond:
            while not self._try_acquire():
                self._cond.wait(timeout=0.5)
        try:
            yield
        finally:
            self._release()

    @asynccontextmanager
    async def aslot(self):
        while True:
            with self._cond:
                if self._try_acquire():
                    break
            await asyncio.sleep(0.05)
        try:
            yield
        finally:
            self._release()

    def report(self) -> dict[str, Any]:
        return {
            "max_in_flight": self.initial_limit,
            "lowered_to": self.limit if self.limit != self.initial_limit else None,
            "lowered_at": self.lowered_at,
            "rate_limit_errors": self.rate_limits,
            "rule": f"at most {self.initial_limit} requests in flight; {self.lowered} after"
            f" {self.strikes} rate-limit errors",
        }


LIMITER = RequestLimiter()


# --- structured calls -------------------------------------------------------------------------


@dataclass
class StructuredResult:
    parsed: BaseModel | None
    error: str | None
    stop_reason: str | None
    raw_text: str | None
    latency_ms: float

    @property
    def ok(self) -> bool:
        return self.parsed is not None and self.error is None


def _runnable(
    chat: Any,
    schema: type[BaseModel],
    retry_on: tuple[type[BaseException], ...] | None,
    attempts: int,
    wait: dict[str, float] | None,
) -> Any:
    runnable = chat.with_structured_output(schema, method="json_schema", include_raw=True)
    return runnable.with_retry(
        retry_if_exception_type=retry_on or retryable_errors(),
        wait_exponential_jitter=True,
        exponential_jitter_params=wait or RETRY_WAIT,
        stop_after_attempt=attempts,
    )


def _config(recorder: Any, stage: str, role: str) -> dict[str, Any]:
    return {
        "callbacks": [recorder] if recorder is not None else [],
        "metadata": {"stage": stage, "role": role},
        "run_name": stage,
    }


def _result(out: Any, started: float) -> StructuredResult:
    ms = round((time.perf_counter() - started) * 1000.0, 1)
    raw = out.get("raw") if isinstance(out, dict) else None
    parsed = out.get("parsed") if isinstance(out, dict) else None
    parsing_error = out.get("parsing_error") if isinstance(out, dict) else None
    meta = getattr(raw, "response_metadata", None) or {}
    stop_reason = meta.get("stop_reason")
    raw_text = str(raw.text) if raw is not None else None
    error = None
    if parsed is None:
        if parsing_error is not None:
            error = f"parse error: {type(parsing_error).__name__}: {parsing_error}"
        else:
            error = f"no parsed output (stop_reason {stop_reason})"
    return StructuredResult(parsed, error, stop_reason, raw_text, ms)


def _failure(exc: BaseException, started: float) -> StructuredResult:
    ms = round((time.perf_counter() - started) * 1000.0, 1)
    return StructuredResult(None, f"{type(exc).__name__}: {exc}", None, None, ms)


def structured_call(
    chat: Any,
    schema: type[BaseModel],
    messages: Sequence[Any],
    *,
    recorder: Any = None,
    stage: str,
    role: str,
    limiter: RequestLimiter | None = None,
    retry_on: tuple[type[BaseException], ...] | None = None,
    attempts: int = RETRY_ATTEMPTS,
    wait: dict[str, float] | None = None,
) -> StructuredResult:
    """One structured call: the parsed schema object, or an error. Never raises."""
    limiter = limiter or LIMITER
    started = time.perf_counter()
    try:
        runnable = _runnable(chat, schema, retry_on, attempts, wait)
        with limiter.slot():
            out = runnable.invoke(list(messages), config=_config(recorder, stage, role))
    except Exception as exc:  # every failure becomes a result
        return _failure(exc, started)
    return _result(out, started)


@dataclass
class ToolTurn:
    """The tool calls one model turn asked for: [{"name", "args", "id"}], plus its text."""

    calls: list[dict[str, Any]]
    text: str | None
    error: str | None
    stop_reason: str | None
    latency_ms: float


def tool_turn(
    chat: Any,
    tools: Sequence[dict[str, Any]],
    messages: Sequence[Any],
    *,
    recorder: Any = None,
    stage: str,
    role: str,
    tool_choice: str | dict[str, Any] | None = "auto",
    limiter: RequestLimiter | None = None,
    retry_on: tuple[type[BaseException], ...] | None = None,
    attempts: int = RETRY_ATTEMPTS,
    wait: dict[str, float] | None = None,
) -> ToolTurn:
    """One call with `tools` bound. Never raises; executes nothing."""
    limiter = limiter or LIMITER
    started = time.perf_counter()
    try:
        runnable = chat.bind_tools(list(tools), tool_choice=tool_choice).with_retry(
            retry_if_exception_type=retry_on or retryable_errors(),
            wait_exponential_jitter=True,
            exponential_jitter_params=wait or RETRY_WAIT,
            stop_after_attempt=attempts,
        )
        with limiter.slot():
            message = runnable.invoke(list(messages), config=_config(recorder, stage, role))
    except Exception as exc:  # every failure becomes a result
        failed = _failure(exc, started)
        return ToolTurn([], None, failed.error, None, failed.latency_ms)
    ms = round((time.perf_counter() - started) * 1000.0, 1)
    calls = [
        {"name": call.get("name"), "args": dict(call.get("args") or {}), "id": call.get("id")}
        for call in getattr(message, "tool_calls", None) or []
    ]
    meta = getattr(message, "response_metadata", None) or {}
    text = str(message.text) if getattr(message, "text", None) else None
    return ToolTurn(calls, text, None, meta.get("stop_reason"), ms)


async def astructured_call(
    chat: Any,
    schema: type[BaseModel],
    messages: Sequence[Any],
    *,
    recorder: Any = None,
    stage: str,
    role: str,
    limiter: RequestLimiter | None = None,
    retry_on: tuple[type[BaseException], ...] | None = None,
    attempts: int = RETRY_ATTEMPTS,
    wait: dict[str, float] | None = None,
) -> StructuredResult:
    """The async form of structured_call (for RAGAS)."""
    limiter = limiter or LIMITER
    started = time.perf_counter()
    try:
        runnable = _runnable(chat, schema, retry_on, attempts, wait)
        async with limiter.aslot():
            out = await runnable.ainvoke(list(messages), config=_config(recorder, stage, role))
    except Exception as exc:  # every failure becomes a result
        return _failure(exc, started)
    return _result(out, started)
