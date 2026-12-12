"""The model factory, structured calls with retries, and the request limiter. No network."""

import asyncio
import threading
import time

import pytest
from langchain_core.messages import HumanMessage
from pydantic import BaseModel, SecretStr

from generation.fakes import FakeJSONChatModel
from generation.llm import (
    ANTHROPIC_BASE_URL,
    ROLES,
    MissingAPIKeyError,
    RequestLimiter,
    astructured_call,
    make_chat_model,
    model_info,
    retryable_errors,
    structured_call,
)
from generation.settings import Settings
from generation.usage import UsageRecorder

NO_WAIT = {"multiplier": 0.0, "max": 0.0, "exp_base": 2.0, "jitter": 0.0}


def settings(**kwargs):
    return Settings(_env_file=None, **{"llm_api_key": SecretStr("test-key"), **kwargs})


@pytest.fixture(autouse=True)
def no_llm_env(monkeypatch):
    for name in ("LLM_PROVIDER", "LLM_API_KEY", "LLM_MODEL", "LLM_BASE_URL"):
        monkeypatch.delenv(name, raising=False)


# --- factory ----------------------------------------------------------------------------------


def test_anthropic_model_per_role_with_the_explicit_key(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "env-key-that-must-not-be-used")
    for role, spec in ROLES.items():
        chat = make_chat_model(role, settings())
        assert chat.anthropic_api_key.get_secret_value() == "test-key"
        assert chat.anthropic_api_url == ANTHROPIC_BASE_URL
        assert chat.max_tokens == spec.max_tokens
        assert chat.reasoning_effort == spec.effort
        assert chat.max_retries == 0
    assert make_chat_model("answer", settings()).model == "claude-haiku-5-5"
    assert make_chat_model("calibration", settings()).model == "claude-sonnet-5-5"
    assert make_chat_model("judge", settings(judge_model="claude-sonnet-5-5")).model == (
        "claude-sonnet-5-5"
    )


def test_no_sampling_parameters_reach_the_request():
    chat = make_chat_model("answer", settings())
    payload = chat._get_request_payload([HumanMessage("xin chào")])
    assert not {"temperature", "top_p", "top_k"} & set(payload)
    assert not {"temperature", "top_p", "top_k"} & set(payload.get("extra_body") or {})
    assert payload["output_config"] == {"effort": "medium"}
    assert payload["max_tokens"] == 8192


def test_effort_override_and_validation():
    assert make_chat_model("answer", settings(), effort="low").reasoning_effort == "low"
    with pytest.raises(ValueError):
        make_chat_model("answer", settings(), effort="extreme")
    with pytest.raises(ValueError):
        make_chat_model("writer", settings())


def test_refuses_to_build_without_a_key():
    with pytest.raises(MissingAPIKeyError):
        make_chat_model("answer", Settings(_env_file=None))


def test_openai_compat_needs_a_base_url_and_uses_temperature_zero():
    with pytest.raises(ValueError):
        make_chat_model("answer", settings(llm_provider="openai_compat"))
    chat = make_chat_model(
        "answer",
        Settings(
            _env_file=None, llm_provider="openai_compat", llm_base_url="http://localhost:8000/v1"
        ),
    )
    assert type(chat).__name__ == "ChatOpenAI"
    assert chat.temperature == 0
    assert chat.openai_api_base == "http://localhost:8000/v1"
    assert chat.max_retries == 0


def test_model_info_for_reports():
    info = model_info("query", settings())
    assert info == {
        "role": "query",
        "provider": "anthropic",
        "model": "claude-haiku-5-5",
        "max_tokens": 2048,
        "effort": "low",
        "sampling": "model defaults (no temperature, top_p or top_k)",
    }


def test_retryable_errors_cover_rate_limit_and_overload():
    import anthropic

    errors = retryable_errors()
    assert anthropic.RateLimitError in errors and anthropic.OverloadedError in errors
    assert anthropic.BadRequestError not in errors


# --- structured calls -------------------------------------------------------------------------


class Answer(BaseModel):
    answer: str
    score: int


class Transient(Exception):
    status_code = 429


def test_structured_call_parses_and_records(tmp_path):
    recorder = UsageRecorder("t", ledger_path=tmp_path / "u.jsonl")
    chat = FakeJSONChatModel(responses=[{"answer": "đúng", "score": 3}])
    result = structured_call(
        chat, Answer, [HumanMessage("?")], recorder=recorder, stage="answer", role="answer"
    )
    assert result.ok and result.parsed == Answer(answer="đúng", score=3)
    assert result.stop_reason == "end_turn"
    assert '"đúng"' in result.raw_text
    assert recorder.records()[0].stage == "answer"


def test_structured_call_retries_transient_errors(tmp_path):
    recorder = UsageRecorder("t", ledger_path=tmp_path / "u.jsonl")
    chat = FakeJSONChatModel(responses=[Transient("429"), {"answer": "ok", "score": 1}])
    result = structured_call(
        chat,
        Answer,
        [HumanMessage("?")],
        recorder=recorder,
        stage="answer",
        role="answer",
        retry_on=(Transient,),
        wait=NO_WAIT,
    )
    assert result.ok
    statuses = [r.status for r in recorder.records()]
    assert statuses == ["error", "ok"]


def test_structured_call_returns_errors_instead_of_raising(tmp_path):
    chat = FakeJSONChatModel(responses=["not json at all"])
    result = structured_call(chat, Answer, [HumanMessage("?")], stage="answer", role="answer")
    assert not result.ok and result.error.startswith("parse error")
    boom = FakeJSONChatModel(responses=[ValueError("bad request")])
    result = structured_call(boom, Answer, [HumanMessage("?")], stage="answer", role="answer")
    assert result.parsed is None and "ValueError" in result.error
    gone = FakeJSONChatModel(responses=[Transient("429")] * 3)
    result = structured_call(
        gone,
        Answer,
        [HumanMessage("?")],
        stage="answer",
        role="answer",
        retry_on=(Transient,),
        attempts=3,
        wait=NO_WAIT,
    )
    assert result.parsed is None and "Transient" in result.error
    assert len(gone.calls) == 3


def test_async_structured_call():
    chat = FakeJSONChatModel(responses=[{"answer": "a", "score": 2}])
    result = asyncio.run(
        astructured_call(chat, Answer, [HumanMessage("?")], stage="ragas", role="judge")
    )
    assert result.parsed == Answer(answer="a", score=2)


# --- limiter ----------------------------------------------------------------------------------


def test_limiter_caps_requests_in_flight():
    limiter = RequestLimiter(limit=2, log=lambda _: None)
    peak, lock = [0], threading.Lock()

    def work():
        with limiter.slot():
            with lock:
                peak[0] = max(peak[0], limiter.active)
            time.sleep(0.02)

    threads = [threading.Thread(target=work) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert peak[0] == 2 and limiter.active == 0


def test_limiter_lowers_after_rate_limit_strikes():
    messages = []
    limiter = RequestLimiter(limit=4, lowered=2, strikes=3, log=messages.append)
    limiter.note_rate_limit()
    limiter.note_rate_limit()
    assert limiter.limit == 4
    limiter.note_rate_limit()
    assert limiter.limit == 2 and limiter.lowered_at is not None and messages
    report = limiter.report()
    assert report["lowered_to"] == 2 and report["rate_limit_errors"] == 3


def test_async_limiter_slots():
    limiter = RequestLimiter(limit=1, log=lambda _: None)
    order = []

    async def job(name):
        async with limiter.aslot():
            order.append((name, limiter.active))
            await asyncio.sleep(0.01)

    async def main():
        await asyncio.gather(job("a"), job("b"), job("c"))

    asyncio.run(main())
    assert [active for _, active in order] == [1, 1, 1] and limiter.active == 0
