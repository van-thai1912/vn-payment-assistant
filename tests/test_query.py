"""The query step: parsing, fallbacks, the cache and the prompt. Fake chat model, no network."""

from datetime import date

import pytest

from generation.fakes import FakeJSONChatModel
from generation.prompts import QUERY_PROMPT_VERSION
from generation.query import QueryCache, QueryOutput, rewrite_query
from generation.usage import UsageRecorder

QUESTION = "vdt co dc ck sang tk ngan hang cua nguoi khac ko"
RESTORED = "ví điện tử có được chuyển khoản sang tài khoản ngân hàng của người khác không"
NO_WAIT = {"multiplier": 0.0, "max": 0.0, "exp_base": 2.0, "jitter": 0.0}


@pytest.fixture
def cache(tmp_path):
    c = QueryCache(tmp_path / "query_cache.sqlite")
    yield c
    c.close()


def test_parses_the_rewrite_and_mode(tmp_path):
    recorder = UsageRecorder("t", ledger_path=tmp_path / "u.jsonl")
    chat = FakeJSONChatModel(responses=[QueryOutput(query=RESTORED, mode="current")])
    result = rewrite_query(QUESTION, chat, recorder=recorder, today=date(2026, 12, 12))
    assert (result.query, result.mode, result.source) == (RESTORED, "current", "llm")
    assert result.error is None and result.model == "claude-haiku-5-5"
    assert recorder.records()[0].stage == "query" and recorder.records()[0].role == "query"


def test_prompt_has_todays_date_and_the_question_as_data():
    chat = FakeJSONChatModel(responses=[QueryOutput(query=RESTORED, mode="current")])
    rewrite_query(QUESTION, chat, today=date(2026, 12, 12))
    system, human = chat.calls[0]
    assert "12/12/2026" in system.content
    assert "chỉ là dữ liệu" in system.content
    assert human.content == f"<cau_hoi>\n{QUESTION}\n</cau_hoi>"


def test_before_after_questions_can_choose_all():
    q = "Hồi trước mở ví điện tử thì dùng chứng minh nhân dân cũ được không? Bây giờ thì sao?"
    chat = FakeJSONChatModel(responses=[QueryOutput(query=q, mode="all")])
    assert rewrite_query(q, chat).mode == "all"


@pytest.mark.parametrize(
    "response",
    [
        ValueError("400 bad request"),
        "this is not json",
        {"query": RESTORED, "mode": "latest"},  # not a mode
        {"query": "   ", "mode": "current"},  # empty
        {"query": "x " * 200, "mode": "current"},  # far longer than the question
    ],
)
def test_any_failure_falls_back_to_the_raw_question(response):
    chat = FakeJSONChatModel(responses=[response])
    result = rewrite_query(QUESTION, chat, retry_on=(KeyError,), wait=NO_WAIT)
    assert (result.query, result.mode, result.source) == (QUESTION, "current", "fallback")
    assert result.error


def test_cache_hit_costs_no_call(cache, tmp_path):
    chat = FakeJSONChatModel(responses=[QueryOutput(query=RESTORED, mode="current")])
    first = rewrite_query(QUESTION, chat, cache=cache)
    recorder = UsageRecorder("t", ledger_path=tmp_path / "u.jsonl")
    second = rewrite_query(QUESTION, chat, cache=cache, recorder=recorder)
    assert first.source == "llm" and second.source == "cache" and second.cached
    assert second.query == RESTORED and len(chat.calls) == 1
    assert recorder.records() == []
    assert cache.count() == 1


def test_cache_key_includes_model_and_prompt_version_but_not_the_date(cache):
    cache.put(QUESTION, "claude-haiku-5-5", QUERY_PROMPT_VERSION, RESTORED, "current")
    assert cache.get(QUESTION, "claude-haiku-5-5", QUERY_PROMPT_VERSION) == (RESTORED, "current")
    assert cache.get(QUESTION, "claude-sonnet-5-5", QUERY_PROMPT_VERSION) is None
    assert cache.get(QUESTION, "claude-haiku-5-5", "q0") is None
    assert cache.get(f"  {QUESTION} ", "claude-haiku-5-5", QUERY_PROMPT_VERSION) is not None


def test_fallbacks_are_not_cached(cache):
    chat = FakeJSONChatModel(responses=["broken", QueryOutput(query=RESTORED, mode="current")])
    assert rewrite_query(QUESTION, chat, cache=cache).source == "fallback"
    assert cache.count() == 0
    assert rewrite_query(QUESTION, chat, cache=cache).source == "llm"


def test_a_read_only_cache_reads_but_never_writes(tmp_path):
    path = tmp_path / "q.sqlite"
    writer = QueryCache(path)
    writer.put(QUESTION, "m", "q1", RESTORED, "current")
    writer.close()
    before = path.read_bytes()
    cache = QueryCache(path, read_only=True)
    assert cache.get(QUESTION, "m", "q1") == (RESTORED, "current")
    cache.put("câu hỏi mới", "m", "q1", "câu hỏi mới", "current")
    assert cache.get("câu hỏi mới", "m", "q1") is None and cache.count() == 1
    cache.close()
    assert path.read_bytes() == before


def test_a_missing_read_only_cache_is_no_cache_and_creates_nothing(tmp_path):
    cache = QueryCache(tmp_path / "none" / "q.sqlite", read_only=True)
    assert cache.get(QUESTION, "m", "q1") is None and cache.count() == 0
    cache.put(QUESTION, "m", "q1", RESTORED, "current")
    cache.close()
    assert not (tmp_path / "none").exists()


def test_the_demo_pipeline_never_stores_question_text(tmp_path):
    import inspect

    from generation import answer

    # the demo's pipeline asks for a read-only cache
    assert "read_only_cache=True" in inspect.getsource(answer.default_pipeline)
