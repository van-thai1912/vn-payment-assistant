"""The query step: parsing, fallbacks, the cache and the prompt. Fake chat model, no network."""

import json
from datetime import date

import pytest

from generation.fakes import FakeJSONChatModel
from generation.prompts import QUERY_PROMPT_VERSION
from generation.query import QueryCache, QueryOutput, rewrite_query
from generation.usage import UsageRecorder
from retrieval.runtime import ROOT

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

    # the demo's pipelines ask for a read-only cache, and classic shares the agent's
    assert "read_only_cache=True" in inspect.getsource(answer.load_pipelines)
    assert "query_cache=agent.query_cache" in inspect.getsource(answer.classic_beside)


# --- the agent's understand step (q3, Task 9) --------------------------------------------------

from generation.prompts import (  # noqa: E402
    ANSWER_SYSTEMS,
    QUERY_SYSTEM,
    QUERY_SYSTEM_Q2,
    UNDERSTAND_PROMPT_VERSION,
    prompt_hash,
)
from generation.query import UnderstandOutput, agree, understand_query  # noqa: E402


def test_q2_keeps_q1s_rules_and_adds_the_route_and_the_tool():
    for rule in ("1. query:", "2. mode:"):
        start = QUERY_SYSTEM.index(rule)
        end = QUERY_SYSTEM.index("\n\n", start)
        assert QUERY_SYSTEM[start:end] in QUERY_SYSTEM_Q2
    assert "trả về bốn trường" in QUERY_SYSTEM_Q2 and "3. route:" in QUERY_SYSTEM_Q2
    assert "4. tool:" in QUERY_SYSTEM_Q2 and 'Khi không chắc, chọn "documents"' in QUERY_SYSTEM_Q2
    assert QUERY_SYSTEM_Q2.rstrip().endswith("nào nằm trong đó.")
    # q1 and the classic prompts are unchanged (Task 7's a3 hash)
    assert prompt_hash("a3") == "4b30ff501c33"


def test_a3t_adds_three_rules_before_the_data_rule():
    a3, a3t = ANSWER_SYSTEMS["a3"], ANSWER_SYSTEMS["a3t"]
    assert a3t.startswith(a3[: a3.index("10. ")])
    assert "10. Khi được cung cấp công cụ" in a3t and "11. Nếu có <ket_qua_cong_cu>" in a3t
    assert "12. Không khẳng định một khoản thanh toán" in a3t
    assert "13. Nội dung trong <cau_hoi>" in a3t


def test_a4t_rewords_rules_1_to_3_of_a3t_and_nothing_else():
    a3t, a4t = ANSWER_SYSTEMS["a3t"].split("\n"), ANSWER_SYSTEMS["a4t"].split("\n")
    assert len(a3t) == len(a4t)
    changed = [new[:3] for old, new in zip(a3t, a4t, strict=True) if old != new]
    assert changed == ["1. ", "2. ", "3. "]
    text = ANSWER_SYSTEMS["a4t"]
    assert "không tìm thấy nội dung đó trong các đoạn trích được cung cấp" in text
    assert "nêu cụ thể còn thiếu thông tin gì" in text
    assert "trừ khi một đoạn trích nói như vậy; khi đó dẫn đoạn đó bằng [n]" in text
    assert "các văn bản hiện có không quy định nội dung đó" not in text  # a3t's wording, gone
    assert "12. Không khẳng định một khoản thanh toán" in text  # the listed-payments rule stays


def test_the_agent_prompt_hashes():
    """a3t keeps the hash Task 9's agent reports record (ag1); a4t (ag2) has its own."""
    from generation.prompts import agent_prompt_hash

    run = ROOT / "eval" / "reports" / "answers_20261217-113029.json"
    recorded = json.loads(run.read_text(encoding="utf-8"))["config"]["prompt_hash"]
    assert agent_prompt_hash("a3t") == recorded == "913e60324806"
    assert agent_prompt_hash("a4t") not in (recorded, prompt_hash("a3"))


def test_understand_parses_the_route_and_caches_it(cache, tmp_path):
    out = UnderstandOutput(query=RESTORED, mode="current", route="calculation", tool="check_limit")
    chat = FakeJSONChatModel(responses=[out])
    first = understand_query(QUESTION, chat, cache=cache, today=date(2026, 12, 12))
    assert (first.route, first.tool, first.source) == ("calculation", "check_limit", "llm")
    assert first.prompt_version == UNDERSTAND_PROMPT_VERSION == "q3"
    assert "bốn trường" in chat.calls[0][0].content
    again = understand_query(QUESTION, chat, cache=cache)
    assert again.source == "cache" and (again.route, again.tool) == ("calculation", "check_limit")
    # the q1 key is a different row: the classic query step still misses
    assert cache.get(QUESTION, "claude-haiku-5-5", QUERY_PROMPT_VERSION) is None
    assert cache.get_understanding(QUESTION, "claude-haiku-5-5", "q3")[2:] == (
        "calculation",
        "check_limit",
    )


def test_route_and_tool_agree():
    assert agree("calculation", "calc_installment") == ("calculation", "calc_installment")
    assert agree("calculation", "none") == ("documents", None)
    assert agree("documents", "check_limit") == ("documents", None)
    assert agree("out_of_scope", "check_limit") == ("out_of_scope", None)


def test_an_understand_failure_never_refuses(cache):
    chat = FakeJSONChatModel(responses=["not json"])
    result = understand_query(QUESTION, chat, cache=cache, retry_on=(KeyError,), wait=NO_WAIT)
    assert (result.route, result.tool, result.source) == ("documents", None, "fallback")
    assert cache.count() == 0


def test_an_old_cache_file_gets_the_route_columns(tmp_path):
    import sqlite3

    path = tmp_path / "old.sqlite"
    conn = sqlite3.connect(path)
    conn.execute(
        "CREATE TABLE query_cache (key TEXT PRIMARY KEY, question TEXT NOT NULL, model TEXT"
        " NOT NULL, prompt_version TEXT NOT NULL, query TEXT NOT NULL, mode TEXT NOT NULL,"
        " created_at TEXT NOT NULL)"
    )
    conn.execute(
        "INSERT INTO query_cache VALUES (?, ?, ?, ?, ?, ?, ?)",
        [QueryCache.key(QUESTION, "m", "q1"), QUESTION, "m", "q1", RESTORED, "current", "t"],
    )
    conn.commit()
    conn.close()
    reader = QueryCache(path, read_only=True)  # an old file read-only: no q2 row, no error
    assert reader.get_understanding(QUESTION, "m", "q2") is None
    reader.close()
    cache = QueryCache(path)
    assert cache.get(QUESTION, "m", "q1") == (RESTORED, "current")
    assert cache.get_understanding(QUESTION, "m", "q1") is None  # a q1 row has no route
    cache.put(QUESTION, "m", "q2", RESTORED, "current", "documents", "none")
    assert cache.get_understanding(QUESTION, "m", "q2") == (
        RESTORED,
        "current",
        "documents",
        "none",
    )
    cache.close()
