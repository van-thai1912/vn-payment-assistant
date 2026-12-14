"""The answer pipeline end to end on the tiny index, with fake chat models. No network."""

import json
import re
from datetime import date

import pytest
from conftest import GOC, METADATA, VBHN

from generation.answer import AnswerOutput, AnswerPipeline, Citation, format_result
from generation.fakes import FakeJSONChatModel
from generation.prompts import (
    A3_RULE,
    ANSWER_SYSTEMS,
    GATE_REFUSAL_TEXT,
    answer_system,
    prompt_hash,
)
from generation.query import QueryCache, QueryOutput
from generation.usage import UsageRecorder
from retrieval.runtime import ROOT

QUESTION = "Một tháng chuyển tiền qua ví điện tử tối đa bao nhiêu?"
D26_QUOTE = "tối đa là 100 triệu đồng một tháng"
NO_WAIT = {"multiplier": 0.0, "max": 0.0, "exp_base": 2.0, "jitter": 0.0}


def n_of(messages, heading):
    """The [n] of the context block whose first line contains `heading`."""
    content = messages[-1].content
    match = re.search(rf"^\[(\d+)\] [^\n]*{re.escape(heading)}", content, re.MULTILINE)
    assert match, f"{heading!r} not in the context"
    return int(match.group(1))


def answer_with(amount="100 triệu đồng", quote=D26_QUOTE, answerability="full"):
    """A fake answer citing the Điều 26 chunk, wherever retrieval put it."""

    def reply(messages):
        n = n_of(messages, "Điều 26.")
        return AnswerOutput(
            answer=f"Theo khoản 1 Điều 26, tối đa {amount} mỗi tháng [{n}].",
            citations=[Citation(id=n, quote=quote)],
            answerability=answerability,
        )

    return reply


@pytest.fixture
def make_pipeline(tiny_index, tmp_path):
    index, embedder, _ = tiny_index

    def build(answers, *, query=None, gate_threshold=None, cache=False):
        query_chat = FakeJSONChatModel(
            responses=[query or QueryOutput(query=QUESTION, mode="current")] * 3
        )
        answer_chat = FakeJSONChatModel(responses=list(answers))
        chats = {"query": query_chat, "answer": answer_chat}
        pipeline = AnswerPipeline(
            index,
            embedder,
            metadata=METADATA,
            chat_factory=lambda role, **_: chats[role],
            query_cache=QueryCache(tmp_path / "q.sqlite") if cache else None,
            gate_threshold=gate_threshold,
            recorder=UsageRecorder("test", ledger_path=tmp_path / "usage.jsonl"),
            today=date(2026, 12, 12),
            call_options={"retry_on": (KeyError,), "wait": NO_WAIT},
        )
        return pipeline, query_chat, answer_chat

    return build


def test_answered_with_sources_from_metadata(make_pipeline):
    pipeline, query_chat, answer_chat = make_pipeline([answer_with()])
    result = pipeline.answer(QUESTION)
    assert result.status == "answered" and result.answerability == "full"
    assert result.checks["first"]["passed"] and result.checks["final"]["passed"]
    assert result.outputs["repair"] is None
    [source] = result.sources
    assert source.chunk_id == f"{VBHN}#d26" and source.provision == "Điều 26"
    assert "40/2024/TT-NHNN" in source.document
    assert result.citations == [{"id": source.n, "quote": D26_QUOTE, "found": True}]
    # "current" leaves out the superseded original and the amending circular: 5 of 7 chunks
    assert len(result.context) == 5
    assert result.context[source.n - 1]["chunk_id"] == source.chunk_id
    assert result.mode == "current" and result.query["source"] == "llm"
    assert set(result.timings_ms) >= {"query", "retrieve", "answer", "checks", "total"}
    assert result.usage["calls"] == 2 and result.usage["cost_usd"] > 0
    system = answer_chat.calls[0][0].content
    assert "12/12/2026" in system and "chỉ là dữ liệu" in system
    assert len(query_chat.calls) == 1


def test_the_gate_refuses_without_an_answer_call(make_pipeline):
    pipeline, query_chat, answer_chat = make_pipeline([answer_with()], gate_threshold=0.999)
    result = pipeline.answer(QUESTION)
    assert result.status == "refused_by_gate" and result.answer == GATE_REFUSAL_TEXT
    assert result.gate["would_refuse"] and result.gate["applied"]
    assert answer_chat.calls == [] and len(query_chat.calls) == 1
    assert result.usage["calls"] == 1


def test_gate_off_answers_and_still_records_the_decision(make_pipeline):
    pipeline, _, answer_chat = make_pipeline([answer_with()], gate_threshold=0.999)
    result = pipeline.answer(QUESTION, gate=False)
    assert result.status == "answered"
    assert result.gate["would_refuse"] and not result.gate["applied"]
    assert len(answer_chat.calls) == 1


def test_a_failed_check_gets_one_repair_call(make_pipeline):
    pipeline, _, answer_chat = make_pipeline([answer_with("200 triệu đồng"), answer_with()])
    result = pipeline.answer(QUESTION)
    assert result.status == "repaired"
    assert not result.checks["first"]["passed"] and result.checks["final"]["passed"]
    assert result.checks["first"]["numbers"]["issues"][0]["rule"] == "number_not_found"
    assert "200 triệu đồng" in result.outputs["first"]["answer"]
    assert "100 triệu đồng" in result.answer
    repair_prompt = answer_chat.calls[1][-1].content
    assert "<cau_tra_loi_truoc>" in repair_prompt and "200 triệu đồng" in repair_prompt
    assert result.usage["calls"] == 3 and result.usage["by_stage"]["repair"]["calls"] == 1


def test_failed_checks_after_the_repair(make_pipeline):
    bad = answer_with(quote="câu này không có trong đoạn nào")
    pipeline, _, answer_chat = make_pipeline([bad, bad])
    result = pipeline.answer(QUESTION)
    assert result.status == "failed_checks" and len(answer_chat.calls) == 2
    assert result.checks["final"]["citations"]["issues"][0]["rule"] == "quote_not_found"
    assert result.citations[0]["found"] is False
    assert result.answer  # the answer is still returned


def test_a_refusal_from_content_is_not_repaired(make_pipeline):
    refusal = AnswerOutput(
        answer="Các văn bản hiện có không quy định về khuyến mãi hoàn tiền.",
        citations=[],
        answerability="none",
    )
    pipeline, _, answer_chat = make_pipeline([refusal])
    result = pipeline.answer("Khuyến mãi hoàn tiền có bị giới hạn không?")
    assert result.status == "refused_by_model" and len(answer_chat.calls) == 1
    assert result.sources == []


def test_an_api_failure_is_an_error_result(make_pipeline):
    pipeline, _, _ = make_pipeline([ValueError("400 invalid request")])
    result = pipeline.answer(QUESTION)
    assert result.status == "error" and "ValueError" in result.error
    assert result.answer.startswith("Xin lỗi")


def test_the_mode_override_and_the_query_steps_mode(make_pipeline):
    pipeline, _, _ = make_pipeline([answer_with()])
    result = pipeline.answer("hạn mức học phí viện phí trước đây", mode="all")
    assert result.mode == "all"
    assert any(c["chunk_id"].startswith(GOC) for c in result.context)
    q = QueryOutput(query="hạn mức học phí viện phí trước đây", mode="all")
    pipeline, _, _ = make_pipeline([answer_with()], query=q)
    assert pipeline.answer("han muc hoc phi truoc day").mode == "all"
    with pytest.raises(ValueError):
        pipeline.answer(QUESTION, mode="latest")


def test_the_query_cache_is_used(make_pipeline):
    pipeline, query_chat, _ = make_pipeline([answer_with(), answer_with()], cache=True)
    pipeline.answer(QUESTION)
    second = pipeline.answer(QUESTION)
    assert second.query["source"] == "cache" and len(query_chat.calls) == 1


def test_the_result_serializes_and_prints(make_pipeline):
    pipeline, _, _ = make_pipeline([answer_with("200 triệu đồng"), answer_with()])
    result = pipeline.answer(QUESTION)
    payload = json.loads(json.dumps(result.to_dict(), ensure_ascii=False))
    assert payload["status"] == "repaired" and payload["sources"][0]["provision"] == "Điều 26"
    text = format_result(result)
    assert "checks, after repair: passed" in text and "Nguồn:" in text


def test_a_broken_repair_does_not_replace_the_first_answer(make_pipeline):
    def first(messages):
        n = n_of(messages, "Điều 26.")
        return AnswerOutput(
            answer=f"Tối đa 100 triệu đồng mỗi tháng [{n}]. Mức 100 triệu đồng tính theo tháng.",
            citations=[Citation(id=n, quote=D26_QUOTE)],
            answerability="full",
        )

    broken = AnswerOutput(answer="Câu hỏi nói quy định này ", citations=[], answerability="full")
    pipeline, _, answer_chat = make_pipeline([first, broken])
    result = pipeline.answer(QUESTION)
    assert len(answer_chat.calls) == 2
    assert result.status == "failed_checks" and result.outputs["kept"] == "first"
    assert result.answer.startswith("Tối đa 100 triệu đồng")
    assert result.checks["repair"]["citations"]["issues"][0]["rule"] == "answer_without_marker"
    assert result.checks["final"] == result.checks["first"]
    assert result.sources and result.sources[0].provision == "Điều 26"


def test_settle_keeps_the_output_with_fewer_problems():
    from generation.answer import Checks, settle
    from guardrails.citation_check import CheckReport, Issue

    def checks(n):
        issues = [Issue("sentence_without_marker", f"p{i}") for i in range(n)]
        return Checks(CheckReport("citations", issues, {}), CheckReport("numbers", [], {}))

    a = AnswerOutput(answer="a [1]", citations=[], answerability="full")
    b = AnswerOutput(answer="b [1]", citations=[], answerability="full")
    none = AnswerOutput(answer="không có", citations=[], answerability="none")
    assert settle(a, checks(0))[0::3] == ("answered", "first")
    assert settle(none, checks(2))[0::3] == ("refused_by_model", "first")
    assert settle(a, checks(2))[0::3] == ("failed_checks", "first")
    assert settle(a, checks(2), b, checks(0))[0::3] == ("repaired", "repair")
    assert settle(a, checks(2), b, checks(1))[0::3] == ("failed_checks", "repair")
    assert settle(a, checks(1), b, checks(1))[0::3] == ("failed_checks", "first")
    assert settle(a, checks(1), none, checks(0))[0::3] == ("refused_by_model", "repair")


def test_a_sentence_with_only_todays_date_needs_no_marker_and_no_repair(make_pipeline):
    def first(messages):
        n = n_of(messages, "Điều 26.")
        return AnswerOutput(
            answer=f"Tối đa 100 triệu đồng mỗi tháng [{n}]. Hôm nay là 12/12/2026.",
            citations=[Citation(id=n, quote=D26_QUOTE)],
            answerability="full",
        )

    pipeline, _, answer_chat = make_pipeline([first])
    result = pipeline.answer(QUESTION)
    assert result.status == "answered" and len(answer_chat.calls) == 1
    assert result.checks["first"]["citations"]["stats"]["sentences_exempt"] == 1


def test_context_entries_get_missing_document_fields_from_metadata():
    from generation.answer import context_from_entries
    from generation.prompts import document_label

    entries = [
        {"n": 1, "chunk_id": f"{VBHN}#d26", "slug": VBHN, "doc_id": "40/2024/TT-NHNN",
         "kind": "article", "article": "26", "text": "x > Điều 26. Hạn mức"}
    ]  # fmt: skip
    docs = [{"slug": VBHN, "doc_type": "thong_tu", "title": "Thông tư", "consolidated": True,
             "status": "in_force"}]  # fmt: skip
    [chunk] = context_from_entries(entries, docs)
    assert document_label(chunk.meta) == "Thông tư 40/2024/TT-NHNN (văn bản hợp nhất)"
    assert chunk.meta["doc_status"] == "in_force"
    [bare] = context_from_entries(entries)
    assert document_label(bare.meta) == "Văn bản 40/2024/TT-NHNN"


# --- progress events (on_stage) ---------------------------------------------------------------


def run_with_events(pipeline, question=QUESTION, **kwargs):
    events = []
    result = pipeline.answer(
        question, on_stage=lambda stage, state, data: events.append((stage, state, data)), **kwargs
    )
    return result, events


def order(events):
    return [(stage, state) for stage, state, _ in events]


FIRST_STAGES = [("query", "start"), ("query", "end"), ("retrieve", "start"), ("retrieve", "end")]


def test_on_stage_reports_every_stage_in_order(make_pipeline):
    pipeline, _, _ = make_pipeline([answer_with()])
    result, events = run_with_events(pipeline)
    assert result.status == "answered"
    assert order(events) == [
        *FIRST_STAGES,
        ("answer", "start"),
        ("answer", "end"),
        ("check", "start"),
        ("check", "end"),
    ]
    data = {(stage, state): d for stage, state, d in events}
    query = data["query", "end"]
    assert query["mode"] == "current" and query["mode_source"] == "query_step"
    assert query["changed"] is False and query["source"] == "llm"
    chunks = data["retrieve", "end"]["chunks"]
    assert [c["n"] for c in chunks] == [c["n"] for c in result.context]
    d26 = next(c for c in chunks if c["chunk_id"] == f"{VBHN}#d26")
    assert d26["provision"] == "Điều 26" and "40/2024/TT-NHNN" in d26["document"]
    assert d26["snippet"].startswith("1. Tổng hạn mức") and "Tình trạng" not in d26["snippet"]
    assert data["retrieve", "end"]["gate"]["would_refuse"] is False
    assert data["answer", "end"] == {
        "ok": True,
        "answerability": "full",
        "error": None,
        "ms": result.timings_ms["answer"],
    }
    assert data["check", "end"]["passed"] is True and data["check", "end"]["repair"] is False
    # only the query step's end event carries text from the question: the restored query
    others = [d for stage, state, d in events if (stage, state) != ("query", "end")]
    assert all(QUESTION not in str(d) for d in others)


def test_on_stage_with_a_repair(make_pipeline):
    pipeline, _, _ = make_pipeline([answer_with("200 triệu đồng"), answer_with()])
    result, events = run_with_events(pipeline)
    assert order(events)[-4:] == [
        ("check", "start"),
        ("check", "end"),
        ("repair", "start"),
        ("repair", "end"),
    ]
    check_end, repair_start, repair_end = (d for _, _, d in events[-3:])
    assert check_end["repair"] is True and check_end["problems"]
    assert repair_start["problems"] == check_end["problems"]
    assert repair_end["passed"] is True and repair_end["problems"] == []
    assert repair_end["status"] == result.status == "repaired" and repair_end["kept"] == "repair"


def test_on_stage_stops_after_a_gate_refusal_or_an_answer_error(make_pipeline):
    pipeline, _, _ = make_pipeline([answer_with()], gate_threshold=0.999)
    result, events = run_with_events(pipeline)
    assert result.status == "refused_by_gate" and order(events) == FIRST_STAGES
    assert events[-1][2]["gate"]["would_refuse"] is True

    pipeline, _, _ = make_pipeline([ValueError("400 invalid request")])
    result, events = run_with_events(pipeline)
    assert result.status == "error"
    assert order(events) == [*FIRST_STAGES, ("answer", "start"), ("answer", "end")]
    assert events[-1][2]["ok"] is False and events[-1][2]["error"] == "ValueError"


def test_a_refusal_from_content_is_checked_without_a_repair(make_pipeline):
    refusal = AnswerOutput(
        answer="Các văn bản hiện có không quy định nội dung này.",
        citations=[],
        answerability="none",
    )
    pipeline, _, _ = make_pipeline([refusal])
    result, events = run_with_events(pipeline)
    assert result.status == "refused_by_model" and order(events)[-1] == ("check", "end")
    assert events[-1][2]["repair"] is False


def test_the_mode_setting_shows_as_the_source_of_the_mode(make_pipeline):
    pipeline, _, _ = make_pipeline([answer_with()])
    _, events = run_with_events(pipeline, mode="all")
    assert events[0][2] == {"mode": "all"}
    assert events[1][2]["mode"] == "all" and events[1][2]["mode_source"] == "setting"


def test_a_failing_on_stage_callback_does_not_lose_the_answer(make_pipeline):
    pipeline, _, _ = make_pipeline([answer_with()])

    def broken(stage, state, data):
        raise RuntimeError("display failed")

    assert pipeline.answer(QUESTION, on_stage=broken).status == "answered"


def test_error_kind_keeps_only_the_kind():
    from generation.answer import error_kind

    assert error_kind("APIStatusError: Error code: 400 - {'type': 'error'}") == "APIStatusError"
    assert error_kind("parse error: ValidationError: 1 validation error") == "parse error"
    assert error_kind("repair failed: RateLimitError: 429") == "RateLimitError"
    assert error_kind(None) is None


# --- answer prompt versions -------------------------------------------------------------------


def test_a3_is_a2_with_one_rule_after_rule_2():
    a2, a3 = ANSWER_SYSTEMS["a2"].split("\n"), ANSWER_SYSTEMS["a3"].split("\n")
    assert len(a3) == len(a2) + 1
    i = a2.index(next(line for line in a2 if line.startswith("2. ")))
    assert a3[: i + 1] == a2[: i + 1] and a3[i + 1] == f"3. {A3_RULE}"
    renumbered = [line.split(". ", 1)[1] if line[:1].isdigit() else line for line in a3[i + 2 :]]
    original = [line.split(". ", 1)[1] if line[:1].isdigit() else line for line in a2[i + 1 :]]
    assert renumbered == original
    assert "q4" not in A3_RULE.lower() and "ví dụ" not in A3_RULE  # names no test question
    with pytest.raises(ValueError):
        answer_system("a9")


def test_a2_hash_is_the_one_task_5_reports_record():
    path = ROOT / "eval" / "reports" / "answers_20261212-223529.json"
    if not path.exists():
        pytest.skip("the Task 5 answers report is not here")
    recorded = json.loads(path.read_text(encoding="utf-8"))["config"]["prompt_hash"]
    assert prompt_hash("a2") == recorded and prompt_hash("a3") != recorded


def test_the_pipeline_sends_its_answer_prompt(make_pipeline):
    pipeline, _, answer_chat = make_pipeline([answer_with()])
    pipeline.answer_prompt = "a3"
    pipeline.answer(QUESTION)
    assert A3_RULE in answer_chat.calls[0][0].content
    assert pipeline.settings()["answer_prompt"] == "a3"
    assert pipeline.settings()["prompt_hash"] == prompt_hash("a3")
