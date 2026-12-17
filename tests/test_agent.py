"""The agent graph on the tiny index, with fake chat models: routing, the gate on the documents
route only, tools, the graded follow-up and checks c3. No network."""

import re
from datetime import date

import pytest
from conftest import METADATA, VBHN

from generation.agent import AGENT_VERSIONS, AgentPipeline
from generation.answer import AnswerOutput, Citation, check_answer, format_result
from generation.corrective import GradeOutput
from generation.fakes import FakeJSONChatModel
from generation.prompts import AGENT_ANSWER_PROMPT_VERSION, GATE_REFUSAL_TEXT, ContextChunk
from generation.query import UnderstandOutput
from generation.usage import UsageRecorder
from tools import CALC_TOOLS

TODAY = date(2026, 12, 12)
NO_WAIT = {"multiplier": 0.0, "max": 0.0, "exp_base": 2.0, "jitter": 0.0}
LIMIT_Q = "Một tháng chuyển tiền qua ví điện tử tối đa bao nhiêu?"
LOAN_Q = "Vay 15 triệu, lãi 20% một năm, trả góp đều trong 6 tháng thì mỗi tháng trả bao nhiêu?"
FIT_Q = "Tháng này mình đã chuyển qua ví 83 triệu, chuyển thêm 20 triệu có vượt hạn mức không?"
LOAN_ARGS = {"principal": 15_000_000, "annual_rate_percent": 20, "months": 6,
             "method": "equal_payment"}  # fmt: skip
FIT_ARGS = {"limit_kind": "general", "used_this_month": 83_000_000,
            "planned_amount": 20_000_000}  # fmt: skip


def understood(query, route="documents", tool="none", mode="current"):
    return UnderstandOutput(query=query, mode=mode, route=route, tool=tool)


def n_of(messages, heading):
    match = re.search(rf"^\[(\d+)\] [^\n]*{re.escape(heading)}", messages[-1].content, re.M)
    assert match, f"{heading!r} not in the context"
    return int(match.group(1))


def cites_article_26(messages):
    n = n_of(messages, "Điều 26.")
    return AnswerOutput(
        answer=f"Theo khoản 1 Điều 26, tối đa 100 triệu đồng mỗi tháng [{n}].",
        citations=[Citation(id=n, quote="tối đa là 100 triệu đồng một tháng")],
        answerability="full",
    )


@pytest.fixture
def make_agent(tiny_index, tmp_path):
    index, embedder, _ = tiny_index

    def build(understanding, answers=(), grades=(), *, gate_threshold=None, followup=True,
              top_k=8, version="ag1"):  # fmt: skip
        chats = {
            "query": FakeJSONChatModel(responses=[understanding] * 3),
            "answer": FakeJSONChatModel(responses=list(answers)),
            "grade": FakeJSONChatModel(responses=list(grades)),
        }
        agent = AgentPipeline(
            index,
            embedder,
            metadata=METADATA,
            store=None,
            followup=followup,
            chat_factory=lambda role, **_: chats[role],
            gate_threshold=gate_threshold,
            version=version,
            top_k=top_k,
            recorder=UsageRecorder("test", ledger_path=tmp_path / "usage.jsonl"),
            today=TODAY,
            call_options={"retry_on": (KeyError,), "wait": NO_WAIT},
        )
        return agent, chats

    return build


COMPLETE = GradeOutput(complete=True, missing="", query="")


def test_documents_route_answers_after_a_complete_grade(make_agent):
    agent, chats = make_agent(understood(LIMIT_Q), [cites_article_26], [COMPLETE])
    result = agent.answer(LIMIT_Q)
    assert result.pipeline == "agent" and result.status == "answered"
    assert result.route["route"] == "documents" and result.route["tool"] is None
    assert result.corrective["rounds"] == 1 and result.corrective["added"] == []
    assert result.corrective["followup"]["complete"] is True
    assert len(chats["grade"].calls) == 1 and len(chats["answer"].calls) == 1
    assert chats["answer"].bound == [] and result.tool_calls == []
    assert result.retrieved_k == len(result.context) == 5
    assert "<ket_qua_cong_cu>" not in chats["answer"].calls[0][-1].content
    system = chats["answer"].calls[0][0].content
    assert "100 triệu đồng một tháng hay không" in system  # the listed-payments rule (a3t)
    assert result.usage["by_stage"]["grade"]["calls"] == 1
    assert {"query", "retrieve", "correct", "grade", "answer", "total"} <= set(result.timings_ms)
    assert "route: documents" in format_result(result)


def test_out_of_scope_route_refuses_without_retrieval(make_agent):
    question = "Giá vàng miếng hôm nay là bao nhiêu?"
    agent, chats = make_agent(understood(question, route="out_of_scope"))
    result = agent.answer(question)
    assert result.status == "refused_by_route" and result.answer == GATE_REFUSAL_TEXT
    assert result.answerability == "none" and result.context == [] and result.retrieval == {}
    assert chats["answer"].calls == [] and chats["grade"].calls == []
    assert result.gate["would_refuse"] is False and result.usage["calls"] == 1


def test_the_gate_refuses_only_on_the_documents_route(make_agent):
    agent, chats = make_agent(understood(LIMIT_Q), [cites_article_26], gate_threshold=0.999)
    result = agent.answer(LIMIT_Q)
    assert result.status == "refused_by_gate" and result.gate["applied"]
    assert chats["answer"].calls == [] and chats["grade"].calls == []
    # gate=False (the evaluation): the decision is recorded and the answer still runs
    agent, _ = make_agent(understood(LIMIT_Q), [cites_article_26], [COMPLETE],
                          gate_threshold=0.999)  # fmt: skip
    off = agent.answer(LIMIT_Q, gate=False)
    assert off.status == "answered" and off.gate["would_refuse"] and not off.gate["applied"]


def test_a_calculation_without_documents_calls_its_tool_and_retrieves_nothing(make_agent):
    reply = AnswerOutput(
        answer="Mỗi tháng bạn trả 2.647.842 đồng, theo cách trả góp đều với lãi tháng bằng lãi"
        " năm chia 12. Nếu muốn, trợ lý có thể tính lại theo cách khác.",
        citations=[],
        answerability="full",
    )
    agent, chats = make_agent(
        understood(LOAN_Q, route="calculation", tool="calc_installment"),
        [{"tool_calls": [{"name": "calc_installment", "args": LOAN_ARGS}]}, reply],
    )
    result = agent.answer(LOAN_Q)
    assert result.status == "answered", result.checks
    assert result.retrieval == {} and result.context == [] and chats["grade"].calls == []
    [bound] = chats["answer"].bound
    assert [t["name"] for t in bound["tools"]] == list(CALC_TOOLS)
    assert bound["tool_choice"] == "auto"
    [call] = result.tool_calls
    assert call["result"]["ok"] and call["result"]["first_payment"] == 2_647_842
    assert "2.647.842 đồng" in call["rendered"]
    final_prompt = chats["answer"].calls[1][-1].content
    assert "<ket_qua_cong_cu>" in final_prompt and "2.647.842 đồng" in final_prompt
    assert "(không có đoạn trích nào" in final_prompt
    [source] = result.sources
    assert source.n == 0 and source.label.startswith("Công cụ tính toán: calc_installment")
    assert "15.000.000 đồng, 20%/năm, 6 tháng, trả góp đều" in source.provision
    assert result.usage["by_stage"]["tools"]["calls"] == 1


def test_check_limit_retrieves_records_the_gate_but_never_applies_it(make_agent):
    def reply(messages):
        n = n_of(messages, "Điều 26.")
        return AnswerOutput(
            answer=f"Có vượt: hạn mức tối đa là 100 triệu đồng một tháng [{n}]. Bạn chỉ còn"
            " 17.000.000 đồng nên khoản 20 triệu đồng sẽ vượt.",
            citations=[Citation(id=n, quote="tối đa là 100 triệu đồng một tháng")],
            answerability="full",
        )

    agent, chats = make_agent(
        understood(FIT_Q, route="calculation", tool="check_limit"),
        [{"tool_calls": [{"name": "check_limit", "args": FIT_ARGS}]}, reply],
        gate_threshold=0.999,
    )
    result = agent.answer(FIT_Q)
    assert result.status == "answered", result.checks
    assert result.gate["would_refuse"] and not result.gate["applied"]
    assert not result.gate["route_gated"] and chats["grade"].calls == []
    [call] = result.tool_calls
    assert call["result"]["as_of"] == "2026-12-12"  # the pipeline's today
    assert (call["result"]["remaining"], call["result"]["fits"]) == (17_000_000, False)
    assert [s.chunk_id for s in result.sources] == [f"{VBHN}#d26", "tool:check_limit"]


def test_a_tool_turn_without_a_call_still_answers(make_agent):
    agent, chats = make_agent(
        understood(FIT_Q, route="calculation", tool="check_limit"),
        ["Câu hỏi không đủ số liệu.", cites_article_26],
    )
    result = agent.answer(FIT_Q)
    assert result.tool_calls == [] and result.route["tool_turn"]["calls_asked"] == 0
    assert result.status == "answered"
    assert "<ket_qua_cong_cu>" not in chats["answer"].calls[1][-1].content


def test_an_incomplete_grade_adds_at_most_two_followup_chunks(make_agent):
    grade = GradeOutput(complete=False, missing="dữ liệu sinh trắc học",
                        query="dữ liệu sinh trắc học mua bán dữ liệu cá nhân")  # fmt: skip
    agent, chats = make_agent(understood(LIMIT_Q), [cites_article_26], [grade], top_k=2)
    result = agent.answer(LIMIT_Q)
    corrective = result.corrective
    assert corrective["followup"]["complete"] is False
    assert isinstance(corrective["followup"]["retrieval_ms"], float)
    assert corrective["retrieved_k"] == 2 and 1 <= corrective["final_k"] - 2 <= 2
    added = [e for e in result.context if e["added_by"] == "followup"]
    assert len(added) == corrective["final_k"] - 2
    assert [e["n"] for e in result.context] == list(range(1, corrective["final_k"] + 1))
    assert {e["chunk_id"] for e in added}.isdisjoint({e["chunk_id"] for e in result.context[:2]})
    assert [a["source"] for a in corrective["added"]] == ["followup"] * len(added)


def test_followup_off_makes_no_grade_call(make_agent):
    agent, chats = make_agent(understood(LIMIT_Q), [cites_article_26], followup=False)
    result = agent.answer(LIMIT_Q)
    assert chats["grade"].calls == [] and result.corrective["followup"] == {"ran": False}
    assert result.corrective["rounds"] == 0


def test_an_understand_failure_falls_back_to_the_documents_route(make_agent):
    agent, _ = make_agent(ValueError("400"), [cites_article_26], [COMPLETE])
    result = agent.answer(LIMIT_Q)
    assert result.query["source"] == "fallback" and result.route["route"] == "documents"
    assert result.status == "answered"


def test_a_calculation_without_a_tool_reads_as_documents(make_agent):
    agent, chats = make_agent(understood(LIMIT_Q, route="calculation", tool="none"),
                              [cites_article_26], [COMPLETE])  # fmt: skip
    result = agent.answer(LIMIT_Q)
    assert result.route["route"] == "documents" and chats["answer"].bound == []


def test_agent_settings_name_its_prompts_and_caps(make_agent):
    agent, _ = make_agent(understood(LIMIT_Q))
    settings = agent.settings()
    assert settings["pipeline"] == "agent" and settings["answer_prompt"] == "a3t"
    assert settings["understand_prompt"] == "q3" and settings["grade_prompt"] == "g1"
    assert settings["corrective"]["max_added"] == 6 and settings["tools"] == list(CALC_TOOLS)
    assert agent.answer_prompt == AGENT_ANSWER_PROMPT_VERSION
    nodes = set(agent.graph.get_graph().nodes)
    assert {"understand", "retrieve", "gate", "correct", "call_tools", "answer", "refuse"} <= nodes


# --- agent versions (Task 10) -----------------------------------------------------------------


def test_agent_versions_fix_their_switches(make_agent):
    ag1, _ = make_agent(understood(LIMIT_Q))
    ag2, _ = make_agent(understood(LIMIT_Q), version="ag2")
    s1, s2 = ag1.settings(), ag2.settings()
    assert (s1["agent_version"], s1["answer_prompt"], s1["tool_results"]) == ("ag1", "a3t", "r1")
    assert (s2["agent_version"], s2["answer_prompt"], s2["tool_results"]) == ("ag2", "a4t", "r2")
    assert (s1["corrective"]["links"], s1["corrective"]["followup_slots"]) == ("all", 0)
    assert (s2["corrective"]["links"], s2["corrective"]["followup_slots"]) == ("fit", 1)
    assert s2["agent_switches"] == {"name": "ag2", "links": "fit", "followup_slot": True,
                                    "answer_prompt": "a4t", "tool_results": "r2"}  # fmt: skip
    assert AGENT_VERSIONS["ag1"].answer_prompt == AGENT_ANSWER_PROMPT_VERSION
    # ag3: ag2 with Task 9's prompt a3t, the same prompt hash as ag1's
    ag3, _ = make_agent(understood(LIMIT_Q), version="ag3")
    s3 = ag3.settings()
    assert (s3["agent_version"], s3["answer_prompt"], s3["tool_results"]) == ("ag3", "a3t", "r2")
    assert (s3["corrective"]["links"], s3["corrective"]["followup_slots"]) == ("fit", 1)
    assert s3["prompt_hash"] == s1["prompt_hash"] != s2["prompt_hash"]
    with pytest.raises(ValueError):
        make_agent(understood(LIMIT_Q), version="ag9")


@pytest.mark.parametrize(
    ("version", "route", "followup", "budget"),
    [
        ("ag1", "documents", True, 6),
        ("ag2", "documents", True, 5),  # one slot kept for the graded follow-up
        ("ag2", "documents", False, 6),  # no follow-up, no slot kept
        ("ag2", "check_limit", True, 6),  # the calculation route has no follow-up
    ],
)
def test_ag2_keeps_one_slot_for_the_followup(make_agent, monkeypatch, version, route, followup,
                                              budget):  # fmt: skip
    seen = {}

    def spy(*args, fit=False, budget=6, **kwargs):
        seen.update(fit=fit, budget=budget)
        return [], {"rule": "fit" if fit else "all", "budget": budget}

    monkeypatch.setattr("generation.corrective.follow_links", spy)
    if route == "check_limit":
        und = understood(FIT_Q, route="calculation", tool="check_limit")
        answers = [{"tool_calls": [{"name": "check_limit", "args": FIT_ARGS}]}, cites_article_26]
    else:
        und, answers = understood(LIMIT_Q), [cites_article_26]
    agent, _ = make_agent(und, answers, [COMPLETE], followup=followup, version=version)
    result = agent.answer(FIT_Q if route == "check_limit" else LIMIT_Q)
    assert seen == {"fit": version == "ag2", "budget": budget}
    assert result.corrective["links"]["budget"] == budget


def test_ag2_answers_with_a4t_and_r2_tool_results(make_agent):
    reply = AnswerOutput(answer="Mỗi tháng bạn trả 2.647.842 đồng.", citations=[],
                         answerability="full")  # fmt: skip
    tool = {"tool_calls": [{"name": "calc_installment", "args": LOAN_ARGS}]}
    results = {}
    for version in ("ag1", "ag2"):
        agent, chats = make_agent(understood(LOAN_Q, route="calculation", tool="calc_installment"),
                                  [tool, reply], version=version)  # fmt: skip
        result = agent.answer(LOAN_Q)
        results[version] = (result, chats["answer"].calls[1])
    (r1, msgs1), (r2, msgs2) = results["ag1"], results["ag2"]
    monthly = "Lãi suất tháng = lãi suất năm / 12 = 20% / 12 ≈ 1,667%/tháng"
    assert monthly not in r1.tool_calls[0]["rendered"] and monthly in r2.tool_calls[0]["rendered"]
    assert monthly in msgs2[-1].content  # the model reads what the checks read
    assert "các văn bản hiện có không quy định nội dung đó" in msgs1[0].content  # a3t
    assert "không tìm thấy nội dung đó trong các đoạn trích" in msgs2[0].content  # a4t


def test_the_correct_and_tools_events_carry_labels(make_agent):
    grade = GradeOutput(complete=False, missing="x", query="dữ liệu cá nhân")
    agent, _ = make_agent(understood(LIMIT_Q), [cites_article_26], [grade], top_k=2,
                          version="ag2")  # fmt: skip
    events = []
    agent.answer(LIMIT_Q, on_stage=lambda stage, state, data: events.append((stage, state, data)))
    [correct] = [d for s, st, d in events if s == "correct" and st == "end"]
    assert correct["chunks"] and len(correct["chunks"]) == len(correct["added"])
    assert {"n", "document", "provision", "snippet"} <= set(correct["chunks"][0])
    agent, _ = make_agent(understood(LOAN_Q, route="calculation", tool="calc_installment"),
                          [{"tool_calls": [{"name": "calc_installment", "args": LOAN_ARGS}]},
                           AnswerOutput(answer="2.647.842 đồng.", citations=[],
                                        answerability="full")])  # fmt: skip
    events.clear()
    agent.answer(LOAN_Q, on_stage=lambda stage, state, data: events.append((stage, state, data)))
    [tools] = [d for s, st, d in events if s == "tools" and st == "end"]
    assert tools["calls"][0]["summary"].startswith("15.000.000 đồng, 20%/năm, 6 tháng")


# --- checks c3 --------------------------------------------------------------------------------


def _chunk():
    text = "Thông tư > Điều 26. Hạn mức\nTình trạng: đang có hiệu lực.\n1. Tối đa 100 triệu đồng."
    return ContextChunk(1, f"{VBHN}#d26", {"slug": VBHN, "article": "26", "kind": "article",
                                           "chunk_id": f"{VBHN}#d26"}, text, "")  # fmt: skip


def test_c3_accepts_tool_numbers_and_is_c2_without_them():
    answer = AnswerOutput(answer="Bạn còn 17.000.000 đồng.", citations=[], answerability="full")
    texts = ["Còn bao nhiêu?"]
    plain = check_answer(answer, [_chunk()], texts, TODAY)
    assert not plain.passed  # no tool: the number is unsupported and the answer cites nothing
    rules = {i.rule for i in plain.citations.issues + plain.numbers.issues}
    assert "number_not_found" in rules
    with_tool = check_answer(answer, [_chunk()], texts, TODAY, ["- Còn lại 17.000.000 đồng"])
    assert with_tool.numbers.passed and with_tool.citations.stats["sentences_exempt"] == 1
    # with context, the answer must still cite a chunk somewhere (rule 5)
    assert {i.rule for i in with_tool.citations.issues} == {"answer_without_marker"}
    tool_only = check_answer(answer, [], texts, TODAY, ["- Còn lại 17.000.000 đồng"])
    assert tool_only.passed


def test_the_grader_reads_each_block_cut_short():
    from generation.prompts import compact_block, grade_messages

    long = ContextChunk(
        1, f"{VBHN}#d1", {}, "Thông tư > Điều 1\nTình trạng: x.\n" + "chữ " * 300, ""
    )
    cut = compact_block(long)
    assert cut.text.startswith("Thông tư > Điều 1\nTình trạng: x.\n") and cut.text.endswith(" …")
    assert len(cut.text) < 600 and compact_block(_chunk()).text == _chunk().text
    human = grade_messages("Hỏi?", None, [long], TODAY)[1].content
    assert human.count("chữ") < 130 and "<tai_lieu>" in human
