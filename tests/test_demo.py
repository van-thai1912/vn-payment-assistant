"""The demo's logic (app/demo.py) with fake models and hand-made results. No network, no browser,
and Chainlit is never imported."""

import json
import sys
from datetime import date

import pytest
from conftest import METADATA, VBHN

from app.demo import (
    MODE_ITEMS,
    MODE_VALUES,
    PIPELINE_ITEMS,
    QUESTIONS_PER_SESSION,
    SOURCES_PANEL_TITLE,
    STAGE_TITLES,
    STARTERS,
    STARTERS_REPORT,
    PipelineLoader,
    SpendGuard,
    document_lines,
    final_message,
    is_loopback,
    loader_error_text,
    local_origins,
    pipeline_choice,
    privacy_report,
    render_stage,
    run_starters,
    status_message,
    strip_external_links,
    welcome_text,
)
from eval.agent_metrics import (
    appendix_second_hop,
    calculation_metrics,
    refusal_layer,
    tool_call_metrics,
)
from eval.answer_eval import REPORTS_DIR, expected_answerability, norm_question
from eval.retrieval import DEV_TESTSETS, load_questions
from generation.agent import AGENT_STAGES, DEFAULT_AGENT_VERSION
from generation.answer import STAGES, AnswerOutput, AnswerPipeline, AnswerResult, Citation, Source
from generation.fakes import FakeJSONChatModel
from generation.query import QueryOutput
from generation.usage import CallRecord, UsageRecorder, append_ledger
from ingestion.metadata import load_metadata

TODAY = date(2026, 12, 13)
CHUNK_TEXT = (
    "40/2024/TT-NHNN – Thông tư (văn bản hợp nhất) > Điều 26. Hạn mức giao dịch qua ví điện tử\n"
    "Tình trạng: đang có hiệu lực (văn bản hợp nhất); áp dụng từ 05/11/2025.\n"
    "1. Tổng hạn mức giao dịch qua các ví điện tử cá nhân tối đa là 100 triệu đồng một tháng."
)


def test_the_demo_logic_does_not_import_chainlit():
    assert "chainlit" not in sys.modules


def test_the_mode_setting_has_auto_current_and_all():
    assert list(MODE_ITEMS.values()) == ["auto", "current", "all"]
    assert MODE_VALUES == {"auto": None, "current": "current", "all": "all"}
    assert set(STAGE_TITLES) == set(AGENT_STAGES) and set(STAGES) <= set(AGENT_STAGES)


def test_the_pipeline_setting_defaults_to_the_agent():
    assert list(PIPELINE_ITEMS.values()) == ["agent", "classic"]
    assert "mặc định" in next(iter(PIPELINE_ITEMS))
    assert pipeline_choice("classic") == "classic" and pipeline_choice("agent") == "agent"
    assert pipeline_choice(None) == pipeline_choice("other") == "agent"


# --- starters ---------------------------------------------------------------------------------


def test_every_starter_is_a_test_set_question_that_passed_every_check():
    questions = {q["id"]: q for path in DEV_TESTSETS for q in load_questions(path)}
    report = json.loads((REPORTS_DIR / STARTERS_REPORT).read_text(encoding="utf-8"))
    # the run of the agent the demo answers with: ag1 (Task 9's run, before version names; its
    # prompt a3t has the hash ag1 keeps), checks c3, the 140 development questions
    assert DEFAULT_AGENT_VERSION == "ag1"
    config = report["config"]["pipeline"]
    assert (config["pipeline"], config["answer_prompt"], config["prompt_hash"]) == (
        "agent", "a3t", "913e60324806",
    )  # fmt: skip
    assert report["checks_version"] == "c3" and len(report["questions"]) == 140
    records = {r["id"]: r for r in report["questions"]}
    assert [s.id for s in STARTERS] == ["p2-08", "p2-12", "q23", "q30", "q49"]
    run_day = report["timestamp"][:10]
    for starter in STARTERS:
        question = questions[starter.id]
        assert question["question"] == starter.question and question["type"] == starter.type
        assert question["verified"] is True
        record = records[starter.id]
        assert record["checks"]["first"]["passed"] and record["checks"]["final"]["passed"]
        assert record["answerability"] == expected_answerability(starter.type)
        assert record["mode_predicted"] == question["mode"]
        if starter.type == "out_of_scope":
            assert refusal_layer(record) in ("route", "model")
        else:
            assert record["status"] == "answered"  # passed on the first pass, no repair
        if question.get("expected_tool"):  # p2-08 and p2-12: the right call and the right amount
            assert tool_call_metrics([record], run_day)["tool_and_args_correct"] == 1
            assert calculation_metrics([record])["correct"] == 1
        if starter.type == "no_diacritics":
            restored = norm_question(record["query"]["query"])
            assert restored == norm_question(question["question_accented"])
        assert starter.label and len(starter.label) <= 60
    # q23's Phụ lục 02 gold came from an appendix link, not from retrieval
    hop = appendix_second_hop([records["q23"]])["rows"]
    assert hop == [{"id": "q23", "in_retrieved": False, "in_after_links": True, "in_final": True}]
    assert [s.show_step for s in STARTERS] == [None, "tools", "correct", None, None]


# --- welcome ----------------------------------------------------------------------------------


def test_the_welcome_text_lists_the_corpus_from_metadata():
    metadata = load_metadata()
    lines = document_lines(metadata, TODAY)
    assert len(lines) == 6  # the documents with a file; 22/2026 and 436/2026 have none
    text = welcome_text(metadata, TODAY)
    for doc_id in ("40/2024/TT-NHNN", "41/2025/TT-NHNN", "52/2024/NĐ-CP", "50/2024/TT-NHNN",
                   "91/2025/QH15"):  # fmt: skip
        assert doc_id in text
    assert "không phải tư vấn pháp lý" in text
    assert "tính trả góp, lãi tiền gửi và hạn mức ví điện tử bằng công cụ" in text
    assert "tác tử (mặc định) hoặc một lượt" in text
    vbhn = next(line for line in lines if "văn bản hợp nhất" in line and "40/2024" in line)
    assert "22/2026/TT-NHNN" in vbhn and "19/05/2026" in vbhn
    security = next(line for line in lines if "50/2024/TT-NHNN" in line)
    assert "Thông tư 77/2025/TT-NHNN" in security  # no metadata entry: named by its type
    # effective dates read "có hiệu lực từ"; the later application dates read "áp dụng từ"
    assert "bản gốc có hiệu lực từ 01/01/2025" in security
    assert "sửa đổi mới nhất có hiệu lực từ 01/03/2026" in security
    assert "Điều 3, Điều 10 Thông tư 77/2025/TT-NHNN áp dụng từ 01/07/2026 với đơn vị" in security
    assert "từ 01/10/2026 với đơn vị chỉ cung cấp" in security
    assert all("sửa đổi mới nhất áp dụng" not in line for line in lines)
    decree = next(line for line in lines if "52/2024/NĐ-CP" in line)
    assert "436/2026/NĐ-CP sẽ sửa đổi văn bản này từ 01/03/2027" in decree
    assert "chưa có trong dữ liệu" in decree
    amending = next(line for line in lines if "41/2025/TT-NHNN**" in line)
    assert "Điều 16, 17, 18 bị bãi bỏ từ 19/05/2026" in amending
    original = next(line for line in lines if "bản gốc, có hiệu lực" in line)
    assert "quy định trước đây" in original
    # the pending note is about the date: after 01/03/2027 it is gone
    assert "sẽ sửa đổi" not in " ".join(document_lines(metadata, date(2027, 3, 2)))


def test_loader_errors_are_explained_without_details():
    assert "LLM_API_KEY" in loader_error_text("MissingAPIKeyError: LLM_API_KEY is not set")
    assert "(OSError)" in loader_error_text("OSError: index missing")


# --- results ----------------------------------------------------------------------------------


def checks(problems=()):
    issues = [{"rule": "sentence_without_marker", "message": m, "detail": {}} for m in problems]
    report = {"passed": not problems, "issues": issues, "stats": {}}
    numbers = {"issues": [], "stats": {}}
    final = {"passed": not problems, "citations": report, "numbers": numbers}
    return {"first": {"passed": not problems}, "final": final}


def result(status, *, answer="Tối đa 100 triệu đồng mỗi tháng [1].", problems=(), sources=True):
    source = Source(
        n=1,
        chunk_id=f"{VBHN}#d26",
        document="Thông tư 40/2024/TT-NHNN (văn bản hợp nhất)",
        provision="Điều 26",
        status="đang có hiệu lực (văn bản hợp nhất)",
        effective_from="2025-11-05",
        url="https://example.vn/76.pdf",
    )
    return AnswerResult(
        question="câu hỏi",
        mode="current",
        status=status,
        answer=answer,
        answerability="none" if status.startswith("refused") else "full",
        sources=[source] if sources else [],
        citations=[{"id": 1, "quote": "tối đa là 100 triệu đồng", "found": True}],
        checks=checks(problems),
        gate={"threshold": 0.579, "top1_cosine": 0.529, "would_refuse": True, "applied": True},
        context=[{"n": 1, "chunk_id": f"{VBHN}#d26", "text": CHUNK_TEXT}],
        timings_ms={"total": 11023.0},
        usage={"cost_usd": 0.0026, "calls": 2},
        error="APIStatusError: Error code: 400 - {'secret': 'detail'}"
        if status == "error"
        else None,
    )


@pytest.mark.parametrize(
    ("status", "expected"),
    [
        ("answered", "✓ Đã kiểm tra tự động:"),
        ("repaired", "✓ Đã kiểm tra tự động, sau một lần viết lại:"),
        ("failed_checks", "⚠ Chưa kiểm chứng được"),
        ("refused_by_gate", "⛔ Từ chối: câu hỏi nằm ngoài phạm vi"),
        (
            "refused_by_route",
            "⛔ Từ chối: câu hỏi nằm ngoài phạm vi các văn bản đang có, nên"
            " trợ lý không tìm văn bản",
        ),
        ("refused_by_model", "⛔ Từ chối: không tìm thấy nội dung này trong các đoạn trích"),
        ("error", "❗ Lỗi: trợ lý chưa trả lời được (APIStatusError)"),
    ],
)
def test_each_status_has_its_line(status, expected):
    problems = (
        ("Câu có con số nhưng không có dấu trích dẫn [n]",) if status == "failed_checks" else ()
    )
    line = status_message(result(status, problems=problems))
    assert line.startswith(expected)
    if status == "failed_checks":
        assert "1 điểm chưa khớp" in line and "- Câu có con số" in line
    if status == "refused_by_gate":
        assert "0,53" in line and "0,579" in line
    if status == "error":
        assert "secret" not in line  # only the kind of error is shown


def test_failed_checks_lists_at_most_five_problems():
    line = status_message(result("failed_checks", problems=[f"vấn đề {i}" for i in range(8)]))
    assert line.count("\n- ") == 6 and "… và 3 vấn đề khác" in line


def test_the_final_message_has_the_answer_sources_status_and_footer():
    final = final_message(result("answered"), asked=3)
    answer, sources, status, footer = final.content.split("\n\n")
    assert answer == "Tối đa 100 triệu đồng mỗi tháng [1]."
    assert sources.startswith("**Nguồn**")
    assert "- [1] Thông tư 40/2024/TT-NHNN (văn bản hợp nhất), Điều 26" in sources
    assert "[văn bản gốc](https://example.vn/76.pdf)" in sources
    assert status.startswith("✓")
    assert footer == f"_11,0 giây · 0,0026 USD · câu 3/{QUESTIONS_PER_SESSION} của phiên này_"
    [(name, text), (panel, note)] = final.elements
    assert name == "[1]"  # the element's name is the marker, so every [1] links to it
    assert text.startswith("### [1] Thông tư 40/2024/TT-NHNN (văn bản hợp nhất), Điều 26\n\n")
    assert "_40/2024/TT-NHNN – Thông tư (văn bản hợp nhất) > Điều 26." in text
    assert "_Tình trạng: đang có hiệu lực" in text and "100 triệu đồng một tháng" in text
    assert "“tối đa là 100 triệu đồng” (có nguyên văn trong đoạn này)" in text
    # the last element names the side panel; its name is not in the text, so it is no link
    assert panel == SOURCES_PANEL_TITLE and panel not in final.content and note


def test_tool_calls_are_listed_without_a_marker_or_a_panel_element():
    tool = Source(n=0, chunk_id="tool:calc_installment", document="Công cụ tính toán",
                  provision="calc_installment, 15.000.000 đồng, 20%/năm, 6 tháng, trả góp đều",
                  status="", effective_from=None, url=None)  # fmt: skip
    only_tool = result("answered", answer="Mỗi tháng trả 2.647.842 đồng.", sources=False)
    only_tool.sources = [tool]
    final = final_message(only_tool, asked=1)
    assert "- Công cụ tính toán: calc_installment, 15.000.000 đồng" in final.content
    assert "[0]" not in final.content and final.elements == []
    both = result("answered")
    both.sources = [*both.sources, tool]
    names = [name for name, _ in final_message(both, asked=1).elements]
    assert names == ["[1]", SOURCES_PANEL_TITLE]


def test_a_refusal_has_no_source_list():
    final = final_message(result("refused_by_gate", answer="Xin lỗi…", sources=False), asked=1)
    assert "**Nguồn**" not in final.content and final.elements == []
    assert "⛔" in final.content


# --- steps ------------------------------------------------------------------------------------


def test_the_query_step_shows_the_restored_question_only_when_it_changed():
    changed = {"query": "Ví điện tử có được chuyển khoản không?", "changed": True,
               "mode": "current", "mode_source": "query_step", "source": "llm"}  # fmt: skip
    text = render_stage("query", changed)
    assert "*Ví điện tử có được chuyển khoản không?*" in text
    assert "quy định hiện hành (trợ lý tự chọn)" in text
    same = {**changed, "changed": False, "mode": "all", "mode_source": "setting"}
    text = render_stage("query", same)
    assert "Câu hỏi giữ nguyên" in text and "Ví điện tử" not in text
    assert "mọi phiên bản, gồm cả bản gốc trước sửa đổi (theo cài đặt)" in text
    assert "dùng nguyên văn" in render_stage("query", {**changed, "source": "fallback"})


def test_the_retrieval_step_lists_chunks_and_the_gate():
    chunk = {"n": 1, "document": "Thông tư 40/2024/TT-NHNN (văn bản hợp nhất)",
             "provision": "Điều 26", "snippet": "1. Tổng hạn mức giao dịch…"}  # fmt: skip
    inside = {"top1_cosine": 0.774, "threshold": 0.579, "would_refuse": False, "applied": True}
    text = render_stage("retrieve", {"chunks": [chunk], "gate": inside})
    assert text.startswith("1. Thông tư 40/2024/TT-NHNN (văn bản hợp nhất), Điều 26: “1. Tổng")
    assert "0,77" in text and "trong phạm vi" in text
    outside = {**inside, "top1_cosine": 0.529, "would_refuse": True}
    assert "không gọi mô hình" in render_stage("retrieve", {"chunks": [chunk], "gate": outside})


def test_the_agents_route_added_passages_and_tool_calls_show_as_steps():
    query = {"query": "q", "changed": False, "mode": "current", "mode_source": "query_step",
             "source": "llm", "route": "calculation", "tool": "calc_installment"}  # fmt: skip
    assert "Hướng xử lý: tính toán bằng công cụ: trả góp (công cụ calc_installment)." in (
        render_stage("query", query)
    )
    refused = render_stage("query", {**query, "route": "out_of_scope", "tool": None})
    assert "Hướng xử lý: ngoài phạm vi các văn bản, nên từ chối" in refused
    assert "Hướng xử lý" not in render_stage("query", {**query, "route": None})  # classic
    chunks = [
        {"n": 9, "document": "Thông tư 50/2024/TT-NHNN (văn bản hợp nhất)",
         "provision": "Phụ lục 02, giao dịch loại B"},
        {"n": 10, "document": "Thông tư 50/2024/TT-NHNN (văn bản hợp nhất)",
         "provision": "Điều 11, khoản 7"},
        {"n": 11, "document": "Thông tư 50/2024/TT-NHNN (văn bản hợp nhất)",
         "provision": "Phụ lục 01, nhóm II.2"},
    ]  # fmt: skip
    added = [
        {"n": 9, "chunk_id": "x#pl02-loai-b", "source": "appendix_link", "from": "x#pl01-nhom-i-3",
         "type": "B"},
        {"n": 10, "chunk_id": "x#d11-k7", "source": "reference_link", "from": "x#d10-k1",
         "reference": "khoản 7 Điều 11"},
        {"n": 11, "chunk_id": "x#pl01-nhom-ii-2", "source": "followup", "rank": 1},
    ]  # fmt: skip
    followup = {"ran": True, "complete": False, "missing": "Chưa có nhóm II.2.",
                "query": "chuyển tiền khách hàng tổ chức"}  # fmt: skip
    text = render_stage("correct", {"added": added, "chunks": chunks, "followup": followup})
    lines = text.split("\n")
    assert lines[0] == ("9. Thông tư 50/2024/TT-NHNN (văn bản hợp nhất), Phụ lục 02, giao dịch"
                        " loại B (nối từ bảng phân loại giao dịch (giao dịch loại B))")  # fmt: skip
    assert lines[1].endswith("(điều khoản được dẫn: khoản 7 Điều 11)")
    assert lines[2].endswith("(tìm thêm theo phần còn thiếu)")
    assert lines[3] == ""  # the verdict is a paragraph of its own, not part of item 11
    assert lines[4] == ("Kiểm tra ngữ cảnh, phần còn thiếu: Chưa có nhóm II.2. Tìm thêm: *chuyển"
                        " tiền khách hàng tổ chức*")  # fmt: skip
    complete = render_stage("correct", {"added": [], "followup": {"ran": True, "complete": True}})
    assert complete == "Kiểm tra ngữ cảnh: các đoạn đã đủ để trả lời."
    assert render_stage("correct", {"added": [], "followup": {"ran": False}}) == (
        "Không cần bổ sung đoạn nào."
    )
    calls = [{"name": "calc_installment", "ok": True,
              "summary": "15.000.000 đồng, 20%/năm, 6 tháng, trả góp đều",
              "result": "kỳ đầu trả 2.647.842 đồng"}]  # fmt: skip
    assert render_stage("tools", {"calls": calls}) == (
        "1. calc_installment: 15.000.000 đồng, 20%/năm, 6 tháng, trả góp đều → kỳ đầu trả"
        " 2.647.842 đồng"
    )
    assert render_stage("tools", {"calls": []}) == "Mô hình không gọi công cụ nào."
    gate = {"top1_cosine": 0.61, "threshold": 0.503, "would_refuse": False, "applied": False,
            "route_gated": False}  # fmt: skip
    assert "ngưỡng không áp dụng cho câu hỏi tính toán" in render_stage(
        "retrieve", {"chunks": [], "gate": gate}
    )


def test_the_answer_check_and_repair_steps():
    assert render_stage("answer", {"ok": True, "answerability": "partial", "ms": 10480.0}) == (
        "Xong sau 10,5 giây: trả lời một phần."
    )
    assert "ValueError" in render_stage("answer", {"ok": False, "error": "ValueError"})
    stats = {"quotes_found": 2, "citations": 2, "numbers_supported": 3, "numbers": 3,
             "sentences_with_marker": 4, "sentences_needing_marker": 4}  # fmt: skip
    passed = render_stage("check", {"passed": True, "stats": stats})
    assert passed.startswith("Đạt: 2/2 trích dẫn") and "3/3 con số" in passed
    failed = render_stage("check", {"passed": False, "problems": ["p1"], "repair": True})
    assert failed.startswith("Chưa đạt, 1 vấn đề:") and failed.endswith("với các lỗi trên.")
    assert render_stage("repair", {"ok": True, "passed": True}) == "Bản viết lại đạt mọi kiểm tra."
    kept = render_stage("repair", {"ok": True, "passed": False, "problems": ["p"], "kept": "first"})
    assert "giữ bản có ít vấn đề hơn (bản đầu)" in kept
    assert "giữ bản đầu" in render_stage("repair", {"ok": False, "error": "RateLimitError"})


# --- spend guard ------------------------------------------------------------------------------


def spend(path, *costs, status="ok"):
    for cost in costs:
        append_ledger(CallRecord(ts="2026-12-13T10:00:00+07:00", run="demo", stage="answer",
                                 role="answer", provider="anthropic", model="claude-haiku-5-5",
                                 status=status, cost_usd=cost), path)  # fmt: skip


def test_the_spend_guard_stops_past_the_cap(tmp_path):
    ledger = tmp_path / "usage.jsonl"
    guard = SpendGuard(cap_usd=12.0, ledger_path=ledger)
    assert guard.spent() == 0.0 and guard.check(0) is None  # no ledger yet
    spend(ledger, 6.0, 5.99)
    spend(ledger, 5.0, status="error")  # failed attempts cost nothing
    assert guard.spent() == 11.99 and guard.check(0) is None
    spend(ledger, 0.02)
    refusal = guard.check(0)
    assert refusal is not None and "hết ngân sách" in refusal and "12,01 USD" in refusal


def test_the_spend_guard_stops_after_thirty_questions_in_a_session(tmp_path):
    guard = SpendGuard(cap_usd=12.0, ledger_path=tmp_path / "usage.jsonl")
    assert guard.per_session == QUESTIONS_PER_SESSION == 30
    assert guard.check(29) is None
    refusal = guard.check(30)
    assert refusal is not None and "đủ 30 câu" in refusal


# --- loading and local only -------------------------------------------------------------------


def test_the_loader_runs_once_in_the_background():
    done = []
    loader = PipelineLoader(load=lambda: "pipeline", on_done=done.append).start()
    assert loader.wait(5) and loader.ready
    assert loader.pipeline == "pipeline" and loader.error is None and loader.seconds is not None
    assert done == [loader] and "rss_mb" in loader.memory

    def broken():
        raise RuntimeError("index missing")

    failed = PipelineLoader(load=broken).start()
    assert failed.wait(5) and failed.error == "RuntimeError: index missing"


def test_only_loopback_hosts_and_the_demo_page_are_accepted():
    assert all(is_loopback(h) for h in ("127.0.0.1", "localhost", "::1", "[::1]", "127.0.0.2"))
    assert not any(is_loopback(h) for h in ("0.0.0.0", "192.168.1.5", "", None, "example.vn"))
    assert local_origins(8001) == ["http://localhost:8001", "http://127.0.0.1:8001"]


def test_the_page_loses_its_links_to_other_hosts():
    page = """<head>
    <link rel="icon" href="/favicon" />
    <link rel="preconnect" href="https://fonts.googleapis.com" />
    <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
    <!-- FONT START -->
    <link
      href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;700&display=swap"
      rel="stylesheet"
    />
    <!-- FONT END -->
    <link
      rel="stylesheet"
      href="https://cdn.jsdelivr.net/npm/katex@0.16.22/dist/katex.min.css"
    />
    <link rel="stylesheet" crossorigin href="/assets/index-BtjwbfYI.css">
    </head>"""
    stripped = strip_external_links(page)
    assert "https://" not in stripped
    assert 'href="/favicon"' in stripped and 'href="/assets/index-BtjwbfYI.css"' in stripped


def test_the_tracing_check_reports_nothing_switched_on():
    report = privacy_report()
    assert report["anthropic_methods_wrapped"] == []
    assert report["traceloop_initialized"] is False
    assert report["otel_tracer_provider"] in (None, "ProxyTracerProvider")
    assert "threads" in report and isinstance(report["env_set"], list)


# --- the starter check ------------------------------------------------------------------------


def test_run_starters_logs_each_stage(tiny_index, tmp_path):
    index, embedder, _ = tiny_index

    def reply(messages):
        n = 1
        return AnswerOutput(
            answer=f"Tối đa 100 triệu đồng mỗi tháng [{n}].",
            citations=[Citation(id=n, quote="tối đa là 100 triệu đồng một tháng")],
            answerability="full",
        )

    chats = {
        "query": FakeJSONChatModel(responses=[QueryOutput(query="hạn mức", mode="current")] * 2),
        "answer": FakeJSONChatModel(responses=[reply, reply, reply, reply]),
    }
    pipeline = AnswerPipeline(
        index,
        embedder,
        metadata=METADATA,
        chat_factory=lambda role, **_: chats[role],
        gate_threshold=None,
        recorder=UsageRecorder("test", ledger_path=tmp_path / "usage.jsonl"),
        today=TODAY,
    )
    lines: list[str] = []
    records = run_starters(pipeline, STARTERS[:2], log=lines.append)
    assert [r["id"] for r in records] == ["p2-08", "p2-12"]
    events = records[0]["events"]
    first_four = [(e["stage"], e["state"]) for e in events][:4]
    assert first_four == [("query", "start"), ("query", "end"), ("retrieve", "start"),
                          ("retrieve", "end")]  # fmt: skip
    assert events[3]["chunks"] > 0 and all(e["t_ms"] >= 0 for e in events)
    assert any(line.startswith("[p2-08] ") and "retrieve end" in line for line in lines)
