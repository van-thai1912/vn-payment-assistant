"""The MCP server (mcp_server.server) through the SDK's in-memory client: the tool list, a call to
each tool, and bad inputs. The tiny index, fake chat models and a synthetic article store; no
network, no API call."""

import json
import subprocess
import sys
from datetime import date
from types import SimpleNamespace

import anyio
import pytest
from conftest import METADATA
from mcp.shared.memory import create_connected_server_and_client_session
from test_tools import store  # noqa: F401  (the synthetic article store fixture)

from app.demo import SpendGuard
from generation.agent import AgentPipeline
from generation.answer import AnswerOutput, Citation
from generation.corrective import GradeOutput
from generation.fakes import FakeJSONChatModel
from generation.query import UnderstandOutput
from generation.usage import UsageRecorder
from mcp_server.server import SPECS, Runtime, build_server
from retrieval.runtime import ROOT
from tools import TOOL_NAMES, TOOL_SPECS

TODAY = date(2026, 12, 12)
NO_WAIT = {"multiplier": 0.0, "max": 0.0, "exp_base": 2.0, "jitter": 0.0}
LIMIT_Q = "Một tháng chuyển tiền qua ví điện tử tối đa bao nhiêu?"
LOAN_Q = "Vay 15 triệu, lãi 20% một năm, trả góp đều trong 6 tháng thì mỗi tháng trả bao nhiêu?"
LOAN_ARGS = {"principal": 15_000_000, "annual_rate_percent": 20, "months": 6,
             "method": "equal_payment"}  # fmt: skip
COMPLETE = GradeOutput(complete=True, missing="", query="")


def cites_the_first_chunk(messages):
    return AnswerOutput(answer="Tối đa 100 triệu đồng một tháng [1].",
                        citations=[Citation(id=1, quote="100 triệu đồng")],
                        answerability="full")  # fmt: skip


class Loader:
    def __init__(self, pipeline=None, error=None):
        self.pipeline, self.error = pipeline, error

    def wait(self, timeout=None):
        return True


@pytest.fixture
def make_runtime(tiny_index, tmp_path, store):  # noqa: F811
    index, embedder, _ = tiny_index

    def build(understanding=None, answers=(), grades=(), *, cap=12.0, per_session=30,
              error=None):  # fmt: skip
        chats = {
            "query": FakeJSONChatModel(responses=[understanding] * 3),
            "answer": FakeJSONChatModel(responses=list(answers)),
            "grade": FakeJSONChatModel(responses=list(grades)),
        }
        agent = AgentPipeline(
            index,
            embedder,
            metadata=METADATA,
            chat_factory=lambda role, **_: chats[role],
            recorder=UsageRecorder("test", ledger_path=tmp_path / "usage.jsonl"),
            today=TODAY,
            call_options={"retry_on": (KeyError,), "wait": NO_WAIT},
        )
        guard = SpendGuard(cap, per_session=per_session, ledger_path=tmp_path / "ledger.jsonl")
        runtime = Runtime(Loader(None if error else agent, error), guard, lambda: store)
        return runtime, chats

    return build


def run(runtime, body):
    """body(client) inside a connected in-memory session; returns its value."""

    async def main():
        async with create_connected_server_and_client_session(build_server(runtime)) as client:
            return await body(client)

    return anyio.run(main)


def call(runtime, name, arguments):
    return run(runtime, lambda client: client.call_tool(name, arguments))


def payload(result):
    data = json.loads(result.content[0].text)
    assert data == result.structuredContent
    return data


# --- the tool list ----------------------------------------------------------------------------


def test_the_server_lists_six_tools_and_keeps_the_tool_schemas(make_runtime):
    runtime, _ = make_runtime()
    listed = run(runtime, lambda client: client.list_tools()).tools
    names = [t.name for t in listed]
    assert names == [*TOOL_NAMES, "search_documents", "answer_question"]
    by_name = {t.name: t for t in listed}
    for spec in TOOL_SPECS:
        tool = by_name[spec["name"]]
        assert tool.inputSchema == spec["input_schema"] and tool.description == spec["description"]
        assert tool.annotations.readOnlyHint and not tool.annotations.openWorldHint
    assert by_name["answer_question"].annotations.openWorldHint
    assert by_name["search_documents"].inputSchema["required"] == ["query"]
    assert len(SPECS) == 6


# --- a call to each tool ----------------------------------------------------------------------


def test_the_calculators_answer_with_structured_results(make_runtime):
    runtime, _ = make_runtime()
    loan = call(runtime, "calc_installment", LOAN_ARGS)
    assert not loan.isError and payload(loan)["first_payment"] == 2_647_842
    savings = call(runtime, "calc_savings_interest",
                   {"deposit": 30_000_000, "annual_rate_percent": 4.7, "months": 3})  # fmt: skip
    assert payload(savings)["interest"] == 352_500
    limit = call(runtime, "check_limit", {"limit_kind": "general", "used_this_month": 83_000_000,
                                          "planned_amount": 20_000_000,
                                          "as_of": "2026-03-02"})  # fmt: skip
    assert payload(limit)["fits"] is False and payload(limit)["remaining"] == 17_000_000


def test_get_article_reads_the_store(make_runtime):
    runtime, _ = make_runtime()
    result = call(runtime, "get_article", {"document": "1/2024/TT-NHNN", "article": "5",
                                           "clause": "1"})  # fmt: skip
    data = payload(result)
    assert not result.isError and data["text"] == "1. Hạn mức tối đa là 100 triệu đồng."
    assert data["citation"] == "khoản 1 Điều 5 Thông tư 1/2024/TT-NHNN (văn bản hợp nhất)"


def test_search_documents_returns_passages_with_citations_and_status(make_runtime):
    runtime, chats = make_runtime()
    result = call(runtime, "search_documents", {"query": "hạn mức ví điện tử một tháng", "k": 2})
    data = payload(result)
    assert not result.isError and data["retrieval"] == "hybrid_noaccent"
    assert data["mode"] == "current" and len(data["passages"]) == 2
    first = data["passages"][0]
    assert {"n", "chunk_id", "citation", "status", "heading", "text"} <= set(first)
    assert first["status"] and "Tình trạng" not in first["text"]
    assert ", Điều " in first["citation"]
    assert all(chat.calls == [] for chat in chats.values())  # no model call
    everything = payload(call(runtime, "search_documents", {"query": "hạn mức", "mode": "all"}))
    assert everything["mode"] == "all" and 1 <= len(everything["passages"]) <= 8


def test_answer_question_runs_the_agent(make_runtime):
    understood = UnderstandOutput(query=LIMIT_Q, mode="current", route="documents", tool="none")
    runtime, chats = make_runtime(understood, [cites_the_first_chunk], [COMPLETE])
    result = call(runtime, "answer_question", {"question": LIMIT_Q})
    data = payload(result)
    assert not result.isError and data["status"] == "answered" and data["route"] == "documents"
    assert data["answer"].endswith("[1].") and data["sources"][0]["n"] == 1
    assert data["checks"] == {"ran": True, "passed": True, "repaired": False, "problems": []}
    assert data["tool_calls"] == [] and data["cost_usd"] >= 0 and runtime.asked == 1


def test_answer_question_reports_its_tool_calls(make_runtime):
    understood = UnderstandOutput(query=LOAN_Q, mode="current", route="calculation",
                                  tool="calc_installment")  # fmt: skip
    reply = AnswerOutput(answer="Mỗi tháng bạn trả 2.647.842 đồng.", citations=[],
                         answerability="full")  # fmt: skip
    runtime, _ = make_runtime(
        understood, [{"tool_calls": [{"name": "calc_installment", "args": LOAN_ARGS}]}, reply]
    )
    data = payload(call(runtime, "answer_question", {"question": LOAN_Q}))
    assert data["route"] == "calculation" and data["status"] == "answered"
    [tool] = data["tool_calls"]
    assert tool["name"] == "calc_installment" and tool["ok"] and tool["arguments"] == LOAN_ARGS
    assert tool["summary"].startswith("15.000.000 đồng, 20%/năm, 6 tháng")
    assert data["sources"][-1]["n"] is None  # the tool's source line has no [n]


# --- bad inputs -------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "arguments", "expected"),
    [
        ("calc_installment", {k: v for k, v in LOAN_ARGS.items() if k != "months"},
         "'months' is a required property"),
        ("calc_installment", {**LOAN_ARGS, "principal": "15 triệu"}, "is not of type"),
        ("calc_installment", {**LOAN_ARGS, "method": "simple"}, "is not one of"),
        ("answer_question", {"question": ""}, "should be non-empty"),
        ("search_documents", {"query": "hạn mức", "k": 9}, "is greater than the maximum"),
        ("search_documents", {"query": "hạn mức", "limit": 3}, "Additional properties"),
    ],
)  # fmt: skip
def test_the_sdk_refuses_input_against_the_schema(make_runtime, name, arguments, expected):
    runtime, chats = make_runtime()
    result = call(runtime, name, arguments)
    assert result.isError and expected in result.content[0].text
    assert all(chat.calls == [] for chat in chats.values())


def test_errors_from_the_tools_and_the_server(make_runtime):
    runtime, chats = make_runtime()
    unknown = call(runtime, "delete_everything", {})
    assert unknown.isError and payload(unknown)["error"] == "unknown_tool"
    both = call(
        runtime,
        "calc_savings_interest",
        {"deposit": 1_000_000, "annual_rate_percent": 5, "months": 1, "days": 30},
    )
    assert both.isError and payload(both)["error"] == "invalid_input"  # run_tool's own refusal
    blank = call(runtime, "answer_question", {"question": "   "})
    assert blank.isError and payload(blank)["error"] == "invalid_input"
    assert runtime.asked == 0 and all(chat.calls == [] for chat in chats.values())


def test_answer_question_stops_past_the_spend_cap_or_the_session_limit(make_runtime, tmp_path):
    runtime, chats = make_runtime(cap=0.5)
    runtime.guard.spent = lambda: 0.75  # the ledger is past the cap
    result = call(runtime, "answer_question", {"question": LIMIT_Q})
    assert result.isError and payload(result)["error"] == "spend_limit"
    assert "0,75" in payload(result)["message"] and chats["query"].calls == []
    understood = UnderstandOutput(query=LIMIT_Q, mode="current", route="documents", tool="none")
    runtime, chats = make_runtime(understood, [cites_the_first_chunk], [COMPLETE], per_session=1)
    assert not call(runtime, "answer_question", {"question": LIMIT_Q}).isError
    second = call(runtime, "answer_question", {"question": LIMIT_Q})
    assert payload(second)["error"] == "spend_limit" and runtime.asked == 1


def test_a_pipeline_that_did_not_load_is_an_error_result(make_runtime):
    runtime, _ = make_runtime(error="MissingAPIKeyError: LLM_API_KEY is not set")
    result = call(runtime, "search_documents", {"query": "hạn mức"})
    data = payload(result)
    assert result.isError and data["error"] == "unavailable"
    assert "MissingAPIKeyError" in data["message"] and "LLM_API_KEY" not in data["message"]
    assert not call(runtime, "calc_installment", LOAN_ARGS).isError  # the calculators still work


def test_nothing_is_written_to_stdout(make_runtime, capsys):
    understood = UnderstandOutput(query=LIMIT_Q, mode="current", route="documents", tool="none")
    runtime, _ = make_runtime(understood, [cites_the_first_chunk], [COMPLETE])
    call(runtime, "answer_question", {"question": LIMIT_Q})
    call(runtime, "search_documents", {"query": "hạn mức"})
    call(runtime, "calc_installment", LOAN_ARGS)
    assert capsys.readouterr().out == ""


def run_child(code, *, input_after_exit=False, stdin_data=b"hello\n", timeout=120):
    """`code` in a fresh interpreter at the repository root, stdin and stdout as pipes."""
    if not input_after_exit:
        return subprocess.run([sys.executable, "-c", code], input=stdin_data,
                              capture_output=True, cwd=ROOT, timeout=timeout)  # fmt: skip
    # stdin stays open and empty while the child runs, so its read stays pending
    proc = subprocess.Popen([sys.executable, "-c", code], stdin=subprocess.PIPE,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, cwd=ROOT)  # fmt: skip
    try:
        proc.wait(timeout=timeout)
    finally:
        proc.kill()
    return SimpleNamespace(returncode=proc.returncode, stdout=proc.stdout.read(),
                           stderr=proc.stderr.read())  # fmt: skip


def test_the_protocol_gets_its_own_streams_and_stray_output_goes_to_stderr():
    code = (
        "import os, sys\n"
        "from mcp_server.__main__ import protocol_streams\n"
        "proto_in, proto_out = protocol_streams()\n"
        "print('stray print')\n"
        "os.write(1, b'native write\\n')\n"
        "line = proto_in.readline()\n"
        "proto_out.write('reply to ' + line); proto_out.flush()\n"
        "print('stdin now reads', repr(sys.stdin.read()), file=sys.stderr)\n"
    )
    done = run_child(code)
    assert done.returncode == 0, done.stderr
    assert done.stdout.decode().replace("\r\n", "\n") == "reply to hello\n"
    err = done.stderr.decode()
    assert "stray print" in err and "native write" in err and "stdin now reads ''" in err


def test_a_native_import_does_not_wait_behind_the_protocol_read():
    """The Windows hang: scipy.special (imported with bge-m3) queried the standard input while
    the transport's read of the stdin pipe was pending, and the index never finished loading."""
    code = (
        "import os, sys, threading, time\n"
        "from mcp_server.__main__ import protocol_streams\n"
        "proto_in, _ = protocol_streams()\n"
        "reader = threading.Thread(target=proto_in.readline, daemon=True); reader.start()\n"
        "time.sleep(0.3)\n"
        "def load():\n"
        "    import scipy.special  # noqa: F401\n"
        "loader = threading.Thread(target=load, daemon=True); loader.start(); loader.join(60)\n"
        "print('read pending', reader.is_alive(), 'stuck', loader.is_alive(), file=sys.stderr)\n"
        "sys.stderr.flush(); os._exit(0)\n"
    )
    done = run_child(code, input_after_exit=True)
    assert "read pending True stuck False" in done.stderr.decode(), done.stderr
