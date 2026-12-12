"""Prices, the usage recorder, the ledger and the spend report. No network."""

import json

import pytest
from langchain_core.messages import HumanMessage
from pydantic import BaseModel

from generation.fakes import FakeJSONChatModel
from generation.usage import (
    PRICES,
    CallRecord,
    UsageRecorder,
    call_cost,
    ledger_report,
    read_ledger,
    summarize,
)
from generation.usage import main as usage_main


class Reply(BaseModel):
    text: str


def test_prices_match_the_pricing_page():
    haiku = PRICES["claude-haiku-5-5"]
    assert (haiku.standard.input, haiku.standard.output) == (0.10, 0.50)
    assert (haiku.long.input, haiku.long.output) == (0.50, 2.50)
    assert haiku.long_prompt_tokens == 100_000
    sonnet = PRICES["claude-sonnet-5-5"]
    assert (sonnet.standard.input, sonnet.standard.output) == (2.00, 10.00)
    assert sonnet.standard.cache_read == 0.10


def test_call_cost_standard_and_cached():
    # 100,000 input (the standard card still) + 1M output on Haiku: $0.01 + $0.50
    assert call_cost("claude-haiku-5-5", 100_000, 1_000_000) == pytest.approx(0.51)
    # 10,000 input of which 4,000 cache reads and 2,000 5-minute writes, 500 output
    cost = call_cost("claude-haiku-5-5", 10_000, 500, cache_read=4_000, cache_write_5m=2_000)
    expected = (4_000 * 0.10 + 500 * 0.50 + 4_000 * 0.01 + 2_000 * 0.125) / 1e6
    assert cost == pytest.approx(expected)
    assert call_cost("claude-sonnet-5-5", 1_000, 100) == pytest.approx((2_000 + 1_000) / 1e6)


def test_call_cost_long_prompt_rate_card_and_unknown_model():
    long = call_cost("claude-haiku-5-5", 150_000, 1_000)
    assert long == pytest.approx((150_000 * 0.50 + 1_000 * 2.50) / 1e6)
    assert call_cost("claude-haiku-5-5", 100_000, 0) == pytest.approx(100_000 * 0.10 / 1e6)
    assert call_cost("my-vllm-model", 1_000, 1_000) is None


def test_recorder_captures_usage_stage_role_and_cost(tmp_path):
    ledger = tmp_path / "usage.jsonl"
    recorder = UsageRecorder("test-run", ledger_path=ledger)
    chat = FakeJSONChatModel(responses=[{"text": "chào"}], input_tokens=1_200, output_tokens=300)
    config = {"callbacks": [recorder], "metadata": {"stage": "answer", "role": "answer"}}
    out = chat.with_structured_output(Reply, include_raw=True).invoke(
        [HumanMessage("xin chào")], config=config
    )
    assert out["parsed"].text == "chào"
    [record] = recorder.records()
    assert (record.stage, record.role, record.model, record.status) == (
        "answer",
        "answer",
        "claude-haiku-5-5",
        "ok",
    )
    assert (record.input_tokens, record.output_tokens) == (1_200, 300)
    assert record.cost_usd == pytest.approx((1_200 * 0.10 + 300 * 0.50) / 1e6)
    assert record.latency_ms >= 0
    line = json.loads(ledger.read_text(encoding="utf-8").splitlines()[0])
    assert line["run"] == "test-run" and line["stage"] == "answer"
    assert "xin chào" not in ledger.read_text(encoding="utf-8")  # no prompt text in the ledger


def test_child_records_reach_the_parent_and_only_the_root_writes(tmp_path):
    ledger = tmp_path / "usage.jsonl"
    root = UsageRecorder("run-1", ledger_path=ledger)
    child = root.child()
    chat = FakeJSONChatModel(responses=["{}"])
    chat.invoke("x", config={"callbacks": [child], "metadata": {"stage": "query", "role": "q"}})
    assert len(child.records()) == 1 and len(root.records()) == 1
    assert len(ledger.read_text(encoding="utf-8").splitlines()) == 1


class FakeRateLimit(Exception):
    status_code = 429


def test_failed_attempts_are_recorded_with_status_codes(tmp_path):
    hits = []
    recorder = UsageRecorder(
        "run-2", ledger_path=tmp_path / "u.jsonl", on_rate_limit=lambda: hits.append(1)
    )
    chat = FakeJSONChatModel(responses=[FakeRateLimit("slow down")])
    with pytest.raises(FakeRateLimit):
        chat.invoke("x", config={"callbacks": [recorder], "metadata": {"stage": "answer"}})
    [record] = recorder.records()
    assert record.status == "error" and record.status_code == 429
    assert record.error == "FakeRateLimit" and record.cost_usd == 0.0
    assert hits == [1]
    summary = recorder.summary()
    assert summary["calls"] == 0 and summary["failed_attempts"] == 1
    assert summary["status_codes"] == {"429": 1}


def record(stage, status="ok", **kwargs):
    return CallRecord(
        "2026-12-12T22:00:00+07:00", "r", stage, stage, "anthropic", "claude-haiku-5-5", status,
        **kwargs,
    )  # fmt: skip


def test_summary_groups_by_stage_and_model():
    records = [
        record("query", input_tokens=100, output_tokens=10, cost_usd=0.1),
        record("answer", input_tokens=900, output_tokens=90, cost_usd=0.2),
        record("answer", "error", status_code=529),
    ]
    s = summarize(records)
    assert s["calls"] == 2 and s["failed_attempts"] == 1
    assert s["input_tokens"] == 1_000 and s["cost_usd"] == pytest.approx(0.3)
    assert s["by_stage"]["answer"]["calls"] == 1
    assert s["by_model"]["claude-haiku-5-5"]["calls"] == 2
    assert s["status_codes"] == {"529": 1}


def test_ledger_round_trip_and_report(tmp_path, capsys):
    ledger = tmp_path / "usage.jsonl"
    recorder = UsageRecorder("answer_eval-20261212-220000", ledger_path=ledger)
    row = record("answer", input_tokens=5_000, output_tokens=800, cost_usd=0.0009)
    row.run = recorder.run
    recorder.add(row)
    rows = read_ledger(ledger)
    assert rows[0].input_tokens == 5_000
    text = ledger_report(rows, budget=14.0)
    assert "spent $0.0009 of the $14.00 budget" in text
    assert "answer_eval-20261212-220000" in text and "2026-12-12" in text
    assert usage_main(["--ledger", str(ledger)]) == 0
    assert "budget" in capsys.readouterr().out
    assert usage_main(["--ledger", str(tmp_path / "none.jsonl")]) == 0
