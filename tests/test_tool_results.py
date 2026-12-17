"""Tool results as the answer model reads them (generation.prompts.render_tool_result): r1 (Task 9)
unchanged, and r2 (Task 10, agent version ag2) with the values the model used to work out itself,
each one read by the number check (checks c3, unchanged). No models."""

import json
from datetime import date
from decimal import Decimal

import pytest

from generation.answer import AnswerOutput, check_answer
from generation.prompts import (
    monthly_rate,
    render_tool_result,
    render_tool_results,
    vn_decimal,
)
from retrieval.runtime import ROOT
from tools import run_tool

TASK9_AGENT_RUN = ROOT / "eval" / "reports" / "answers_20261217-113029.json"
TODAY = date(2026, 12, 17)


def rendered(name, args, version="r2"):
    return render_tool_result(name, args, run_tool(name, args, today=TODAY), version)


def test_r1_is_byte_for_byte_what_task_9_recorded():
    run = json.loads(TASK9_AGENT_RUN.read_text(encoding="utf-8"))
    calls = [c for q in run["questions"] for c in q.get("tool_calls") or []]
    assert len(calls) == 20
    for call in calls:
        assert (
            "\n".join(render_tool_result(call["name"], call["args"], call["result"]))
            == (call["rendered"])
        )


@pytest.mark.parametrize(
    ("annual", "text"),
    [
        (20, "20% / 12 ≈ 1,667%/tháng"),
        (9.6, "9,6% / 12 = 0,8%/tháng"),
        (10.5, "10,5% / 12 = 0,875%/tháng"),
        (24, "24% / 12 = 2%/tháng"),
        (3.9, "3,9% / 12 = 0,325%/tháng"),
        ("12", "12% / 12 = 1%/tháng"),
    ],
)
def test_the_monthly_rate_is_exact_or_marked_as_rounded(annual, text):
    assert monthly_rate(annual) == text


def test_vn_decimal_rounds_half_up_and_drops_trailing_zeros():
    assert vn_decimal(Decimal("0.4583333")) == ("0,458", True)
    assert vn_decimal(Decimal("0.0005")) == ("0,001", True)
    assert vn_decimal(Decimal("2")) == ("2", False)


def test_r2_installment_lines():
    lines = rendered("calc_installment", {"principal": 15_000_000, "annual_rate_percent": 20,
                                          "months": 6, "method": "equal_payment"})  # fmt: skip
    text = "\n".join(lines)
    assert "- Lãi suất tháng = lãi suất năm / 12 = 20% / 12 ≈ 1,667%/tháng" in text
    assert "(một năm 12 tháng; không tính lãi theo số ngày / 365 ngày)" in text
    assert "- Kỳ cuối (tháng 6) trả ít hơn các kỳ trước 1 đồng (do làm tròn)" in text
    assert "- Số kỳ: 6 tháng (từ tháng 1 đến tháng 6)" in text
    flat = "\n".join(rendered("calc_installment", {"principal": 7_000_000,
                     "annual_rate_percent": 10, "months": 3, "method": "flat_rate"}))  # fmt: skip
    assert "- Kỳ cuối (tháng 3) trả nhiều hơn các kỳ trước 1 đồng (do làm tròn)" in flat
    declining = "\n".join(rendered("calc_installment", {"principal": 12_000_000,
                          "annual_rate_percent": 24, "months": 6,
                          "method": "declining_balance"}))  # fmt: skip
    assert "- Mỗi tháng trả ít hơn tháng trước 40.000 đồng" in declining
    two = "\n".join(rendered("calc_installment", {"principal": 10_000_000,
                    "annual_rate_percent": 12, "months": 2,
                    "method": "declining_balance"}))  # fmt: skip
    assert "do làm tròn" not in two and "- Mỗi tháng trả ít hơn tháng trước 50.000 đồng" in two
    one_month = {"principal": 1_000_000, "annual_rate_percent": 12, "months": 1,
                 "method": "equal_payment"}  # fmt: skip
    one = "\n".join(rendered("calc_installment", one_month))
    assert "- Số kỳ: 1 tháng (tháng 1)" in one and "Kỳ cuối (tháng" not in one


def test_r2_adds_lines_and_keeps_every_r1_line_in_order():
    args = {"principal": 15_000_000, "annual_rate_percent": 20, "months": 6,
            "method": "equal_payment"}  # fmt: skip
    r1, r2 = rendered("calc_installment", args, "r1"), rendered("calc_installment", args)
    assert [line for line in r2 if line in r1] == r1 and len(r2) == len(r1) + 3


def test_r2_savings_lines():
    months = "\n".join(rendered("calc_savings_interest", {"deposit": 30_000_000,
                       "annual_rate_percent": 4.7, "months": 3}))  # fmt: skip
    assert "- Tiền lãi = 30.000.000 đồng × 4,7% × 3/12 năm = 352.500 đồng (một năm 12 tháng)" in (
        months
    )
    assert "- Lãi suất tháng = 4,7% / 12 ≈ 0,392%/tháng" in months
    assert "- Không tính theo ngày (số ngày / 365 ngày)" in months
    days = "\n".join(rendered("calc_savings_interest", {"deposit": 75_000_000,
                     "annual_rate_percent": 5.5, "days": 182}))  # fmt: skip
    assert "× 182/365 năm = 2.056.849 đồng (một năm 365 ngày)" in days
    assert "- Không tính theo tháng (số tháng / 12 tháng; lãi suất tháng = 5,5% / 12 ≈" in days


def test_r2_check_limit_lines():
    over = "\n".join(rendered("check_limit", {"limit_kind": "general",
                     "used_this_month": 96_000_000, "planned_amount": 6_000_000,
                     "as_of": "2025-10-20"}))  # fmt: skip
    assert "- Tháng xét: tháng 10/2025" in over
    assert ("- Kết luận đầy đủ: tổng 102.000.000 đồng vượt hạn mức 100.000.000 đồng mỗi tháng,"
            " vượt 2.000.000 đồng") in over  # fmt: skip
    fits = "\n".join(rendered("check_limit", {"limit_kind": "general",
                     "used_this_month": 10_000_000, "planned_amount": 5_000_000,
                     "as_of": "2026-03-02"}))  # fmt: skip
    assert "- Kết luận đầy đủ: tổng 15.000.000 đồng không vượt hạn mức 100.000.000 đồng mỗi" in fits


def test_an_error_renders_the_same_in_both_versions():
    args = {"deposit": 30_000_000, "annual_rate_percent": 4.7}
    assert rendered("calc_savings_interest", args, "r1") == rendered("calc_savings_interest", args)
    with pytest.raises(ValueError):
        render_tool_result("calc_savings_interest", args, {"ok": True}, "r3")


@pytest.mark.parametrize(
    ("name", "args", "sentence"),
    [
        ("calc_installment", {"principal": 15_000_000, "annual_rate_percent": 20, "months": 6,
         "method": "equal_payment"}, "Lãi suất tháng bằng 20% chia 12, khoảng 1,667%/tháng;"
         " tháng thứ 6 đóng ít hơn 1 đồng do làm tròn."),
        ("calc_installment", {"principal": 12_000_000, "annual_rate_percent": 24, "months": 6,
         "method": "declining_balance"}, "Lãi suất tháng 2%, không tính theo 365 ngày."),
        ("calc_savings_interest", {"deposit": 30_000_000, "annual_rate_percent": 4.7,
         "months": 3}, "Theo số tháng (3 tháng = 3/12 năm), chia cho 12 tháng."),
        ("calc_savings_interest", {"deposit": 75_000_000, "annual_rate_percent": 5.5,
         "days": 182}, "Số ngày gửi 182/365 năm; nếu tính theo tháng thì chia 12."),
        ("calc_savings_interest", {"deposit": 45_000_000, "annual_rate_percent": 3.9,
         "months": 1}, "Lấy 3,9% chia cho 12 tháng (0,325% một tháng); theo ngày thì chia 365."),
    ],
)  # fmt: skip
def test_the_number_check_finds_r2_values_it_did_not_find_in_r1(name, args, sentence):
    """The derived numbers of Task 9's repaired calculation answers (report 6.3)."""
    output = AnswerOutput(answer=sentence, citations=[], answerability="full")
    result = run_tool(name, args, today=TODAY)
    texts = {v: "\n".join(render_tool_result(name, args, result, v)) for v in ("r1", "r2")}
    r1 = check_answer(output, [], ["Câu hỏi."], TODAY, [texts["r1"]])
    r2 = check_answer(output, [], ["Câu hỏi."], TODAY, [texts["r2"]])
    assert not r1.passed and r2.passed, r2.problems()


def test_stored_renderings_are_shown_as_stored():
    args = {"principal": 15_000_000, "annual_rate_percent": 20, "months": 6,
            "method": "equal_payment"}  # fmt: skip
    result = run_tool("calc_installment", args)
    r2 = "\n".join(render_tool_result("calc_installment", args, result, "r2"))
    call = {"name": "calc_installment", "args": args, "result": result, "rendered": r2}
    assert render_tool_results([call]) == f"1. {r2}"
    assert "Lãi suất tháng =" not in render_tool_results([{**call, "rendered": ""}])
