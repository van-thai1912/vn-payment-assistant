"""Agent metrics, the agent's dry-run sample and estimate, gate calibration statistics and the
Task 9 decision rule, on synthetic records. No models, no API."""

import pytest

from eval import agent_decision, agent_metrics, gate_calibration
from eval.answer_eval import agent_sample, estimate
from generation.prompts import render_tool_results
from tools import run_tool

VBHN = "40-2024-tt-nhnn-vbhn"
LOAN = {"principal": 15_000_000, "annual_rate_percent": 20, "months": 6, "method": "equal_payment"}
LOAN_RESULT = {"first_payment": 2_647_842, "last_payment": 2_647_841, "total_interest": 887_051,
               "total_payment": 15_887_051}  # fmt: skip


def record(qid, qtype="lookup", **extra):
    base = {
        "id": qid,
        "type": qtype,
        "status": "answered",
        "answer": "",
        "answerability": "full",
        "gold": [],
        "context_gold_ranks": [],
        "gate": {"would_refuse": False, "route_gated": True},
        "usage": {"cost_usd": 0.004, "by_stage": {"query": {"cost_usd": 0.001}}},
        "timings_ms": {"query": 1000.0, "answer": 8000.0, "total": 10_000.0},
        "checks": {"final": {"passed": True}},
    }
    base.update(extra)
    return base


# --- routes, tools and calculations -----------------------------------------------------------


def test_route_accuracy_against_the_labels():
    rows = [
        record("a", route={"route": "documents"}),
        record("b", "out_of_scope", route={"route": "documents"}),
        record("c", "calculation", expected_tool="calc_installment",
               route={"route": "calculation", "tool": "calc_installment"}),
    ]  # fmt: skip
    out = agent_metrics.route_metrics(rows)
    assert out["accuracy"] == pytest.approx(2 / 3, abs=1e-4)
    assert out["wrong"] == [{"id": "b", "expected": "out_of_scope", "got": "documents"}]
    assert out["tool_hint"] == {"calculation_routed": 1, "correct": 1}


def test_args_compare_as_numbers_and_an_as_of_of_today_counts_as_absent():
    want = {"principal": 20_000_000, "annual_rate_percent": 18, "months": 10,
            "method": "equal_payment"}  # fmt: skip
    assert agent_metrics.same_args(want, {**want, "annual_rate_percent": 18.0}, None)
    assert not agent_metrics.same_args(want, {**want, "annual_rate_percent": 1.5}, None)
    assert not agent_metrics.same_args(want, {**want, "method": "flat_rate"}, None)
    limit = {"limit_kind": "general", "used_this_month": 1, "planned_amount": 2}
    assert agent_metrics.same_args(limit, {**limit, "as_of": "2026-12-17"}, "2026-12-17")
    assert not agent_metrics.same_args(limit, {**limit, "as_of": "2025-01-01"}, "2026-12-17")


def test_tool_calls_and_calculation_correctness():
    call = {"name": "calc_installment", "args": LOAN, "result": run_tool("calc_installment", LOAN)}
    good = record("p", "calculation", expected_tool="calc_installment", expected_args=LOAN,
                  expected_result=LOAN_RESULT, tool_calls=[call],
                  answer="Mỗi tháng trả 2.647.842 đồng.")  # fmt: skip
    rounded = record("q", "calculation", expected_tool="calc_installment", expected_args=LOAN,
                     expected_result=LOAN_RESULT, tool_calls=[],
                     answer="Mỗi tháng khoảng 2,65 triệu đồng.")  # fmt: skip
    tools = agent_metrics.tool_call_metrics([good, rounded], None)
    assert tools["tool_and_args_correct"] == 1 and tools["no_call"] == ["q"]
    calc = agent_metrics.calculation_metrics([good, rounded])
    assert calc["correct"] == 1 and calc["missed"][0]["id"] == "q"
    assert calc["metric"] == agent_metrics.CALCULATION_METRIC == "asked"


@pytest.mark.parametrize(
    ("question", "asked"),
    [
        # the setup's "mỗi tháng" is not the question; "bao nhiêu tiền lãi" is
        ("Vay 60 triệu, mỗi tháng trả 5 triệu gốc cộng lãi 9,6%/năm trên số còn nợ. Tổng cộng phải"
         " trả bao nhiêu tiền lãi?", ["interest"]),
        ("Kỳ đầu tiên phải đóng bao nhiêu và tổng lãi là bao nhiêu?", ["first", "interest"]),
        ("Hết tháng rút ra được cả gốc lẫn lãi bao nhiêu?", ["total"]),
        ("Rút ra lúc đáo hạn thì cầm về tổng cộng bao nhiêu?", ["total"]),
        ("Sau 2 năm riêng tiền lãi được bao nhiêu?", ["interest"]),
        ("Lãi suất 1,5% một tháng, mình vay 20 triệu. Mỗi kỳ trả bao nhiêu?", ["first"]),
        ("Với lãi suất 12% thì một tháng phải đóng bao nhiêu?", ["first"]),  # not "lãi suất"
        ("mua xe trả góp 12 triệu, mỗi tháng trả 2 triệu gốc, kỳ đầu đóng bao nhiêu tiền",
         ["first"]),
        ("Chuyển thêm 15 triệu nữa có bị vượt hạn mức không?", []),
        ("Khoản vay này bao nhiêu?", []),
    ],
)  # fmt: skip
def test_the_asked_amount_is_read_from_the_question(question, asked):
    assert agent_metrics.asked_quantities(question) == asked


def test_the_calculation_metric_checks_the_amount_the_question_asks_for():
    loan = {"first_payment": 5_480_000, "last_payment": 5_040_000, "total_interest": 3_120_000,
            "total_payment": 63_120_000}  # fmt: skip
    q = "Vay 60 triệu, mỗi tháng trả 5 triệu gốc. Tổng cộng phải trả bao nhiêu tiền lãi?"
    asks_interest = record(
        "i", "calculation", question=q, expected_tool="calc_installment", expected_result=loan,
        answer="Tổng tiền lãi là 3.120.000 đồng.",
    )  # fmt: skip
    first_only = {**asks_interest, "id": "f", "answer": "Tháng đầu trả 5.480.000 đồng."}
    calc = agent_metrics.calculation_metrics([asks_interest, first_only])
    assert calc["correct"] == 1 and [m["id"] for m in calc["missed"]] == ["f"]
    assert calc["missed"][0]["main_numbers"] == [3_120_000]
    # typed without diacritics: the accented wording is read; a deposit has no "first" amount
    typed = record("t", "no_diacritics", question="ky dau dong bao nhieu tien",
                   question_accented="kỳ đầu đóng bao nhiêu tiền",
                   expected_tool="calc_installment", expected_result=loan)  # fmt: skip
    assert agent_metrics.asked_amounts(typed) == [5_480_000]
    deposit = record(
        "d", "calculation", question="Mỗi tháng được bao nhiêu?",
        expected_tool="calc_savings_interest",
        expected_result={"interest": 352_500, "total_at_maturity": 30_352_500},
    )  # fmt: skip
    assert agent_metrics.asked_amounts(deposit) == [352_500]  # headline: the interest
    limit = record(
        "l", "calculation", question="Chuyển thêm có vượt hạn mức không?",
        expected_tool="check_limit",
        expected_result={"limit": 100_000_000, "remaining": 12_000_000, "fits": False},
    )  # fmt: skip
    assert agent_metrics.asked_amounts(limit) == [100_000_000, 12_000_000]


def test_the_development_questions_are_read_as_asked():
    """The 20 calculation questions of the development set: five ask for another amount than
    Task 9's headline (the first payment of a loan, the interest of a deposit)."""
    from eval.reference_calc import headline_amounts
    from eval.retrieval import DEV_TESTSETS, load_questions

    calc = [q for path in DEV_TESTSETS for q in load_questions(path) if q.get("expected_tool")]
    assert len(calc) == 20
    differ = {
        q["id"]: agent_metrics.asked_quantities(q.get("question_accented") or q["question"])
        for q in calc
        if agent_metrics.asked_amounts(q) != headline_amounts(q["expected_tool"],
                                                             q["expected_result"])
    }  # fmt: skip
    assert differ == {"p2-10": ["interest"], "p2-12": ["first", "interest"],
                      "p2-14": ["interest"], "p2-19": ["total"], "p2-20": ["total"]}  # fmt: skip


def test_recall_at_each_stage_and_the_appendix_hop():
    gold = [{"slug": "x", "appendix": "01"}, {"slug": "x", "appendix": "02"}]
    linked = record("l", "multi_hop", gold=gold, retrieval_gold_ranks=[2, None],
                    links_gold_ranks=[2, 9], context_gold_ranks=[2, 9],
                    corrective={"retrieved_k": 8, "after_links_k": 9, "final_k": 9})  # fmt: skip
    followed = record("f", gold=[{"slug": "x", "article": "1"}], retrieval_gold_ranks=[None],
                      links_gold_ranks=[None], context_gold_ranks=[10],
                      corrective={"retrieved_k": 8, "after_links_k": 8, "final_k": 10})  # fmt: skip
    out = agent_metrics.recall_metrics([linked, followed])
    assert out["recall_retrieved"] == 0.25 and out["recall_final"] == 1.0
    assert out["where_links_added"]["gold_units_gained"] == 1
    assert out["where_followup_added"]["recall_before_followup"] == 0.0
    assert out["where_followup_added"]["recall_after_followup"] == 1.0
    hop = agent_metrics.appendix_second_hop([linked, followed])
    assert hop == {"questions": 1, "in_retrieved": 0, "in_after_links": 1, "in_final": 1,
                   "rows": [{"id": "l", "in_retrieved": False, "in_after_links": True,
                             "in_final": True}]}  # fmt: skip


def test_refusal_layers_take_the_first_layer():
    rows = [
        record("r", "out_of_scope", status="refused_by_route", answerability="none"),
        record("g", "out_of_scope", answerability="none", gate={"would_refuse": True}),
        record("m", "out_of_scope", answerability="none"),
        record("c", "out_of_scope", gate={"would_refuse": True, "route_gated": False}),
        record("i", answerability="partial"),
    ]
    assert [agent_metrics.refusal_layer(r) for r in rows] == ["route", "gate", "model", None, None]
    layers = agent_metrics.refusal_layers(rows)
    assert layers["out_of_scope"]["by_first_layer"] == {"route": 1, "gate": 1, "model": 1}
    assert layers["in_scope"]["refused"] == 0


def test_cost_and_latency_without_the_query_step():
    rows = [record("a"), record("b", timings_ms={"query": 0.0, "total": 4000.0})]
    out = agent_metrics.cost_latency(rows)
    assert out["cost_per_question_without_query_usd"] == 0.003
    assert out["latency_ms"]["total_minus_query"]["p50"] == 6500.0
    assert out["cost_per_question_without_query_and_followup_usd"] == 0.003  # no grade stage
    assert out["latency_ms"]["total_minus_query_and_followup"]["p50"] == 6500.0


def graded(qid, retrieval_ms=500.0, **extra):
    """A documents-route record whose graded follow-up ran (4 s, $0.002) and added two chunks."""
    return record(
        qid,
        route={"route": "documents"},
        corrective={"retrieved_k": 8, "after_links_k": 9, "final_k": 11,
                    "followup": {"ran": True, "complete": False, "retrieval_ms": retrieval_ms}},
        usage={"cost_usd": 0.006,
               "by_stage": {"query": {"cost_usd": 0.001}, "grade": {"cost_usd": 0.002}}},
        timings_ms={"query": 1000.0, "grade": 4000.0, "answer": 8000.0, "total": 16_000.0},
        **extra,
    )  # fmt: skip


def test_the_follow_up_is_left_out_of_cost_and_latency_on_request():
    out = agent_metrics.cost_latency([graded("a"), graded("b", retrieval_ms=None)])
    assert out["cost_per_question_without_query_usd"] == 0.005
    assert out["cost_per_question_without_query_and_followup_usd"] == 0.003
    latency = out["latency_ms"]
    assert latency["total_minus_query"]["p50"] == 15_000.0
    assert latency["total_minus_query_and_grade"]["p50"] == 11_000.0
    assert latency["total_minus_query_and_followup"]["p50"] == 10_750.0  # 10,500 and 11,000
    follow = agent_metrics.corrective_metrics([graded("a")])["followup"]
    assert follow["grade_ms"]["p50"] == 4000.0 and follow["followup_ms"]["p50"] == 4500.0


# --- dry run and estimate ---------------------------------------------------------------------


def question(qid, qtype, **extra):
    return {"id": qid, "type": qtype, "gold": [], **extra}


def test_the_agent_dry_run_adds_the_tool_routes_and_the_appendix_hop():
    qs = [
        question("q1", "lookup"), question("q2", "temporal"), question("q3", "false_premise"),
        question("q4", "partial"), question("q5", "out_of_scope"),
        question("q6", "multi_hop", gold=[{"slug": "x", "appendix": "01"}]),
        question("q7", "multi_hop", gold=[{"slug": "x", "appendix": "02"}]),
        question("p1", "calculation", expected_tool="check_limit"),
        question("p2", "calculation", expected_tool="calc_installment"),
        question("p3", "calculation", expected_tool="check_limit"),
    ]  # fmt: skip
    assert [q["id"] for q in agent_sample(qs)] == ["q1", "q2", "q3", "q4", "q5", "q7", "p1", "p2"]


def test_the_estimate_weights_each_route_by_its_share():
    dry = [
        record("d", usage={"cost_usd": 0.004}),
        record("o", "out_of_scope", usage={"cost_usd": 0.0002}),
        record("c", "calculation", expected_tool="check_limit", usage={"cost_usd": 0.005}),
    ]
    full = (
        [question(f"d{i}", "lookup") for i in range(10)]
        + [question(f"o{i}", "out_of_scope") for i in range(5)]
        + [question(f"c{i}", "calculation", expected_tool="calc_installment") for i in range(5)]
    )
    out = estimate(dry, len(full), full)
    assert out["estimated_cost_usd"] == pytest.approx(10 * 0.004 + 5 * 0.0002 + 5 * 0.005)
    assert out["by_route"]["out_of_scope"]["dry_run_questions"] == 1


def test_tool_results_render_for_the_answer_and_the_checks():
    limit_args = {"limit_kind": "general", "used_this_month": 83_000_000,
                  "planned_amount": 20_000_000}  # fmt: skip
    calls = [
        {"name": "check_limit", "args": limit_args,
         "result": run_tool("check_limit", {**limit_args, "as_of": "2026-12-17"})},
        {"name": "calc_savings_interest", "args": {"deposit": 1, "annual_rate_percent": 5},
         "result": run_tool("calc_savings_interest", {"deposit": 1, "annual_rate_percent": 5})},
    ]  # fmt: skip
    text = render_tool_results(calls)
    assert text.startswith("1. Công cụ check_limit")
    assert "Hạn mức tối đa 100.000.000 đồng một tháng" in text
    assert "Còn lại 17.000.000 đồng" in text and "Kết luận: vượt hạn mức" in text
    assert "Vượt quá hạn mức 3.000.000 đồng" in text
    assert "khoản 1 Điều 26 Thông tư 40/2024/TT-NHNN (văn bản hợp nhất)" in text
    assert "2. Công cụ calc_savings_interest" in text and "- Lỗi (invalid_input)" in text


# --- gate calibration -------------------------------------------------------------------------


def gate_row(qid, score, in_scope=True, route="documents", calculation_only=False):
    return {"id": qid, "type": "lookup" if in_scope else "out_of_scope", "in_scope": in_scope,
            "top1_cosine": score, "route": route, "calculation_only": calculation_only,
            "expected_route": "documents" if in_scope else "out_of_scope"}  # fmt: skip


ROWS = [
    gate_row("a", 0.70), gate_row("b", 0.62), gate_row("c", 0.58), gate_row("d", 0.66),
    gate_row("o1", 0.50, False), gate_row("o2", 0.60, False),
    gate_row("o3", 0.40, False, route="out_of_scope"),
    gate_row("k", 0.30, calculation_only=True, route="calculation"),
]  # fmt: skip


def test_the_agent_population_and_the_rule():
    scored = gate_calibration.population(ROWS, agent=True)
    assert [r["id"] for r in scored] == ["a", "b", "c", "d", "o1", "o2"]
    result = gate_calibration.analyse(ROWS, agent=True)
    assert result["threshold"] == 0.56 and result["out_of_scope"]["caught_ids"] == ["o1"]
    assert result["population"]["left_out_calculation_only"] == ["k"]
    assert result["out_of_scope_layers"]["counts"] == {"route": 1, "gate": 1,
                                                       "model (answers run)": 1}  # fmt: skip
    nearby = {row["threshold"]: row for row in result["nearby"]}
    assert nearby[0.61]["in_scope_refused"] == 1 and nearby[0.61]["out_of_scope_caught"] == 2


def test_leave_one_out_refuses_only_a_lone_minimum():
    loo = gate_calibration.leave_one_out(ROWS[:4])
    assert loo["refused"] == 1 and loo["refused_questions"][0]["id"] == "c"
    assert loo["wilson95"][0] < 0.25 < loo["wilson95"][1]
    tied = gate_calibration.leave_one_out([gate_row("x", 0.6), gate_row("y", 0.6)])
    assert tied["refused"] == 0


def test_bootstrap_is_deterministic_and_out_of_bag():
    first = gate_calibration.bootstrap(ROWS[:6], resamples=200)
    again = gate_calibration.bootstrap(ROWS[:6], resamples=200)
    assert first == again
    low, high = first["threshold"]["ci95"]
    assert 0.56 <= low <= high <= 0.68
    assert gate_calibration.wilson(0, 0) is None


# --- the decision rule ------------------------------------------------------------------------


def calc_record(qid, ok=True):
    call = {"name": "calc_installment", "args": LOAN, "result": {"ok": True}}
    return record(qid, "calculation", expected_tool="calc_installment", expected_args=LOAN,
                  expected_result=LOAN_RESULT, tool_calls=[call] if ok else [],
                  route={"route": "calculation", "tool": "calc_installment"},
                  answer="Trả 2.647.842 đồng." if ok else "Không rõ.")  # fmt: skip


def test_decide_applies_every_criterion():
    classic = (
        [record(f"d{i}") for i in range(5)]
        + [record("o", "out_of_scope", answerability="none")]
        + [calc_record(f"c{i}", ok=False) for i in range(20)]
    )
    agent = [record(f"d{i}", route={"route": "documents"}) for i in range(5)] + [
        record("o", "out_of_scope", status="refused_by_route", answerability="none",
               route={"route": "out_of_scope"})
    ] + [calc_record(f"c{i}") for i in range(20)]  # fmt: skip
    result = agent_decision.decide(classic, agent, None)
    criteria = result["criteria"]
    assert criteria["1_calculation"]["holds"] and criteria["1_calculation"]["agent_correct"] == 20
    assert not criteria["2_appendix_and_recall"]["holds"]  # no appendix question here
    assert criteria["4_out_of_scope_refused"]["holds"]
    assert criteria["6_route_accuracy"]["holds"]
    assert criteria["8_ragas"]["holds"] is None
    assert result["agent_becomes_default"] is False
    assert result["grader"]["keeps_followup_on"] is False


def test_a_follow_up_that_ships_off_is_judged_without_it():
    """The follow-up adds chunks but no gold the links had not found, and its grade call takes
    4 s: it ships off, so criterion 2 reads the context after the links and criterion 7 leaves
    out its cost and time. With it, the agent would be 15 s against classic's 9 s (> 1.5×)."""
    gold = [{"slug": "x", "appendix": "02"}]
    classic = [record(f"d{i}", "multi_hop", gold=gold, context_gold_ranks=[None])
               for i in range(10)]  # fmt: skip
    agent = [graded(f"d{i}", qtype="multi_hop", gold=gold, retrieval_gold_ranks=[None],
                    links_gold_ranks=[9], context_gold_ranks=[9]) for i in range(10)]  # fmt: skip
    result = agent_decision.decide(classic, agent, None)
    assert result["grader"]["keeps_followup_on"] is False
    assert result["grader"]["recall_before"] == result["grader"]["recall_after"] == 1.0
    second = result["criteria"]["2_appendix_and_recall"]
    assert second["judged_on"] == "after_links" and second["holds"]
    assert second["agent_second_hop"] == {"retrieved": 0, "after_links": 10, "final": 10}
    cost = result["criteria"]["7_cost_and_latency"]
    assert cost["judged_on"] == "without_followup" and cost["holds"]
    assert cost["with_followup"]["holds"] is False
    assert cost["with_followup"]["agent_p50_ms"] == 15_000.0 and cost["classic_p50_ms"] == 9000.0
    assert cost["without_followup"]["agent_p50_ms"] == 10_500.0
    assert cost["without_followup"]["agent_cost_usd"] == 0.003
    assert cost["without_followup"]["agent_p50_minus_grade_call_only_ms"] == 11_000.0
    assert result["shipped"]["followup"] is False
    assert result["shipped"]["answers_with_followup_chunks"] == 10


def test_records_of_refuses_a_question_in_two_reports():
    with pytest.raises(SystemExit):
        agent_decision.records_of([{"questions": [record("a")]}, {"questions": [record("a")]}])


def test_installment_results_name_the_months_paid_alike():
    loan = {"name": "calc_installment", "args": LOAN, "result": run_tool("calc_installment", LOAN)}
    text = render_tool_results([loan])
    assert "Tháng 1 đến tháng 5 (5 tháng): mỗi tháng trả 2.647.842 đồng; tháng 6" in text
    falling = {**LOAN, "method": "declining_balance"}
    other = {"name": "calc_installment", "args": falling,
             "result": run_tool("calc_installment", falling)}  # fmt: skip
    assert "Tháng 1 đến tháng" not in render_tool_results([other])
