"""The Task 10 rule (eval.fix_decision): conditions A-E on variants of Task 9's own records, which
judge() compares against themselves, and the replay's fidelity on Task 9's run. No API call."""

import copy
import json

import pytest

from eval.agent_decision import records_of
from eval.fix_decision import (
    RULES,
    absence_claims,
    calculation_repairs,
    fixes_of,
    judge,
    link_ids,
    needs_repair,
    stage_recall,
)
from retrieval.hybrid import INDEX_ROOT
from retrieval.runtime import ROOT
from tools.articles import PARSED_DIR

REPORTS = ROOT / "eval" / "reports"
TASK9_AGENT = REPORTS / "answers_20261217-113029.json"
CLASSIC = [
    REPORTS / "answers_20261214-204619_rescored-c3.json",
    REPORTS / "answers_20261216-113512_rescored-c3.json",
    REPORTS / "answers_20261217-112231.json",
]
DAY = "2026-12-17"


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def runs():
    classic = records_of([load(p) for p in CLASSIC])
    return classic, load(TASK9_AGENT)["questions"]


def by_id(records):
    return {r["id"]: r for r in records}


def fixed(prev, claims_go=True):
    """Task 9's records as if every fix worked: p2-52 answered, two calculation answers that
    needed a repair passed on the first pass, and (claims_go) the unmarked absence claims gone."""
    new = copy.deepcopy(prev)
    rows = by_id(new)
    p2_52 = rows["p2-52"]
    p2_52.update(status="answered", answerability="full")
    p2_52["checks"]["final"]["passed"] = True
    for qid in ("p2-09", "p2-10"):
        rows[qid]["checks"]["first"]["passed"] = True
    for claim in absence_claims(new) if claims_go else []:  # only the claim sentences go
        rows[claim["id"]]["answer"] = rows[claim["id"]]["answer"].replace(claim["sentence"], "")
    return new


def plain_full(records, n):
    """n documents-route in-scope answers labelled full whose links Task 9 recorded none of."""
    return [
        r["id"] for r in records
        if r["type"] not in ("out_of_scope", "partial") and r["answerability"] == "full"
        and (r.get("route") or {}).get("route") == "documents" and not link_ids(r)
    ][:n]  # fmt: skip


# --- measures ---------------------------------------------------------------------------------


def record(qid, answer, status="answered", **extra):
    return {"id": qid, "type": "lookup", "status": status, "answer": answer, **extra}


def test_absence_claims_count_unmarked_document_claims_in_model_text_only():
    records = [
        record("a", "Các văn bản hiện có không quy định mức phí cụ thể. Phí do ví tự đặt [2]."),
        record("b", "Văn bản không quy định thời hạn [1]."),  # marked: a passage is cited
        record("c", "Các đoạn trích không nêu mức phí."),  # names the passages
        record("d", "Doanh nghiệp cần biết: luật không đề cập trường hợp này."),  # "doanh" ≠ "đoạn"
        record("e", "Xin lỗi, các văn bản không quy định.", status="refused_by_route"),
        record("f", "Pháp luật chưa có quy định về việc này.", status="refused_by_model"),
        record("g", "Mình đã tìm trong tài liệu nhưng không thấy.", status="answered"),
    ]
    found = absence_claims(records)
    assert [f["id"] for f in found] == ["a", "d", "f"]
    assert found[0]["sentence"] == "Các văn bản hiện có không quy định mức phí cụ thể."


def test_needs_repair_is_a_failed_first_pass_that_is_not_a_refusal():
    first = {"answerability": "full"}
    assert needs_repair({"outputs": {"first": first}, "checks": {"first": {"passed": False}}})
    assert not needs_repair({"outputs": {"first": first}, "checks": {"first": {"passed": True}}})
    refusal = {"outputs": {"first": {"answerability": "none"}},
               "checks": {"first": {"passed": False}}}  # fmt: skip
    assert not needs_repair(refusal) and not needs_repair({"status": "refused_by_route"})


def test_task9_figures_recomputed(runs):
    _, prev = runs
    assert len(calculation_repairs(prev)) == 10 and len(absence_claims(prev)) == 42
    links, final = stage_recall(prev, "links"), stage_recall(prev, "final")
    assert round(links["recall"], 4) == 0.8578 and round(final["recall"], 4) == 0.8869
    assert links["questions"] == final["questions"] == 109
    assert link_ids(by_id(prev)["p2-52"])[1].endswith("#pl04-loai-f")


# --- the rule ---------------------------------------------------------------------------------


def test_task9_against_itself_fails_c_d_e_and_reverts_each_fix(runs):
    classic, prev = runs
    result = judge(classic, prev, copy.deepcopy(prev), DAY, DAY)
    cond = result["conditions"]
    assert cond["A_task9_criteria_against_classic"]["holds"]
    assert cond["B_against_task9_agent"]["holds"]
    assert cond["C_p2_52_not_refused"] == {"layer": "model", "holds": False}
    assert not cond["D_fewer_calculation_repairs"]["holds"]
    assert cond["E_absence_claims_halved"]["at_most"] == 21
    assert not cond["E_absence_claims_halved"]["holds"]
    assert set(result["revert"]) == {"1a_links", "1b_refusal_prompt", "1c_tool_results"}
    assert result["ship"] == "ag1" and result["stop"] is None  # every fix reverted: ag1 stays
    assert result["decision"].endswith(
        "ag2 does not ship and the default stays ag1, Task 9's agent"
    )
    assert all(result["task9_criteria_recomputed"][k] for k in result["task9_criteria_recomputed"]
               if not k.startswith("8"))  # fmt: skip


def test_every_fix_working_ships_ag2(runs):
    classic, prev = runs
    result = judge(classic, prev, fixed(prev), DAY, DAY)
    assert all(c["holds"] for c in result["conditions"].values()), result["conditions"]
    assert result["revert"] == {} and result["ship"] == "ag2"


def test_a_recall_drop_after_the_links_reverts_the_links(runs):
    classic, prev = runs
    new = fixed(prev)
    row = next(r for r in new if (r.get("links_gold_ranks") or [None])[0] is not None)
    row["links_gold_ranks"] = [None, *row["links_gold_ranks"][1:]]
    result = judge(classic, prev, new, DAY, DAY)
    b2 = result["conditions"]["B_against_task9_agent"]["by_criterion"]["2"]
    assert [r["holds"] for r in b2] == [True, False, True]
    assert list(result["revert"]) == ["1a_links"]


def test_one_gold_unit_fewer_in_the_final_context_is_tolerated(runs):
    classic, prev = runs
    new = fixed(prev)
    rows = [r for r in new if r["type"] != "out_of_scope" and r.get("gold")
            and (r.get("context_gold_ranks") or [None])[0] is not None]  # fmt: skip
    rows[0]["context_gold_ranks"] = [None, *rows[0]["context_gold_ranks"][1:]]
    assert judge(classic, prev, new, DAY, DAY)["revert"] == {}
    rows[1]["context_gold_ranks"] = [None, *rows[1]["context_gold_ranks"][1:]]
    assert list(judge(classic, prev, new, DAY, DAY)["revert"]) == ["1a_links"]


def over_hedge(rows, ids):
    for qid in ids:
        assert rows[qid]["answerability"] == "full"
        rows[qid]["answerability"] = "partial"


def test_new_over_hedging_on_plain_questions_reverts_the_prompt(runs):
    classic, prev = runs
    new = fixed(prev)
    ids = plain_full(new, 3)  # three new over-hedges: 22 + 3 > 23
    over_hedge(by_id(new), ids)
    result = judge(classic, prev, new, DAY, DAY)
    assert not result["conditions"]["B_against_task9_agent"]["holds"]
    assert result["turned_by"]["3"] == dict.fromkeys(ids, "1b_refusal_prompt")
    assert list(result["revert"]) == ["1b_refusal_prompt"]


def test_new_over_hedging_on_calculations_reverts_the_tool_results(runs):
    classic, prev = runs
    new = fixed(prev)
    ids = ["p2-12", "p2-13", "p2-17"]  # calculation route, full and first-pass in Task 9
    over_hedge(by_id(new), ids)
    result = judge(classic, prev, new, DAY, DAY)
    assert result["turned_by"]["3"] == dict.fromkeys(ids, "1c_tool_results")
    assert list(result["revert"]) == ["1c_tool_results"]


def test_each_version_carries_the_fixes_whose_switches_differ_from_ag1():
    assert fixes_of("ag1") == ()
    assert fixes_of("ag2") == ("1a_links", "1b_refusal_prompt", "1c_tool_results")
    assert fixes_of("ag3") == ("1a_links", "1c_tool_results")  # ag2 without a4t
    assert RULES == {"ag2": "per_fix", "ag3": "all_or_nothing"}


def test_the_second_run_leaves_e_out_and_ships_ag3_when_everything_holds(runs):
    classic, prev = runs
    result = judge(classic, prev, fixed(prev, claims_go=False), DAY, DAY, version="ag3")
    assert result["fixes_judged"] == ["1a_links", "1c_tool_results"]
    assert "E_absence_claims_halved" not in result["conditions"]
    assert "E_absence_claims_halved" in result["left_out"]
    assert result["reported_only"]["E_absence_claims"]["ag3"] == 42  # a3t keeps them: reported
    assert all(c["holds"] for c in result["conditions"].values()), result["conditions"]
    row = result["conditions"]["B_against_task9_agent"]["by_criterion"]["1"][0]
    assert set(row) == {"name", "ag3", "task9_agent", "holds"}
    assert result["ship"] == "ag3" and result["revert"] == {}


def test_the_second_run_keeps_ag1_when_any_condition_fails(runs):
    classic, prev = runs
    new = fixed(prev, claims_go=False)
    over_hedge(by_id(new), plain_full(new, 3))  # 22 + 3 > 23: B fails on plain questions only
    result = judge(classic, prev, new, DAY, DAY, version="ag3")
    assert not result["conditions"]["B_against_task9_agent"]["holds"]
    assert result["ship"] == "ag1"
    assert result["decision"] == ("B_against_task9_agent failed: ag3 does not ship and the default"
                                  " stays ag1, Task 9's agent")  # fmt: skip


def test_new_over_hedging_where_the_links_changed_reverts_the_links(runs):
    classic, prev = runs
    new = fixed(prev)
    rows = by_id(new)
    ids = ["q23", "v2-06", "p2-32"]  # documents route, appendix links in Task 9, full
    for qid in ids:
        rows[qid]["corrective"]["added"] = rows[qid]["corrective"]["added"][1:]
    over_hedge(rows, ids)
    result = judge(classic, prev, new, DAY, DAY)
    assert result["turned_by"]["3"] == dict.fromkeys(ids, "1a_links")
    assert list(result["revert"]) == ["1a_links"]


# --- the replay -------------------------------------------------------------------------------


@pytest.mark.skipif(
    not (INDEX_ROOT / "structured").exists() or not PARSED_DIR.exists(),
    reason="the index or the parsed documents are not built",
)
def test_the_replay_reproduces_task9_and_keeps_its_gold():
    from eval.fix_decision import replay

    result = replay(load(TASK9_AGENT))
    assert result["fidelity"]["mismatches"] == []
    links = result["links"]
    assert links["ag1_replay"]["recall_after_links"] == links["recorded"]["recall_after_links"]
    assert (
        links["ag2_replay"]["units_found_after_links"]
        >= (links["ag1_replay"]["units_found_after_links"])
    )
    assert "p2-52" in links["documents_route_questions_given_room_for_the_followup"]
    tools = result["tool_results"]
    assert len(tools["needed_repair_r1"]) == 10
    assert len(tools["would_need_repair_r2"]) < len(tools["needed_repair_r1"])
