import ast
import json
from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path

import pytest

from eval import reference_calc as rc
from eval.metrics import flat
from ingestion.build_index import CHUNKS_PATH

TODAY = date(2026, 12, 16)


def _error(code, fn, *args, **kwargs):
    with pytest.raises(rc.CalcError) as caught:
        fn(*args, **kwargs)
    assert caught.value.code == code
    return caught.value


# --- calc_installment -------------------------------------------------------------------------


def test_equal_payment_follows_the_annuity_and_the_last_month_absorbs_the_rounding():
    loan = rc.installment(10_000_000, 12, 12, "equal_payment")
    # 10,000,000 x 0.01 / (1 - 1.01^-12) = 888,487.88 -> 888,488
    assert [row["payment"] for row in loan["schedule"][:-1]] == [888_488] * 11
    assert loan["first_payment"] == 888_488 and loan["last_payment"] == 888_485
    assert loan["schedule"][0]["interest"] == 100_000  # 1% of the whole principal
    assert sum(row["principal"] for row in loan["schedule"]) == 10_000_000
    assert loan["schedule"][-1]["balance"] == 0
    assert loan["total_interest"] == 661_853
    assert loan["total_payment"] == 10_661_853
    assert loan["convention"] == "months/12" and loan["annual_rate_percent"] == "12"


def test_declining_balance_pays_equal_principal_and_interest_on_the_balance():
    loan = rc.installment(12_000_000, 12, 12, "declining_balance")
    payments = [row["payment"] for row in loan["schedule"]]
    assert payments == [1_000_000 + 10_000 * k for k in range(12, 0, -1)]
    assert loan["first_payment"] == 1_120_000 and loan["last_payment"] == 1_010_000
    assert loan["total_interest"] == 780_000 and loan["total_payment"] == 12_780_000


def test_flat_rate_charges_interest_on_the_original_principal_every_month():
    loan = rc.installment(10_000_000, 12, 12, "flat_rate")
    # 1% of 10,000,000 every month; principal 833,333 in months 1-11, the rest (833,337) last
    assert {row["interest"] for row in loan["schedule"]} == {100_000}
    assert [row["principal"] for row in loan["schedule"]] == [833_333] * 11 + [833_337]
    assert loan["first_payment"] == 933_333 and loan["last_payment"] == 933_337
    assert loan["total_interest"] == 1_200_000 and loan["total_payment"] == 11_200_000
    assert loan["schedule"][-1]["balance"] == 0 and loan["method"] == "flat_rate"


def test_flat_rate_rounds_the_monthly_interest_once():
    # 7,000,000 x 10% / 12 = 58,333.33 -> 58,333 each month; the total is 3 x 58,333 = 174,999
    loan = rc.installment(7_000_000, 10, 3, "flat_rate")
    assert [row["payment"] for row in loan["schedule"]] == [2_391_666, 2_391_666, 2_391_667]
    assert loan["total_interest"] == 174_999 and loan["total_payment"] == 7_174_999
    # with no interest, flat_rate and declining_balance give the same schedule
    assert (
        rc.installment(10_000_000, 0, 3, "flat_rate")["schedule"]
        == rc.installment(10_000_000, 0, 3, "declining_balance")["schedule"]
    )


def test_zero_rate_and_the_principal_remainder_in_the_last_month():
    flat_loan = rc.installment(12_000_000, 0, 12, "equal_payment")
    assert {row["payment"] for row in flat_loan["schedule"]} == {1_000_000}
    assert flat_loan["total_interest"] == 0
    split = rc.installment(10_000_000, 0, 3, "declining_balance")
    assert [row["principal"] for row in split["schedule"]] == [3_333_333, 3_333_333, 3_333_334]


def test_interest_rounds_half_up_to_the_dong():
    # 100,050 x 1% = 1,000.5 đồng: half-up gives 1,001 (round() would give 1,000)
    (row,) = rc.installment(100_050, 12, 1, "declining_balance")["schedule"]
    assert row["interest"] == 1_001 and row["payment"] == 101_051
    assert rc.round_dong(Decimal("2.5")) == 3 and rc.round_dong(Decimal("2.4999")) == 2


def test_a_decimal_rate_is_read_from_its_text():
    assert rc._rate(0.1) == Decimal("0.1")  # not 0.1000000000000000055511151231257827
    loan = rc.installment(10_000_000, 10.5, 7, "equal_payment")
    assert loan["annual_rate_percent"] == "10.5"
    assert loan["first_payment"] == 1_479_007
    assert rc.installment(10_000_000, 10.50, 7, "equal_payment") == loan


# --- calc_savings_interest --------------------------------------------------------------------


def test_savings_interest_by_months_and_by_days():
    by_months = rc.savings_interest(50_000_000, 6, months=6)
    assert by_months["interest"] == 1_500_000 and by_months["total_at_maturity"] == 51_500_000
    assert by_months["convention"] == "months/12"
    by_days = rc.savings_interest(100_000_000, 5.5, days=91)
    assert by_days["interest"] == 1_371_233  # 1,371,232.88
    assert by_days["convention"] == "days/365"
    year = rc.savings_interest(100_000_000, 5.5, days=365)["interest"]
    assert year == rc.savings_interest(100_000_000, 5.5, months=12)["interest"] == 5_500_000


def test_savings_needs_exactly_one_term():
    _error("invalid_input", rc.savings_interest, 10_000_000, 5, months=3, days=90)
    _error("invalid_input", rc.savings_interest, 10_000_000, 5)


# --- check_limit ------------------------------------------------------------------------------


def test_check_limit_uses_the_row_in_force_on_the_date():
    before = rc.check_limit("general", 0, 1, as_of="2025-11-04")
    assert before["legal_basis"]["document"] == "40-2024-tt-nhnn-goc"
    assert before["legal_basis"]["amended_by"] is None
    after = rc.check_limit("listed_payments", 0, 1, as_of="2025-11-05")
    assert after["limit"] == 300_000_000
    assert after["legal_basis"]["provision"] == "khoản 3 Điều 26"
    assert after["legal_basis"]["amended_by"] == "khoản 3 Điều 10 Thông tư 41/2025/TT-NHNN"
    old_listed = rc.check_limit("listed_payments", 0, 1, as_of="2025-11-04")
    assert old_listed["limit"] == 100_000_000
    assert rc.check_limit("general", 0, 1, as_of="2024-07-17")["as_of"] == "2024-07-17"
    _error("no_row_in_force", rc.check_limit, "general", 0, 1, as_of="2024-07-16")
    today = rc.check_limit("general", 0, 1, today=TODAY)
    assert today["as_of"] == "2026-12-16"
    assert today["legal_basis"]["document"] == "40-2024-tt-nhnn-vbhn"


def test_check_limit_remaining_and_fits():
    exact = rc.check_limit("general", 70_000_000, 30_000_000, today=TODAY)
    assert exact["remaining"] == 30_000_000 and exact["fits"] is True  # the limit itself fits
    over = rc.check_limit("general", 70_000_000, 30_000_001, today=TODAY)
    assert over["fits"] is False
    spent = rc.check_limit("general", 120_000_000, 1, today=TODAY)
    assert spent["remaining"] == 0 and spent["fits"] is False


def test_limit_rows_cover_each_kind_without_gaps_or_overlaps():
    for kind in rc.LIMIT_KINDS:
        rows = sorted(
            (r for r in rc.LIMIT_ROWS if r["kind"] == kind), key=lambda r: r["effective_from"]
        )
        assert rows[0]["effective_from"] == "2024-07-17"
        for prev, nxt in zip(rows, rows[1:], strict=False):
            end = date.fromisoformat(prev["effective_to"])
            assert date.fromisoformat(nxt["effective_from"]) == end + timedelta(days=1)
        assert rows[-1]["effective_to"] is None


def test_each_row_quotes_its_article_26_chunk():
    if not CHUNKS_PATH.exists():
        pytest.skip("chunks.jsonl is not built")
    with CHUNKS_PATH.open(encoding="utf-8") as fh:
        texts = {c["chunk_id"]: flat(c["text"]) for c in map(json.loads, fh)}
    for row in rc.LIMIT_ROWS:
        text = texts[f"{row['document']}#d26"]
        assert flat(row["quoted"]) in text, row
        assert row["provision"].split()[1] + "." in text  # "khoản 3" -> a "3." clause


# --- inputs and the test-set helpers ----------------------------------------------------------


@pytest.mark.parametrize(
    "call",
    [
        lambda: rc.installment(True, 12, 12, "equal_payment"),
        lambda: rc.installment(99_999, 12, 12, "equal_payment"),
        lambda: rc.installment(10_000_000, 12, 12.0, "equal_payment"),
        lambda: rc.installment(10_000_000, 101, 12, "equal_payment"),
        lambda: rc.installment(10_000_000, "12", 12, "equal_payment"),
        lambda: rc.installment(10_000_000, 12, 12, "flat"),
        lambda: rc.savings_interest(-1, 5, months=6),
        lambda: rc.check_limit("daily", 0, 1, today=TODAY),
        lambda: rc.check_limit("general", 0, 0, today=TODAY),
        lambda: rc.check_limit("general", 0, 1, as_of="05/11/2025"),
    ],
)
def test_invalid_inputs_are_rejected(call):
    _error("invalid_input", call)


def test_expected_result_keeps_the_fields_a_question_stores():
    args = {"principal": 10_000_000, "annual_rate_percent": 12, "months": 12}
    loan = rc.expected_result("calc_installment", {**args, "method": "equal_payment"})
    assert loan == {
        "first_payment": 888_488,
        "last_payment": 888_485,
        "total_interest": 661_853,
        "total_payment": 10_661_853,
    }
    limit = rc.expected_result(
        "check_limit",
        {
            "limit_kind": "listed_payments",
            "used_this_month": 250_000_000,
            "planned_amount": 50_000_000,
        },
        today=TODAY,
    )
    assert limit == {
        "limit": 300_000_000,
        "remaining": 50_000_000,
        "fits": True,
        "legal_basis": {
            "document": "40-2024-tt-nhnn-vbhn",
            "provision": "khoản 3 Điều 26",
            "amended_by": "khoản 3 Điều 10 Thông tư 41/2025/TT-NHNN",
            "effective_from": "2025-11-05",
            "effective_to": None,
        },
    }


def test_validate_args_names_the_problem():
    good = {"deposit": 50_000_000, "annual_rate_percent": 6, "months": 6}
    assert rc.validate_args("calc_savings_interest", good) == []
    assert rc.validate_args("calc_loan", good)
    assert rc.validate_args("calc_savings_interest", [good])
    missing = rc.validate_args("calc_savings_interest", {"deposit": 50_000_000})
    assert missing == ["expected_args misses 'annual_rate_percent'"]
    unknown = rc.validate_args("calc_savings_interest", {**good, "tax": 5})
    assert unknown == ["expected_args has an unknown argument 'tax'"]
    rejected = rc.validate_args("calc_savings_interest", {**good, "days": 30})
    assert rejected and "invalid_input" in rejected[0]


def test_headline_amounts_and_their_written_form():
    assert rc.format_dong(1_234_567) == "1.234.567" and rc.format_dong(0) == "0"
    loan = rc.expected_result(
        "calc_installment",
        {"principal": 12_000_000, "annual_rate_percent": 12, "months": 12,
         "method": "declining_balance"},
    )  # fmt: skip
    assert rc.headline_amounts("calc_installment", loan) == [1_120_000]
    spent = {"limit": 100_000_000, "remaining": 0, "fits": False}
    assert rc.headline_amounts("check_limit", spent) == [100_000_000]
    some = {"limit": 100_000_000, "remaining": 30_000_000, "fits": False}
    assert rc.headline_amounts("check_limit", some) == [100_000_000, 30_000_000]


def test_the_module_imports_only_the_standard_library():
    """Independence from the tool code: no project import, so the tools cannot share its logic."""
    tree = ast.parse(Path(rc.__file__).read_text(encoding="utf-8"))
    modules = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules |= {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom):
            modules.add((node.module or "").split(".")[0])
    assert modules <= {"__future__", "datetime", "decimal", "typing"}, modules
