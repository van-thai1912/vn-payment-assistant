"""Loan installments and deposit interest: calc_installment and calc_savings_interest.

docs/tools.md is the contract. This module is written apart from eval/reference_calc.py, which
computes the test sets' expected results a second time; tests/test_tools.py compares the two on
the documented examples and on a seeded sweep of inputs.

- Amounts are integers in đồng; a rate is percent per year, read as Decimal(str(value)).
- Arithmetic runs on Decimal with 50 significant digits. Every rounding is half-up to the đồng and
  divides last, so an exact half (x.5) is rounded up as the contract says. The one exception is the
  equal principal part of declining_balance and flat_rate: ⌊P / n⌋, with the rest in the last month.
- calc_installment, months/12: the monthly rate is annual / 12. equal_payment pays an annuity
  (the last month settles the balance); declining_balance pays equal principal plus interest on
  the balance; flat_rate pays equal principal plus interest on the original principal, the same
  every month.
- calc_savings_interest: simple interest paid at maturity, months/12 or days/365, one rounding.
"""

from __future__ import annotations

from collections.abc import Iterator
from decimal import ROUND_HALF_UP, Decimal, localcontext
from typing import Any

from tools.errors import ToolError, percent_per_year, rate_text, whole_number

PRECISION = 50
MIN_PRINCIPAL = 100_000
MAX_AMOUNT = 100_000_000_000
MAX_LOAN_MONTHS = 360
MAX_DEPOSIT_MONTHS = 120
MAX_DEPOSIT_DAYS = 3_650
METHODS = ("equal_payment", "declining_balance", "flat_rate")
# How the agent names each method to the user (generation.prompts renders tool results with them).
METHOD_LABELS = {
    "equal_payment": "trả góp đều (mỗi tháng trả một khoản bằng nhau, lãi tính trên dư nợ còn lại)",
    "declining_balance": "trả gốc đều hằng tháng, lãi tính trên dư nợ giảm dần",
    "flat_rate": "lãi phẳng (lãi tính trên số tiền vay ban đầu, như nhau mỗi tháng)",
}


def half_up(value: Decimal) -> int:
    """Round to the đồng, halves up: 1000.5 -> 1001."""
    return int(value.to_integral_value(rounding=ROUND_HALF_UP))


def _rows(p: int, rate: Decimal, n: int, method: str) -> Iterator[dict[str, int]]:
    """The schedule, month by month. `rate` is percent per year."""
    if method == "equal_payment":
        if rate == 0:
            level = half_up(Decimal(p) / n)
        else:
            r = rate / 1200
            level = half_up(Decimal(p) * r / (1 - (1 + r) ** -n))
    else:
        level = p // n
    flat = half_up(Decimal(p) * rate / 1200)
    balance = p
    for month in range(1, n + 1):
        interest = flat if method == "flat_rate" else half_up(Decimal(balance) * rate / 1200)
        if month == n:
            principal = balance
        elif method == "equal_payment":
            principal = level - interest
        else:
            principal = level
        if principal < 0 or principal > balance:
            raise ToolError("invalid_input", "Các tham số này không cho ra lịch trả nợ hợp lệ.")
        balance -= principal
        yield {
            "month": month,
            "payment": principal + interest,
            "principal": principal,
            "interest": interest,
            "balance": balance,
        }


def calc_installment(
    principal: Any, annual_rate_percent: Any, months: Any, method: Any
) -> dict[str, Any]:
    """The monthly schedule of an installment loan (docs/tools.md, calc_installment)."""
    p = whole_number("principal", principal, MIN_PRINCIPAL, MAX_AMOUNT)
    n = whole_number("months", months, 1, MAX_LOAN_MONTHS)
    rate = percent_per_year(annual_rate_percent)
    if method not in METHODS:
        raise ToolError(
            "invalid_input",
            f"Tham số method phải là một trong {', '.join(METHODS)}, không phải {method!r}.",
        )
    with localcontext() as ctx:
        ctx.prec = PRECISION
        schedule = list(_rows(p, rate, n, method))
    total_interest = sum(row["interest"] for row in schedule)
    return {
        "method": method,
        "principal": p,
        "annual_rate_percent": rate_text(rate),
        "months": n,
        "convention": "months/12",
        "first_payment": schedule[0]["payment"],
        "last_payment": schedule[-1]["payment"],
        "total_interest": total_interest,
        "total_payment": p + total_interest,
        "schedule": schedule,
    }


def calc_savings_interest(
    deposit: Any, annual_rate_percent: Any, months: Any = None, days: Any = None
) -> dict[str, Any]:
    """Simple interest on a term deposit, paid at maturity (docs/tools.md)."""
    amount = whole_number("deposit", deposit, 1, MAX_AMOUNT)
    rate = percent_per_year(annual_rate_percent)
    if (months is None) == (days is None):
        raise ToolError("invalid_input", "Cần đúng một trong hai tham số months hoặc days.")
    with localcontext() as ctx:
        ctx.prec = PRECISION
        if months is not None:
            term = whole_number("months", months, 1, MAX_DEPOSIT_MONTHS)
            interest = half_up(Decimal(amount) * rate * term / 1200)
            unit, convention = "months", "months/12"
        else:
            term = whole_number("days", days, 1, MAX_DEPOSIT_DAYS)
            interest = half_up(Decimal(amount) * rate * term / 36500)
            unit, convention = "days", "days/365"
    return {
        "deposit": amount,
        "annual_rate_percent": rate_text(rate),
        unit: term,
        "convention": convention,
        "interest": interest,
        "total_at_maturity": amount + interest,
    }
