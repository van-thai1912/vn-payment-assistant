"""Reference calculations for the calculation questions of the test sets (Task 8).

docs/tools.md specifies the phase-2 tools. This module implements the three that calculate
(calc_installment, calc_savings_interest, check_limit) a second time, apart from the tool code,
so that a question's expected_result does not come from the code it will test. It imports only
the standard library (tests/test_reference_calc.py checks that) and keeps its own copy of the
check_limit table.

Conventions (docs/tools.md):
- amounts are integers in đồng; rates are percent per year, read with Decimal(str(value));
- every rounding is half-up to the đồng, except the equal principal split of declining_balance
  and flat_rate, which rounds down and gives the remainder to the last month;
- installments: monthly rate = annual rate / 12 (months/12); interest on the balance at the start
  of each month, except flat_rate (Task 9: "lãi phẳng"), whose interest is on the original
  principal, the same every month; savings: simple interest paid at maturity, months/12 or
  days/365;
- check_limit: the row in force on as_of (default: today in Asia/Saigon) of the monthly limits in
  Điều 26 of Thông tư 40/2024/TT-NHNN, original text until 2025-11-04, consolidated text after.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation, localcontext
from typing import Any

VN_TZ = timezone(timedelta(hours=7))  # Asia/Saigon, no daylight saving
PRECISION = 50
ONE = Decimal(1)

TOOLS = ("calc_installment", "calc_savings_interest", "check_limit")
METHODS = ("equal_payment", "declining_balance", "flat_rate")
LIMIT_KINDS = ("general", "listed_payments")

MIN_PRINCIPAL = 100_000
MAX_AMOUNT = 100_000_000_000  # 100 billion đồng: the largest loan, deposit or wallet amount
MAX_LOAN_MONTHS = 360
MAX_SAVINGS_MONTHS = 120
MAX_SAVINGS_DAYS = 3_650
MAX_RATE = Decimal(100)

ARGS: dict[str, dict[str, tuple[str, ...]]] = {
    "calc_installment": {
        "required": ("principal", "annual_rate_percent", "months", "method"),
        "optional": (),
    },
    "calc_savings_interest": {
        "required": ("deposit", "annual_rate_percent"),
        "optional": ("months", "days"),  # exactly one of them
    },
    "check_limit": {
        "required": ("limit_kind", "used_this_month", "planned_amount"),
        "optional": ("as_of",),
    },
}
# What a test question stores as expected_result: the full result minus the schedule, the echoed
# inputs and the quoted text.
RESULT_FIELDS: dict[str, tuple[str, ...]] = {
    "calc_installment": ("first_payment", "last_payment", "total_interest", "total_payment"),
    "calc_savings_interest": ("interest", "total_at_maturity", "convention"),
    "check_limit": ("limit", "remaining", "fits", "legal_basis"),
}
LEGAL_BASIS_FIELDS = ("document", "provision", "amended_by", "effective_from", "effective_to")

# Monthly limits of Điều 26, per kind and period. "quoted" is the limiting phrase as the chunk text
# gives it (a test finds it in the chunk); "scope" says what the limit covers.
LIMIT_ROWS: tuple[dict[str, Any], ...] = (
    {
        "kind": "general",
        "effective_from": "2024-07-17",
        "effective_to": "2025-11-04",
        "limit": 100_000_000,
        "document": "40-2024-tt-nhnn-goc",
        "provision": "khoản 1 Điều 26",
        "amended_by": None,
        "quoted": "tối đa là 100 (một trăm) triệu đồng Việt Nam trong một tháng",
        "scope": (
            "Giao dịch chuyển tiền và thanh toán theo điểm b, c, d, đ khoản 2 Điều 25, qua mọi ví"
            " điện tử cá nhân của một khách hàng tại một tổ chức. Không áp dụng (khoản 2 Điều 26):"
            " ví của người đã ký hợp đồng, thỏa thuận làm đơn vị chấp nhận thanh toán (điểm a) và"
            " các giao dịch thanh toán liệt kê tại điểm b."
        ),
    },
    {
        "kind": "listed_payments",
        "effective_from": "2024-07-17",
        "effective_to": "2025-11-04",
        "limit": 100_000_000,
        "document": "40-2024-tt-nhnn-goc",
        "provision": "khoản 3 Điều 26",
        "amended_by": None,
        "quoted": (
            "không lớn hơn tổng hạn mức giao dịch qua các ví điện tử cá nhân đã được tổ chức cung"
            " ứng dịch vụ ví điện tử cấp cho khách hàng đó"
        ),
        "scope": (
            "Các giao dịch thanh toán liệt kê tại điểm b khoản 2 Điều 26. Tổ chức phải quy định"
            " tổng hạn mức cho các giao dịch này không lớn hơn hạn mức chung đã cấp cho khách hàng"
            " theo khoản 1, tức tối đa 100 triệu đồng một tháng."
        ),
    },
    {
        "kind": "general",
        "effective_from": "2025-11-05",
        "effective_to": None,
        "limit": 100_000_000,
        "document": "40-2024-tt-nhnn-vbhn",
        "provision": "khoản 1 Điều 26",
        "amended_by": "khoản 1 Điều 10 Thông tư 41/2025/TT-NHNN",
        "quoted": "tối đa là 100 (một trăm) triệu đồng Việt Nam trong một tháng",
        "scope": (
            "Giao dịch chuyển tiền và thanh toán theo điểm b, c, d, đ khoản 2 Điều 25 (rút tiền"
            " về tài khoản của chính chủ ví theo điểm a không nằm trong danh sách này), qua mọi"
            " ví điện tử cá nhân của một khách hàng tại một tổ chức. Không áp dụng với ví cá nhân"
            " của người đã ký hợp đồng, thỏa thuận làm đơn vị chấp nhận thanh toán."
        ),
    },
    {
        "kind": "listed_payments",
        "effective_from": "2025-11-05",
        "effective_to": None,
        "limit": 300_000_000,
        "document": "40-2024-tt-nhnn-vbhn",
        "provision": "khoản 3 Điều 26",
        "amended_by": "khoản 3 Điều 10 Thông tư 41/2025/TT-NHNN",
        "quoted": "không vượt quá 300 (ba trăm) triệu đồng Việt Nam trong một tháng",
        "scope": (
            "Hạn mức thêm, ngoài hạn mức chung, mà tổ chức được quy định cho các giao dịch thanh"
            " toán liệt kê tại khoản 3 Điều 26; tổng hạn mức này không vượt quá 300 triệu đồng một"
            " tháng."
        ),
    },
)


class CalcError(ValueError):
    """An input the tool contract rejects; `code` is the contract's error code."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


# --- inputs -----------------------------------------------------------------------------------


def _integer(name: str, value: Any, low: int, high: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise CalcError("invalid_input", f"{name} must be an integer, not {value!r}")
    if not low <= value <= high:
        raise CalcError("invalid_input", f"{name} must be between {low} and {high}, not {value}")
    return value


def _rate(value: Any) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise CalcError("invalid_input", f"annual_rate_percent must be a number, not {value!r}")
    try:
        rate = Decimal(str(value))
    except InvalidOperation as exc:
        raise CalcError("invalid_input", f"annual_rate_percent {value!r} is not a number") from exc
    if not rate.is_finite() or not 0 <= rate <= MAX_RATE:
        raise CalcError("invalid_input", f"annual_rate_percent must be between 0 and 100: {value}")
    return rate


def _date(value: Any) -> date:
    if not isinstance(value, str):
        raise CalcError("invalid_input", f"as_of must be a date YYYY-MM-DD, not {value!r}")
    try:
        return date.fromisoformat(value)
    except ValueError as exc:
        raise CalcError("invalid_input", f"as_of must be a date YYYY-MM-DD, not {value!r}") from exc


def _text(rate: Decimal) -> str:
    """'12', '10.5': the rate as written, without trailing zeros or an exponent."""
    return format(rate.normalize(), "f")


def round_dong(value: Decimal) -> int:
    """Half-up to the đồng: 1000.5 -> 1001 (Python's round() would give 1000)."""
    return int(value.quantize(ONE, rounding=ROUND_HALF_UP))


def today_vn() -> date:
    return datetime.now(VN_TZ).date()


def format_dong(amount: int) -> str:
    """1234567 -> '1.234.567', the way the gold answers write amounts."""
    return f"{amount:,}".replace(",", ".")


# --- calc_installment -------------------------------------------------------------------------


def installment(
    principal: Any, annual_rate_percent: Any, months: Any, method: Any
) -> dict[str, Any]:
    """The monthly schedule of a loan; docs/tools.md, calc_installment."""
    p = _integer("principal", principal, MIN_PRINCIPAL, MAX_AMOUNT)
    n = _integer("months", months, 1, MAX_LOAN_MONTHS)
    rate = _rate(annual_rate_percent)
    if method not in METHODS:
        raise CalcError("invalid_input", f"method must be one of {METHODS}, not {method!r}")
    with localcontext() as ctx:
        ctx.prec = PRECISION
        r = rate / 1200  # months/12: the monthly rate as a fraction
        if method == "equal_payment":
            if r == 0:
                level = round_dong(Decimal(p) / n)
            else:
                level = round_dong(Decimal(p) * r / (1 - (1 + r) ** -n))
        else:
            level = p // n  # the equal principal part, rounded down
        flat_interest = round_dong(Decimal(p) * rate / 1200)  # flat_rate: on the original sum
        balance = p
        schedule = []
        for month in range(1, n + 1):
            interest = flat_interest if method == "flat_rate" else round_dong(balance * rate / 1200)
            last = month == n
            if method == "equal_payment":
                part = balance if last else level - interest
            else:
                part = balance if last else level
            if part < 0 or part > balance:
                raise CalcError("invalid_input", "these inputs give no valid schedule")
            balance -= part
            schedule.append(
                {
                    "month": month,
                    "payment": part + interest,
                    "principal": part,
                    "interest": interest,
                    "balance": balance,
                }
            )
    total_interest = sum(row["interest"] for row in schedule)
    return {
        "method": method,
        "principal": p,
        "annual_rate_percent": _text(rate),
        "months": n,
        "convention": "months/12",
        "first_payment": schedule[0]["payment"],
        "last_payment": schedule[-1]["payment"],
        "total_interest": total_interest,
        "total_payment": p + total_interest,
        "schedule": schedule,
    }


# --- calc_savings_interest --------------------------------------------------------------------


def savings_interest(
    deposit: Any, annual_rate_percent: Any, months: Any = None, days: Any = None
) -> dict[str, Any]:
    """Simple interest paid at maturity; docs/tools.md, calc_savings_interest."""
    d = _integer("deposit", deposit, 1, MAX_AMOUNT)
    rate = _rate(annual_rate_percent)
    if (months is None) == (days is None):
        raise CalcError("invalid_input", "give exactly one of months or days")
    with localcontext() as ctx:
        ctx.prec = PRECISION
        if months is not None:
            term = _integer("months", months, 1, MAX_SAVINGS_MONTHS)
            interest = round_dong(Decimal(d) * rate * term / 1200)
            convention, unit = "months/12", "months"
        else:
            term = _integer("days", days, 1, MAX_SAVINGS_DAYS)
            interest = round_dong(Decimal(d) * rate * term / 36500)
            convention, unit = "days/365", "days"
    return {
        "deposit": d,
        "annual_rate_percent": _text(rate),
        unit: term,
        "convention": convention,
        "interest": interest,
        "total_at_maturity": d + interest,
    }


# --- check_limit ------------------------------------------------------------------------------


def limit_row(kind: Any, on: date) -> dict[str, Any]:
    """The row of `kind` in force on a date (both ends inclusive)."""
    if kind not in LIMIT_KINDS:
        raise CalcError("invalid_input", f"limit_kind must be one of {LIMIT_KINDS}, not {kind!r}")
    for row in LIMIT_ROWS:
        start = date.fromisoformat(row["effective_from"])
        end = date.fromisoformat(row["effective_to"]) if row["effective_to"] else None
        if row["kind"] == kind and start <= on and (end is None or on <= end):
            return row
    raise CalcError("no_row_in_force", f"no {kind} limit is in force on {on.isoformat()}")


def check_limit(
    limit_kind: Any,
    used_this_month: Any,
    planned_amount: Any,
    as_of: Any = None,
    today: date | None = None,
) -> dict[str, Any]:
    """Does a planned amount fit this month's limit? docs/tools.md, check_limit."""
    used = _integer("used_this_month", used_this_month, 0, MAX_AMOUNT)
    planned = _integer("planned_amount", planned_amount, 1, MAX_AMOUNT)
    on = _date(as_of) if as_of is not None else (today or today_vn())
    row = limit_row(limit_kind, on)
    limit = row["limit"]
    return {
        "limit_kind": limit_kind,
        "as_of": on.isoformat(),
        "limit": limit,
        "remaining": max(limit - used, 0),
        "fits": used + planned <= limit,
        "legal_basis": {
            **{key: row[key] for key in LEGAL_BASIS_FIELDS},
            "quoted": row["quoted"],
        },
        "scope": row["scope"],
    }


# --- what the test sets use -------------------------------------------------------------------


def run(tool: str, args: dict[str, Any], today: date | None = None) -> dict[str, Any]:
    """The full result of a tool call, by the reference implementation."""
    if tool == "calc_installment":
        return installment(**args)
    if tool == "calc_savings_interest":
        return savings_interest(**args)
    if tool == "check_limit":
        return check_limit(**args, today=today)
    raise CalcError("invalid_input", f"unknown tool {tool!r}; expected one of {TOOLS}")


def validate_args(tool: Any, args: Any) -> list[str]:
    """Problems with a question's expected_tool and expected_args (empty: valid)."""
    if tool not in TOOLS:
        return [f"expected_tool must be one of {TOOLS}, not {tool!r}"]
    if not isinstance(args, dict):
        return ["expected_args must be an object"]
    spec = ARGS[tool]
    problems = [f"expected_args misses {name!r}" for name in spec["required"] if name not in args]
    allowed = set(spec["required"]) | set(spec["optional"])
    problems += [
        f"expected_args has an unknown argument {name!r}" for name in args if name not in allowed
    ]
    if problems:
        return problems
    try:
        run(tool, args)
    except CalcError as exc:
        problems.append(f"expected_args rejected ({exc.code}): {exc}")
    return problems


def expected_result(tool: str, args: dict[str, Any], today: date | None = None) -> dict[str, Any]:
    """What a question stores as expected_result for these arguments."""
    result = run(tool, args, today)
    out = {key: result[key] for key in RESULT_FIELDS[tool]}
    if tool == "check_limit":
        out["legal_basis"] = {key: result["legal_basis"][key] for key in LEGAL_BASIS_FIELDS}
    return out


def headline_amounts(tool: str, result: dict[str, Any]) -> list[int]:
    """The amounts a question's gold_answer must state (written as format_dong gives them):
    the first payment of a loan, the interest of a deposit, the limit and (when some is left) the
    remaining amount of a wallet limit."""
    if tool == "calc_installment":
        return [result["first_payment"]]
    if tool == "calc_savings_interest":
        return [result["interest"]]
    amounts = [result["limit"]]
    if result["remaining"]:
        amounts.append(result["remaining"])
    return amounts
