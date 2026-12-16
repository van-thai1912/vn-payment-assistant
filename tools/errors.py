"""The tools' error type and argument checks (docs/tools.md, "Conventions shared by all tools").

A tool raises ToolError(code, message); tools.run_tool turns it into
{"ok": false, "error": code, "message": message}. Every tool uses the code invalid_input for an
argument that is missing, of the wrong type or out of range; the other codes are listed per tool.
Messages are one Vietnamese sentence for the user.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation
from typing import Any

VN_TZ = timezone(timedelta(hours=7))  # "today" is the date in Asia/Saigon


class ToolError(ValueError):
    """A call the tool contract rejects; `code` is the contract's error code."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


def today_vn() -> date:
    return datetime.now(VN_TZ).date()


def dong(amount: int) -> str:
    """1234567 -> '1.234.567' (Vietnamese thousands separators)."""
    return f"{amount:,}".replace(",", ".")


def whole_number(name: str, value: Any, low: int, high: int) -> int:
    """An integer argument in [low, high]; a bool or a float (even 12.0) is refused."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ToolError(
            "invalid_input", f"Tham số {name} phải là một số nguyên, không phải {value!r}."
        )
    if not low <= value <= high:
        raise ToolError(
            "invalid_input", f"Tham số {name} phải nằm trong khoảng {dong(low)} đến {dong(high)}."
        )
    return value


def percent_per_year(value: Any, name: str = "annual_rate_percent") -> Decimal:
    """A rate in percent per year, read from its text (Decimal(str(value))), from 0 to 100."""
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ToolError("invalid_input", f"Tham số {name} phải là một số, không phải {value!r}.")
    try:
        rate = Decimal(str(value))
    except InvalidOperation as exc:
        raise ToolError("invalid_input", f"Tham số {name} không đọc được: {value!r}.") from exc
    if not rate.is_finite() or not Decimal(0) <= rate <= Decimal(100):
        raise ToolError("invalid_input", f"Tham số {name} phải từ 0 đến 100 (%/năm).")
    return rate


def iso_day(name: str, value: Any) -> date:
    if not isinstance(value, str):
        raise ToolError("invalid_input", f"Tham số {name} phải là ngày dạng YYYY-MM-DD.")
    try:
        return date.fromisoformat(value)
    except ValueError as exc:
        raise ToolError("invalid_input", f"Tham số {name} phải là ngày dạng YYYY-MM-DD.") from exc


def rate_text(rate: Decimal) -> str:
    """'12', '10.5': the rate as written, without trailing zeros or an exponent."""
    return format(rate.normalize(), "f")
