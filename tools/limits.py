"""check_limit: does a planned e-wallet amount fit a monthly limit of Điều 26, Thông tư 40/2024?

docs/tools.md is the contract. The limits are data, not code: data/tools/check_limit.yaml has one
row per limit kind and period (original text until 2025-11-04, the consolidated text amended by
Thông tư 41/2025 from 2025-11-05), each naming its document, provision, amending provision,
dates, limiting words and scope. The row of `limit_kind` in force on `as_of` (default: today in
Asia/Saigon) is used, both ends inclusive.

Outputs: limit (a legal maximum: a provider may grant less), remaining = max(limit − used, 0),
fits = used + planned ≤ limit, legal_basis and scope. One kind per call: since 2025-11-05 the text
does not say whether a listed payment also draws on the general limit, so the tool does not decide.
"""

from __future__ import annotations

from datetime import date
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

from tools.calc import MAX_AMOUNT
from tools.errors import ToolError, iso_day, today_vn, whole_number

ROOT = Path(__file__).resolve().parents[1]
TABLE_PATH = ROOT / "data" / "tools" / "check_limit.yaml"
LIMIT_KINDS = ("general", "listed_payments")
ROW_FIELDS = (
    "kind",
    "effective_from",
    "effective_to",
    "limit",
    "document",
    "provision",
    "amended_by",
    "quoted",
    "scope",
)
LEGAL_BASIS_FIELDS = ("document", "provision", "amended_by", "effective_from", "effective_to")


def _iso(value: Any) -> str | None:
    if value is None:
        return None
    return value.isoformat() if isinstance(value, date) else str(value)


@lru_cache(maxsize=4)
def load_table(path: Path = TABLE_PATH) -> tuple[dict[str, Any], ...]:
    """The rows of the limit table, checked: every field present, a known kind, ISO dates."""
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    rows = data.get("rows") if isinstance(data, dict) else None
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"{path}: expected a mapping with a non-empty 'rows' list")
    out = []
    for i, row in enumerate(rows):
        missing = [f for f in ROW_FIELDS if f not in row]
        if missing:
            raise ValueError(f"{path}: row {i} misses {missing}")
        if row["kind"] not in LIMIT_KINDS:
            raise ValueError(f"{path}: row {i} has an unknown kind {row['kind']!r}")
        clean = {f: row[f] for f in ROW_FIELDS}
        clean["effective_from"] = _iso(row["effective_from"])
        clean["effective_to"] = _iso(row["effective_to"])
        date.fromisoformat(clean["effective_from"])
        if clean["effective_to"] is not None:
            date.fromisoformat(clean["effective_to"])
        out.append(clean)
    return tuple(out)


def row_in_force(kind: Any, on: date, table: tuple[dict[str, Any], ...] | None = None) -> dict:
    """The row of `kind` in force on a date."""
    if kind not in LIMIT_KINDS:
        raise ToolError(
            "invalid_input",
            f"Tham số limit_kind phải là general hoặc listed_payments, không phải {kind!r}.",
        )
    for row in table if table is not None else load_table():
        start = date.fromisoformat(row["effective_from"])
        end = date.fromisoformat(row["effective_to"]) if row["effective_to"] else None
        if row["kind"] == kind and start <= on and (end is None or on <= end):
            return row
    raise ToolError(
        "no_row_in_force",
        f"Không có hạn mức nào đang có hiệu lực vào ngày {on.strftime('%d/%m/%Y')} (Thông tư"
        " 40/2024/TT-NHNN áp dụng từ 17/07/2024).",
    )


def check_limit(
    limit_kind: Any,
    used_this_month: Any,
    planned_amount: Any,
    as_of: Any = None,
    *,
    today: date | None = None,
    table: tuple[dict[str, Any], ...] | None = None,
) -> dict[str, Any]:
    """Whether a planned amount fits this month's limit (docs/tools.md, check_limit)."""
    used = whole_number("used_this_month", used_this_month, 0, MAX_AMOUNT)
    planned = whole_number("planned_amount", planned_amount, 1, MAX_AMOUNT)
    on = iso_day("as_of", as_of) if as_of is not None else (today or today_vn())
    row = row_in_force(limit_kind, on, table)
    limit = int(row["limit"])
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
