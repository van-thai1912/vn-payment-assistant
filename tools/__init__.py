"""The phase-2 tools: pure functions with JSON inputs and outputs (contracts in docs/tools.md).

- calc_installment, calc_savings_interest (tools/calc.py), check_limit (tools/limits.py, table in
  data/tools/check_limit.yaml) and get_article (tools/articles.py).
- TOOL_SPECS: each tool's name, description and JSON input schema, in the Anthropic tool format.
  The agent binds the three calculators (CALC_TOOLS); Task 10's MCP server serves all four.
- run_tool(name, args): {"ok": true, ...result} or {"ok": false, "error": code, "message": one
  Vietnamese sentence}. It never raises, and refuses unknown or missing arguments with
  invalid_input before calling the tool.

Command line: uv run python -m tools <name> '<json args>' (or --list).
"""

from __future__ import annotations

from datetime import date
from typing import Any

from tools.calc import calc_installment, calc_savings_interest
from tools.errors import ToolError
from tools.limits import check_limit

TOOL_NAMES = ("calc_installment", "calc_savings_interest", "check_limit", "get_article")
CALC_TOOLS = ("calc_installment", "calc_savings_interest", "check_limit")

_AMOUNT = "integer"
TOOL_SPECS: list[dict[str, Any]] = [
    {
        "name": "calc_installment",
        "description": (
            "Tính lịch trả góp hằng tháng của một khoản vay: số tiền kỳ đầu, kỳ cuối, tổng tiền"
            " lãi và tổng phải trả. Quy ước: lãi suất tháng = lãi suất năm / 12, lãi trả hằng"
            " tháng, không có phí. Chỉ gọi khi câu hỏi nêu đủ số tiền vay, lãi suất và số tháng."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "principal": {
                    "type": _AMOUNT,
                    "description": "Số tiền vay, đồng (100.000 đến 100 tỷ). 15 triệu → 15000000.",
                },
                "annual_rate_percent": {
                    "type": "number",
                    "description": "Lãi suất %/năm. Lãi theo tháng thì nhân 12: 1,5%/tháng → 18.",
                },
                "months": {
                    "type": "integer",
                    "description": "Số tháng (số kỳ) trả góp, 1 đến 360: nửa năm → 6, 3 năm → 36.",
                },
                "method": {
                    "type": "string",
                    "enum": ["equal_payment", "declining_balance", "flat_rate"],
                    "description": (
                        "equal_payment: mỗi tháng trả một khoản bằng nhau, lãi tính trên dư nợ"
                        " còn lại. declining_balance: gốc chia đều mỗi tháng, lãi tính trên dư nợ"
                        " giảm dần (số tiền trả giảm dần). flat_rate: lãi phẳng, lãi tính trên số"
                        " tiền vay ban đầu. Câu hỏi không nói cách tính thì dùng equal_payment."
                    ),
                },
            },
            "required": ["principal", "annual_rate_percent", "months", "method"],
        },
    },
    {
        "name": "calc_savings_interest",
        "description": (
            "Tính tiền lãi đơn của khoản tiền gửi có kỳ hạn, trả một lần khi đáo hạn: kỳ hạn"
            " theo tháng thì lãi = tiền gửi × lãi suất × số tháng / 12, theo ngày thì × số ngày /"
            " 365. Truyền đúng một trong hai tham số months hoặc days."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "deposit": {"type": _AMOUNT, "description": "Số tiền gửi, đồng."},
                "annual_rate_percent": {"type": "number", "description": "Lãi suất %/năm."},
                "months": {
                    "type": "integer",
                    "description": "Kỳ hạn tính theo tháng, 1 đến 120 (bỏ trống nếu theo ngày).",
                },
                "days": {
                    "type": "integer",
                    "description": "Kỳ hạn tính theo ngày, 1 đến 3650 (bỏ trống nếu theo tháng):"
                    " 2 tuần → 14.",
                },
            },
            "required": ["deposit", "annual_rate_percent"],
        },
    },
    {
        "name": "check_limit",
        "description": (
            "Kiểm tra một khoản sắp chuyển hoặc thanh toán qua ví điện tử cá nhân có vượt hạn mức"
            " tháng theo Điều 26 Thông tư 40/2024/TT-NHNN không. Hạn mức tính chung cho mọi ví cá"
            " nhân của một khách hàng tại một tổ chức cung ứng ví; ví ở tổ chức khác có hạn mức"
            " riêng. Mỗi lần gọi kiểm tra một loại hạn mức."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "limit_kind": {
                    "type": "string",
                    "enum": ["general", "listed_payments"],
                    "description": (
                        "general: chuyển tiền và thanh toán thông thường (hạn mức chung)."
                        " listed_payments: các khoản thanh toán được liệt kê riêng: dịch vụ công"
                        " trực tuyến, điện, nước, viễn thông, phí giao thông đường bộ, học phí,"
                        " viện phí, bảo hiểm, trả nợ và lãi cho tổ chức tín dụng."
                    ),
                },
                "used_this_month": {
                    "type": _AMOUNT,
                    "description": (
                        "Số tiền đã dùng trong tháng cho đúng loại hạn mức này, chỉ cộng các ví ở"
                        " cùng tổ chức cung ứng ví với khoản sắp chi, đồng."
                    ),
                },
                "planned_amount": {
                    "type": _AMOUNT,
                    "description": "Số tiền sắp chuyển hoặc thanh toán, đồng.",
                },
                "as_of": {
                    "type": "string",
                    "description": (
                        "Ngày YYYY-MM-DD, chỉ điền khi câu hỏi nêu một ngày khác hôm nay; bỏ trống"
                        " là hôm nay."
                    ),
                },
            },
            "required": ["limit_kind", "used_this_month", "planned_amount"],
        },
    },
    {
        "name": "get_article",
        "description": (
            "Lấy nguyên văn, tình trạng hiệu lực và ngày áp dụng của một điều hoặc một khoản"
            " trong kho văn bản pháp luật."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "document": {
                    "type": "string",
                    "description": (
                        "Số hiệu văn bản (40/2024/TT-NHNN, 41/2025/TT-NHNN, 50/2024/TT-NHNN,"
                        " 52/2024/NĐ-CP, 91/2025/QH15) hoặc mã văn bản trong kho."
                    ),
                },
                "article": {"type": "string", "description": 'Số điều, ví dụ "26".'},
                "clause": {
                    "type": ["string", "null"],
                    "description": 'Số khoản, ví dụ "1"; bỏ trống để lấy cả điều.',
                },
                "version": {
                    "type": "string",
                    "enum": ["current", "original"],
                    "description": "current: quy định hiện hành (mặc định); original: bản gốc.",
                },
            },
            "required": ["document", "article"],
        },
    },
]
SPECS_BY_NAME = {spec["name"]: spec for spec in TOOL_SPECS}


def tool_specs(names: tuple[str, ...] = TOOL_NAMES) -> list[dict[str, Any]]:
    return [SPECS_BY_NAME[name] for name in names]


def _error(code: str, message: str) -> dict[str, Any]:
    return {"ok": False, "error": code, "message": message}


def run_tool(
    name: str,
    args: Any,
    *,
    today: date | None = None,
    store: Any = None,
) -> dict[str, Any]:
    """Call a tool by name with JSON arguments. `today` (check_limit, get_article) defaults to the
    date in Asia/Saigon; `store` is get_article's ArticleStore (default: data/processed)."""
    spec = SPECS_BY_NAME.get(name)
    if spec is None:
        return _error("unknown_tool", f"Không có công cụ {name!r}.")
    if not isinstance(args, dict):
        return _error("invalid_input", "Tham số của công cụ phải là một đối tượng JSON.")
    schema = spec["input_schema"]
    unknown = sorted(set(args) - set(schema["properties"]))
    if unknown:
        return _error("invalid_input", f"Tham số không hợp lệ: {', '.join(unknown)}.")
    missing = [key for key in schema["required"] if key not in args]
    if missing:
        return _error("invalid_input", f"Thiếu tham số: {', '.join(missing)}.")
    try:
        if name == "calc_installment":
            result = calc_installment(**args)
        elif name == "calc_savings_interest":
            result = calc_savings_interest(**args)
        elif name == "check_limit":
            result = check_limit(**args, today=today)
        else:
            from tools.articles import get_article

            result = get_article(**args, store=store, today=today)
    except ToolError as exc:
        return _error(exc.code, exc.message)
    except Exception as exc:  # a tool must answer, never raise
        return _error("internal_error", f"Công cụ gặp lỗi: {type(exc).__name__}.")
    return {"ok": True, **result}
