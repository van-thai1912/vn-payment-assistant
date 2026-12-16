"""Call one tool from the command line and print its JSON result.

Usage:
    uv run python -m tools calc_installment '{"principal": 15000000, "annual_rate_percent": 20,
        "months": 6, "method": "equal_payment"}'
    uv run python -m tools --list
"""

from __future__ import annotations

import argparse
import json
import sys

from tools import TOOL_NAMES, TOOL_SPECS, run_tool


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Call one phase-2 tool (docs/tools.md)")
    parser.add_argument("name", nargs="?", choices=TOOL_NAMES)
    parser.add_argument("args", nargs="?", default="{}", help="the arguments as a JSON object")
    parser.add_argument("--list", action="store_true", help="print the tool specs")
    options = parser.parse_args(argv)
    if options.list or options.name is None:
        print(json.dumps(TOOL_SPECS, ensure_ascii=False, indent=2))
        return 0
    try:
        args = json.loads(options.args)
    except json.JSONDecodeError as exc:
        print(f"the arguments are not JSON: {exc}", file=sys.stderr)
        return 2
    result = run_tool(options.name, args)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
