"""Token usage and cost of every LLM call: prices, a LangChain callback recorder and the ledger.

- PRICES: USD per million tokens from Anthropic's pricing page (PRICES_SOURCE, checked on
  PRICES_CHECKED). Claude Haiku 5.5 has a second rate card for prompts over 100,000 tokens; the
  prompt length counts every input token, cache reads and writes included.
- call_cost(): the cost of one call. LangChain's usage_metadata counts cache reads and writes inside
  input_tokens, so the uncached part is input_tokens minus both.
- UsageRecorder: a LangChain callback handler. Every chat-model run it sees becomes a CallRecord:
  stage, role, provider, model, tokens, cost, latency and stop reason. A failed attempt (one try of
  a retried call) is kept with its status code (429, 529, ...) and costs nothing. A child recorder
  (one per answered question) forwards its records to its parent; only the root writes the ledger.
- The ledger, data/processed/usage.jsonl (git-ignored), gets one JSON line per record, tagged with
  the run id. No prompt or answer text and no key go in it.

Usage:
    uv run python -m generation.usage            # spend so far against the $14 budget
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any
from uuid import UUID

import numpy as np
from langchain_core.callbacks import BaseCallbackHandler

from retrieval.runtime import ROOT, now_vn, stamp

LEDGER_PATH = ROOT / "data" / "processed" / "usage.jsonl"
BUDGET_USD = 14.0
PRICES_SOURCE = "https://platform.claude.com/docs/en/about-claude/pricing"
PRICES_CHECKED = "2026-12-12"


@dataclass(frozen=True)
class RateCard:
    """USD per million tokens."""

    input: float
    output: float
    cache_write_5m: float
    cache_write_1h: float
    cache_read: float


@dataclass(frozen=True)
class ModelPrice:
    standard: RateCard
    long_prompt_tokens: int | None = None  # prompts over this many input tokens pay `long`
    long: RateCard | None = None


PRICES: dict[str, ModelPrice] = {
    "claude-haiku-5-5": ModelPrice(
        standard=RateCard(
            input=0.10, output=0.50, cache_write_5m=0.125, cache_write_1h=0.20, cache_read=0.01
        ),
        long_prompt_tokens=100_000,
        long=RateCard(
            input=0.50, output=2.50, cache_write_5m=0.625, cache_write_1h=1.00, cache_read=0.05
        ),
    ),
    "claude-sonnet-5-5": ModelPrice(
        standard=RateCard(
            input=2.00, output=10.00, cache_write_5m=2.50, cache_write_1h=4.00, cache_read=0.10
        ),
    ),
}


def call_cost(
    model: str | None,
    input_tokens: int,
    output_tokens: int,
    cache_read: int = 0,
    cache_write_5m: int = 0,
    cache_write_1h: int = 0,
) -> float | None:
    """USD for one call; None when the model has no price (an openai_compat model, say).
    input_tokens is the whole prompt, cache reads and writes included (LangChain's count)."""
    price = PRICES.get(model or "")
    if price is None:
        return None
    card = price.standard
    if price.long_prompt_tokens is not None and input_tokens > price.long_prompt_tokens:
        card = price.long or card
    uncached = max(0, input_tokens - cache_read - cache_write_5m - cache_write_1h)
    usd = (
        uncached * card.input
        + output_tokens * card.output
        + cache_read * card.cache_read
        + cache_write_5m * card.cache_write_5m
        + cache_write_1h * card.cache_write_1h
    ) / 1_000_000
    return round(usd, 8)


@dataclass
class CallRecord:
    ts: str
    run: str
    stage: str
    role: str
    provider: str | None
    model: str | None
    status: str  # "ok" or "error"
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read: int = 0
    cache_write: int = 0
    cost_usd: float | None = 0.0
    latency_ms: float = 0.0
    stop_reason: str | None = None
    status_code: int | None = None
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {k: v for k, v in asdict(self).items() if v is not None or k == "cost_usd"}


def _int(value: Any) -> int:
    try:
        return int(value or 0)
    except (TypeError, ValueError):
        return 0


def _first_message(response: Any) -> Any:
    generations = getattr(response, "generations", None) or []
    if generations and generations[0]:
        return getattr(generations[0][0], "message", None)
    return None


class UsageRecorder(BaseCallbackHandler):
    """Collects a CallRecord for every chat-model run it is attached to (via config callbacks)."""

    raise_error = False

    def __init__(
        self,
        run: str,
        ledger_path: Path | None = LEDGER_PATH,
        parent: UsageRecorder | None = None,
        on_rate_limit: Callable[[], None] | None = None,
    ) -> None:
        super().__init__()
        self.run = run
        self.ledger_path = ledger_path
        self.parent = parent
        self.on_rate_limit = on_rate_limit
        self.calls: list[CallRecord] = []
        self._starts: dict[UUID, tuple[float, dict[str, Any]]] = {}
        self._lock = threading.Lock()

    def child(self) -> UsageRecorder:
        """A recorder for one unit of work (a question) whose records also reach this one."""
        return UsageRecorder(self.run, ledger_path=None, parent=self)

    # --- callbacks ----------------------------------------------------------------------------

    def on_chat_model_start(
        self,
        serialized: dict[str, Any],
        messages: list[list[Any]],
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        meta = metadata or {}
        info = {
            "stage": str(meta.get("stage", "?")),
            "role": str(meta.get("role", "?")),
            "model": meta.get("ls_model_name"),
            "provider": meta.get("ls_provider"),
        }
        with self._lock:
            self._starts[run_id] = (time.perf_counter(), info)

    def _pop_start(self, run_id: UUID) -> tuple[float, dict[str, Any]]:
        with self._lock:
            start = self._starts.pop(run_id, None)
        if start is None:
            return time.perf_counter(), {"stage": "?", "role": "?", "model": None, "provider": None}
        return start

    def on_llm_end(self, response: Any, *, run_id: UUID, **kwargs: Any) -> None:
        started, info = self._pop_start(run_id)
        message = _first_message(response)
        usage = (getattr(message, "usage_metadata", None) or {}) if message is not None else {}
        details = usage.get("input_token_details") or {}
        meta = (getattr(message, "response_metadata", None) or {}) if message is not None else {}
        model = meta.get("model_name") or meta.get("model") or info["model"]
        input_tokens = _int(usage.get("input_tokens"))
        output_tokens = _int(usage.get("output_tokens"))
        cache_read = _int(details.get("cache_read"))
        write_5m = _int(details.get("ephemeral_5m_input_tokens")) + _int(
            details.get("cache_creation")
        )
        write_1h = _int(details.get("ephemeral_1h_input_tokens"))
        record = CallRecord(
            ts=now_vn().isoformat(timespec="seconds"),
            run=self.run,
            stage=info["stage"],
            role=info["role"],
            provider=info["provider"],
            model=model,
            status="ok",
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cache_read=cache_read,
            cache_write=write_5m + write_1h,
            cost_usd=call_cost(model, input_tokens, output_tokens, cache_read, write_5m, write_1h),
            latency_ms=round((time.perf_counter() - started) * 1000.0, 1),
            stop_reason=meta.get("stop_reason"),
        )
        self.add(record)

    def on_llm_error(self, error: BaseException, *, run_id: UUID, **kwargs: Any) -> None:
        started, info = self._pop_start(run_id)
        status = getattr(error, "status_code", None)
        record = CallRecord(
            ts=now_vn().isoformat(timespec="seconds"),
            run=self.run,
            stage=info["stage"],
            role=info["role"],
            provider=info["provider"],
            model=info["model"],
            status="error",
            cost_usd=0.0,
            latency_ms=round((time.perf_counter() - started) * 1000.0, 1),
            status_code=int(status) if isinstance(status, int) else None,
            error=type(error).__name__,
        )
        self.add(record)

    # --- records ------------------------------------------------------------------------------

    def add(self, record: CallRecord) -> None:
        with self._lock:
            self.calls.append(record)
        if self.parent is not None:
            self.parent.add(record)
            return
        if self.ledger_path is not None:
            append_ledger(record, self.ledger_path)
        if record.status_code == 429 and self.on_rate_limit is not None:
            self.on_rate_limit()

    def records(self) -> list[CallRecord]:
        with self._lock:
            return list(self.calls)

    @property
    def cost_usd(self) -> float:
        return round(sum(r.cost_usd or 0.0 for r in self.records()), 8)

    def summary(self) -> dict[str, Any]:
        return summarize(self.records())


def summarize(records: Iterable[CallRecord]) -> dict[str, Any]:
    """Totals of a list of records: calls, failed attempts, tokens, cost, by stage and model."""
    records = list(records)
    ok = [r for r in records if r.status == "ok"]
    out: dict[str, Any] = {
        "calls": len(ok),
        "failed_attempts": len(records) - len(ok),
        "input_tokens": sum(r.input_tokens for r in ok),
        "output_tokens": sum(r.output_tokens for r in ok),
        "cache_read": sum(r.cache_read for r in ok),
        "cache_write": sum(r.cache_write for r in ok),
        "cost_usd": round(sum(r.cost_usd or 0.0 for r in ok), 6),
        "unpriced_calls": sum(1 for r in ok if r.cost_usd is None),
        "status_codes": {},
        "by_stage": {},
        "by_model": {},
    }
    for r in records:
        if r.status_code is not None:
            key = str(r.status_code)
            out["status_codes"][key] = out["status_codes"].get(key, 0) + 1
    for key, attr in (("by_stage", "stage"), ("by_model", "model")):
        for r in ok:
            name = str(getattr(r, attr))
            row = out[key].setdefault(
                name, {"calls": 0, "input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0}
            )
            row["calls"] += 1
            row["input_tokens"] += r.input_tokens
            row["output_tokens"] += r.output_tokens
            row["cost_usd"] = round(row["cost_usd"] + (r.cost_usd or 0.0), 6)
    latencies = [r.latency_ms for r in ok]
    if latencies:
        out["latency_ms"] = {
            "p50": round(float(np.percentile(latencies, 50)), 1),
            "p95": round(float(np.percentile(latencies, 95)), 1),
        }
    return out


# --- ledger -----------------------------------------------------------------------------------

_LEDGER_LOCK = threading.Lock()


def append_ledger(record: CallRecord, path: Path = LEDGER_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record.to_dict(), ensure_ascii=False)
    with _LEDGER_LOCK, path.open("a", encoding="utf-8", newline="\n") as fh:
        fh.write(line + "\n")


def read_ledger(path: Path = LEDGER_PATH) -> list[CallRecord]:
    if not path.exists():
        return []
    names = set(CallRecord.__dataclass_fields__)
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            out.append(CallRecord(**{k: v for k, v in row.items() if k in names}))
    return out


def run_id(script: str) -> str:
    """'answer_eval-20261212-223000': the tag of one run in the ledger."""
    return f"{script}-{stamp()}"


@dataclass
class _Group:
    calls: int = 0
    failed: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost: float = 0.0


def ledger_report(records: list[CallRecord], budget: float = BUDGET_USD) -> str:
    """The spend so far, by run, model, role and day, against the budget."""
    ok = [r for r in records if r.status == "ok"]
    total = sum(r.cost_usd or 0.0 for r in ok)
    lines = [
        f"spent ${total:.4f} of the ${budget:.2f} budget (${budget - total:.4f} left)",
        f"{len(ok)} calls, {len(records) - len(ok)} failed attempts,"
        f" {sum(r.input_tokens for r in ok):,} input and {sum(r.output_tokens for r in ok):,}"
        " output tokens",
    ]
    unpriced = sum(1 for r in ok if r.cost_usd is None)
    if unpriced:
        lines.append(f"{unpriced} calls to models without a price are counted as $0")
    for title, key in (
        ("by run", lambda r: r.run),
        ("by model", lambda r: r.model or "?"),
        ("by role", lambda r: r.role),
        ("by day", lambda r: r.ts[:10]),
    ):
        groups: dict[str, _Group] = {}
        for r in records:
            g = groups.setdefault(key(r), _Group())
            if r.status == "ok":
                g.calls += 1
                g.input_tokens += r.input_tokens
                g.output_tokens += r.output_tokens
                g.cost += r.cost_usd or 0.0
            else:
                g.failed += 1
        lines += ["", title]
        for name, g in groups.items():
            failed = f", {g.failed} failed" if g.failed else ""
            lines.append(
                f"  {name:<36} {g.calls:>5} calls{failed}  in {g.input_tokens:>10,}"
                f"  out {g.output_tokens:>9,}  ${g.cost:.4f}"
            )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="LLM spend so far, from the usage ledger")
    parser.add_argument("--ledger", type=Path, default=LEDGER_PATH)
    parser.add_argument("--budget", type=float, default=BUDGET_USD)
    args = parser.parse_args(argv)
    records = read_ledger(args.ledger)
    if not records:
        print(f"no calls recorded yet in {args.ledger}; budget ${args.budget:.2f}")
        return 0
    print(ledger_report(records, args.budget))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
