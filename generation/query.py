"""Query step: restore diacritics, expand abbreviations, and choose the retrieval mode.

One structured call (role "query") returns QueryOutput{query, mode}:
- query: the question with diacritics restored and common abbreviations expanded, otherwise
  unchanged;
- mode: "current", or "all" only for questions about what applied before a change, or that compare
  before and after.

The agent's understand step (understand_query, prompt q3, Task 9) is the same single call with two
more fields, UnderstandOutput{query, mode, route, tool}:
- route: "documents", "calculation" (a tool computes the answer) or "out_of_scope";
- tool: the calculator a calculation needs (calc_installment, calc_savings_interest, check_limit),
  "none" otherwise. A calculation without a tool is read as documents, and a tool on another route
  is dropped, so the two fields always agree.

Today's date (Asia/Saigon) goes in the prompt. On any failure (an API error, a refusal, a parse
error, an empty query, or one over 3× the question's length) the step falls back to the raw
question and "current" (and, for the agent, route documents: a failure never refuses a question).
Successful results are cached in sqlite (data/processed/query_cache.sqlite, git-ignored) by
question text, model and prompt version, so reruns cost nothing for this step; the date is not
part of the key. Understand rows also store the route and the tool. The demo opens the cache
read-only: it uses the cached results but stores no new question text.
"""

from __future__ import annotations

import hashlib
import sqlite3
import threading
import time
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from generation.llm import RequestLimiter, structured_call
from generation.prompts import (
    QUERY_PROMPT_VERSION,
    UNDERSTAND_PROMPT_VERSION,
    query_messages,
    understand_messages,
)
from retrieval.runtime import ROOT, now_vn
from retrieval.text_norm import nfc

QUERY_CACHE_PATH = ROOT / "data" / "processed" / "query_cache.sqlite"
MAX_GROWTH = 3  # a rewrite longer than 3× the question (+50 characters) is rejected
ROUTES = ("documents", "calculation", "out_of_scope")
ROUTE_TOOLS = ("calc_installment", "calc_savings_interest", "check_limit")


class QueryOutput(BaseModel):
    query: str = Field(
        description="The question with diacritics restored and abbreviations expanded, otherwise"
        " unchanged"
    )
    mode: Literal["current", "all"] = Field(
        description='"all" only for before/after questions, otherwise "current"'
    )


class UnderstandOutput(QueryOutput):
    route: Literal["documents", "calculation", "out_of_scope"] = Field(
        description='"calculation" when a tool must compute the answer, "out_of_scope" only when'
        ' clearly outside the documents, otherwise "documents"'
    )
    tool: Literal["calc_installment", "calc_savings_interest", "check_limit", "none"] = Field(
        description='The calculator a calculation needs; "none" for the other routes'
    )


@dataclass
class QueryResult:
    question: str
    query: str
    mode: str
    source: str  # "llm", "cache" or "fallback"
    error: str | None = None
    latency_ms: float = 0.0
    model: str | None = None
    prompt_version: str = QUERY_PROMPT_VERSION
    route: str | None = None  # understand step only: documents, calculation or out_of_scope
    tool: str | None = None  # understand step only: the calculator of a calculation
    route_raw: dict[str, str] | None = None  # what the model said, before agreement

    @property
    def cached(self) -> bool:
        return self.source == "cache"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def model_name(chat: Any) -> str:
    return str(getattr(chat, "model", None) or getattr(chat, "model_name", None) or "unknown")


class QueryCache:
    """Query-step results by (NFC question text, model, prompt version).

    read_only=True reads an existing cache and never writes to it: a missing file means no cache
    (no file is created), and put() does nothing, so no question text is stored."""

    def __init__(self, path: Path = QUERY_CACHE_PATH, read_only: bool = False) -> None:
        self.path = Path(path)
        self.read_only = read_only
        self._lock = threading.Lock()
        self._conn: sqlite3.Connection | None = None
        if read_only:
            if self.path.exists():
                uri = f"{self.path.resolve().as_uri()}?mode=ro"
                self._conn = sqlite3.connect(uri, uri=True, check_same_thread=False)
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.path), check_same_thread=False)
        self._conn.execute(
            "CREATE TABLE IF NOT EXISTS query_cache ("
            " key TEXT PRIMARY KEY, question TEXT NOT NULL, model TEXT NOT NULL,"
            " prompt_version TEXT NOT NULL, query TEXT NOT NULL, mode TEXT NOT NULL,"
            " created_at TEXT NOT NULL)"
        )
        # Task 9: the understand step also stores its route and tool; older files get the
        # two columns, empty for their q1 rows.
        columns = {row[1] for row in self._conn.execute("PRAGMA table_info(query_cache)")}
        for column in ("route", "tool"):
            if column not in columns:
                self._conn.execute(f"ALTER TABLE query_cache ADD COLUMN {column} TEXT")
        self._conn.commit()

    @staticmethod
    def key(question: str, model: str, prompt_version: str) -> str:
        text = f"{nfc(question).strip()}\x1f{model}\x1f{prompt_version}"
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    def get(self, question: str, model: str, prompt_version: str) -> tuple[str, str] | None:
        if self._conn is None:
            return None
        try:
            with self._lock:
                row = self._conn.execute(
                    "SELECT query, mode FROM query_cache WHERE key = ?",
                    [self.key(question, model, prompt_version)],
                ).fetchone()
        except sqlite3.OperationalError:  # a read-only cache file without the table
            if not self.read_only:
                raise
            return None
        return (row[0], row[1]) if row else None

    def get_understanding(
        self, question: str, model: str, prompt_version: str
    ) -> tuple[str, str, str, str] | None:
        """(query, mode, route, tool) of an understand row; None for a miss or a row without one."""
        if self._conn is None:
            return None
        try:
            with self._lock:
                row = self._conn.execute(
                    "SELECT query, mode, route, tool FROM query_cache WHERE key = ?",
                    [self.key(question, model, prompt_version)],
                ).fetchone()
        except sqlite3.OperationalError:  # a read-only file without the table or the columns
            if not self.read_only:
                raise
            return None
        if row is None or row[2] is None:
            return None
        return row[0], row[1], row[2], row[3]

    def put(
        self,
        question: str,
        model: str,
        prompt_version: str,
        query: str,
        mode: str,
        route: str | None = None,
        tool: str | None = None,
    ) -> None:
        if self.read_only or self._conn is None:
            return
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO query_cache (key, question, model, prompt_version, query,"
                " mode, created_at, route, tool) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [
                    self.key(question, model, prompt_version),
                    nfc(question).strip(),
                    model,
                    prompt_version,
                    query,
                    mode,
                    now_vn().isoformat(timespec="seconds"),
                    route,
                    tool,
                ],
            )
            self._conn.commit()

    def count(self) -> int:
        if self._conn is None:
            return 0
        with self._lock:
            return self._conn.execute("SELECT COUNT(*) FROM query_cache").fetchone()[0]

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()


def check_rewrite(question: str, output: QueryOutput) -> str | None:
    """Why a rewrite is rejected, or None when it is usable."""
    query = output.query.strip()
    if not query:
        return "empty query"
    if len(query) > MAX_GROWTH * len(question.strip()) + 50:
        return f"query is {len(query)} characters for a {len(question.strip())}-character question"
    return None


def rewrite_query(
    question: str,
    chat: Any,
    *,
    cache: QueryCache | None = None,
    recorder: Any = None,
    today: date | None = None,
    limiter: RequestLimiter | None = None,
    **call_options: Any,
) -> QueryResult:
    """The query step for one question. Never raises: failures fall back to the raw question."""
    question = nfc(question).strip()
    model = model_name(chat)
    started = time.perf_counter()
    if cache is not None:
        hit = cache.get(question, model, QUERY_PROMPT_VERSION)
        if hit is not None:
            ms = round((time.perf_counter() - started) * 1000.0, 1)
            return QueryResult(question, hit[0], hit[1], "cache", latency_ms=ms, model=model)
    result = structured_call(
        chat,
        QueryOutput,
        query_messages(question, today or now_vn().date()),
        recorder=recorder,
        stage="query",
        role="query",
        limiter=limiter,
        **call_options,
    )
    error = result.error
    output = result.parsed if isinstance(result.parsed, QueryOutput) else None
    if output is not None and error is None:
        error = check_rewrite(question, output)
    if output is None or error is not None:
        return QueryResult(
            question,
            question,
            "current",
            "fallback",
            error=error or "no output",
            latency_ms=result.latency_ms,
            model=model,
        )
    query = nfc(output.query).strip()
    if cache is not None:
        cache.put(question, model, QUERY_PROMPT_VERSION, query, output.mode)
    return QueryResult(
        question, query, output.mode, "llm", latency_ms=result.latency_ms, model=model
    )


def agree(route: str, tool: str | None) -> tuple[str, str | None]:
    """Make the route and the tool consistent: a calculation names a calculator (else it is read
    as documents), and the other routes name none."""
    if route == "calculation" and tool in ROUTE_TOOLS:
        return route, tool
    if route == "out_of_scope":
        return route, None
    return "documents", None


def understand_query(
    question: str,
    chat: Any,
    *,
    cache: QueryCache | None = None,
    recorder: Any = None,
    today: date | None = None,
    limiter: RequestLimiter | None = None,
    **call_options: Any,
) -> QueryResult:
    """The agent's understand step (q3): the query step plus the route and the tool. Never raises:
    a failure falls back to the raw question, "current" and the documents route."""
    question = nfc(question).strip()
    model = model_name(chat)
    version = UNDERSTAND_PROMPT_VERSION
    started = time.perf_counter()
    if cache is not None:
        hit = cache.get_understanding(question, model, version)
        if hit is not None:
            ms = round((time.perf_counter() - started) * 1000.0, 1)
            route, tool = agree(hit[2], hit[3])
            return QueryResult(question, hit[0], hit[1], "cache", latency_ms=ms, model=model,
                               prompt_version=version, route=route, tool=tool,
                               route_raw={"route": hit[2], "tool": hit[3]})  # fmt: skip
    result = structured_call(
        chat,
        UnderstandOutput,
        understand_messages(question, today or now_vn().date()),
        recorder=recorder,
        stage="query",
        role="query",
        limiter=limiter,
        **call_options,
    )
    error = result.error
    output = result.parsed if isinstance(result.parsed, UnderstandOutput) else None
    if output is not None and error is None:
        error = check_rewrite(question, output)
    if output is None or error is not None:
        return QueryResult(question, question, "current", "fallback", error=error or "no output",
                           latency_ms=result.latency_ms, model=model, prompt_version=version,
                           route="documents", tool=None)  # fmt: skip
    query = nfc(output.query).strip()
    route, tool = agree(output.route, output.tool)
    if cache is not None:
        cache.put(question, model, version, query, output.mode, output.route, output.tool)
    return QueryResult(
        question,
        query,
        output.mode,
        "llm",
        latency_ms=result.latency_ms,
        model=model,
        prompt_version=version,
        route=route,
        tool=tool,
        route_raw={"route": output.route, "tool": output.tool},
    )
