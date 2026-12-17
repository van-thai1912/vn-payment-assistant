"""The MCP server (Task 10): the phase-2 tools, document search and the agent, over stdio with the
official MCP Python SDK (its low-level Server, so the tools keep their own JSON schemas).

Tools:
- calc_installment, calc_savings_interest, check_limit, get_article: tools.run_tool with the
  names, descriptions and input schemas of tools.TOOL_SPECS, unchanged. The SDK checks the input
  against the schema first; run_tool never raises and refuses unknown or missing arguments
  itself. A result with ok false comes back with isError.
- search_documents {query, mode current|all (default current), k 1-8 (default 8)}:
  hybrid_noaccent retrieval (the agent's retrieve step), no LLM call. Each passage comes with its
  citation ("Thông tư 40/2024/TT-NHNN (văn bản hợp nhất), Điều 26, khoản 1"), its status line
  (in force, repealed, not yet in force, ...), its heading, its text and the official URL.
- answer_question {question, mode?}: the agent (generation.agent at DEFAULT_AGENT_VERSION, gate
  on) answers with [n] markers; the result holds the answer, its answerability and status, the
  route, the sources (built by code from chunk metadata), the tool calls, the check results and
  their problems, the cost and the time. It calls the Anthropic API, so app.demo.SpendGuard
  applies: no new question once the usage ledger passes DEMO_SPEND_CAP, or after 30 questions in
  one server process (one client session).

Every result is JSON (text content and structured content). The API key comes from the settings
only (LLM_API_KEY in the repository's .env). The query cache is read-only, so no question text is
written to disk; the usage ledger records the cost under the run tag "mcp". The index and bge-m3
load in a background thread when the server starts (app.demo.PipelineLoader), so the tool list and
the calculators answer at once; search_documents and answer_question wait for the load. Logs go
to stderr and name the tool, never the question; stdout carries the protocol only
(mcp_server.__main__).

Run: uv run python -m mcp_server (README, "MCP server", for Claude Desktop).
"""

from __future__ import annotations

import json
import logging
import threading
import time
from collections.abc import Callable
from typing import Any

import anyio
import mcp.types as types
from mcp.server.lowlevel import Server

from tools import TOOL_NAMES, TOOL_SPECS, run_tool

log = logging.getLogger("mcp_server")

SERVER_NAME = "vn-payment-assistant"
INSTRUCTIONS = (
    "Trợ lý tra cứu pháp luật Việt Nam về ví điện tử và thanh toán không dùng tiền mặt. Dùng"
    " search_documents để tìm nguyên văn điều khoản (không tốn phí), get_article để lấy một điều"
    " hoặc khoản, các công cụ tính toán cho trả góp, lãi tiền gửi và hạn mức ví, và"
    " answer_question để nhận câu trả lời có dẫn nguồn đã được kiểm tra tự động (tốn phí gọi mô"
    " hình). Câu trả lời chỉ là thông tin tham khảo, không phải tư vấn pháp lý."
)
MAX_PASSAGES = 8
SEARCH_SPEC: dict[str, Any] = {
    "name": "search_documents",
    "description": (
        "Tìm các đoạn văn bản pháp luật về ví điện tử và thanh toán liên quan tới một câu truy vấn"
        " tiếng Việt (tìm kiếm lai: vector bge-m3 và BM25, không phân biệt dấu; không gọi mô hình"
        " ngôn ngữ). Mỗi đoạn trả về kèm trích dẫn (văn bản, điều, khoản), dòng tình trạng hiệu"
        " lực, tiêu đề và nguyên văn."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "minLength": 1,
                "maxLength": 1000,
                "description": "Câu truy vấn, nên viết tiếng Việt có dấu.",
            },
            "mode": {
                "type": "string",
                "enum": ["current", "all"],
                "description": (
                    "current: quy định hiện hành (mặc định); all: mọi phiên bản, gồm cả bản gốc"
                    " trước sửa đổi."
                ),
            },
            "k": {
                "type": "integer",
                "minimum": 1,
                "maximum": MAX_PASSAGES,
                "description": f"Số đoạn trả về, 1 đến {MAX_PASSAGES} (mặc định {MAX_PASSAGES}).",
            },
        },
        "required": ["query"],
        "additionalProperties": False,
    },
}
ANSWER_SPEC: dict[str, Any] = {
    "name": "answer_question",
    "description": (
        "Trả lời một câu hỏi về ví điện tử và thanh toán bằng tác tử: hiểu câu hỏi, tìm điều"
        " khoản, bổ sung đoạn liên quan, gọi công cụ tính toán khi cần, rồi viết câu trả lời có"
        " dấu [n] và kiểm tra trích dẫn, con số. Trả về câu trả lời, nguồn, các lần gọi công cụ"
        " và kết quả kiểm tra. Mỗi câu tốn phí gọi mô hình Claude; máy chủ ngừng nhận câu hỏi khi"
        " vượt hạn mức chi tiêu."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "question": {
                "type": "string",
                "minLength": 1,
                "maxLength": 2000,
                "description": "Câu hỏi tiếng Việt, có dấu hay không dấu đều được.",
            },
            "mode": {
                "type": "string",
                "enum": ["current", "all"],
                "description": (
                    "Bỏ trống để trợ lý tự chọn; all khi hỏi quy định trước và sau sửa đổi."
                ),
            },
        },
        "required": ["question"],
        "additionalProperties": False,
    },
}
SPECS = [*TOOL_SPECS, SEARCH_SPEC, ANSWER_SPEC]
OPEN_WORLD = {"answer_question"}  # calls the Anthropic API


def _error(code: str, message: str) -> dict[str, Any]:
    return {"ok": False, "error": code, "message": message}


class Unavailable(RuntimeError):
    """The index or the models could not be loaded; the message is the error's kind only."""


class Runtime:
    """What the tools need beyond their arguments: the article store (get_article, loaded on
    first use), the agent pipeline (from `loader`, started at server start) and the spend guard,
    with this process's question count."""

    def __init__(
        self,
        loader: Any,
        guard: Any,
        store_loader: Callable[[], Any] | None = None,
    ) -> None:
        self.loader = loader
        self.guard = guard
        self._store_loader = store_loader
        self._store: Any = None
        self._lock = threading.Lock()
        self.asked = 0

    @classmethod
    def start(cls) -> Runtime:
        """The production runtime: the agent loads in the background now."""
        from app.demo import PipelineLoader, SpendGuard
        from generation.answer import load_pipeline
        from generation.settings import get_settings

        def load() -> Any:
            return load_pipeline(pipeline="agent", run="mcp", read_only_cache=True)

        return cls(PipelineLoader(load=load).start(), SpendGuard(get_settings().demo_spend_cap))

    def store(self) -> Any:
        with self._lock:
            if self._store is None:
                if self._store_loader is not None:
                    self._store = self._store_loader()
                else:
                    from tools.articles import ArticleStore

                    self._store = ArticleStore.load()
            return self._store

    def pipeline(self) -> Any:
        self.loader.wait()
        if self.loader.error:
            raise Unavailable(self.loader.error.split(":", 1)[0])
        return self.loader.pipeline

    def take_question(self) -> str | None:
        """A refusal message, or None after counting the question."""
        with self._lock:
            refusal = self.guard.check(self.asked)
            if refusal is None:
                self.asked += 1
            return refusal


# --- the tools --------------------------------------------------------------------------------


def search_documents(runtime: Runtime, args: dict[str, Any]) -> dict[str, Any]:
    from generation.prompts import document_label, provision_label, render_context
    from retrieval.runtime import now_vn

    query = str(args.get("query") or "").strip()
    if not query:
        return _error("invalid_input", "Câu truy vấn trống.")
    mode = args.get("mode") or "current"
    k = int(args.get("k") or MAX_PASSAGES)
    pipeline = runtime.pipeline()
    chunks, info = pipeline.retrieve(query, mode)
    today = pipeline.today or now_vn().date()
    passages = []
    for chunk in render_context(chunks[:k], pipeline.metadata, today):
        lines = chunk.text.split("\n")
        body = [line for line in lines[1:] if not line.startswith("Tình trạng:")]
        citation = f"{document_label(chunk.meta)}, {provision_label(chunk.meta, chunk.text)}"
        passages.append(
            {
                "n": chunk.n,
                "chunk_id": chunk.chunk_id,
                "citation": citation,
                "status": chunk.status,
                "heading": lines[0],
                "text": "\n".join(body).strip(),
                "effective_from": chunk.meta.get("effective_from"),
                "source_url": chunk.meta.get("source_url"),
            }
        )
    return {
        "ok": True,
        "query": query,
        "mode": mode,
        "retrieval": "hybrid_noaccent",
        "dense_top1_cosine": info.get("dense_top1_cosine"),
        "passages": passages,
    }


def answer_question(runtime: Runtime, args: dict[str, Any]) -> dict[str, Any]:
    from generation.answer import error_kind, tool_summary
    from generation.prompts import ERROR_TEXT

    question = str(args.get("question") or "").strip()
    if not question:
        return _error("invalid_input", "Câu hỏi trống.")
    refusal = runtime.take_question()
    if refusal is not None:
        return _error("spend_limit", refusal)
    pipeline = runtime.pipeline()
    result = pipeline.answer(question, mode=args.get("mode"))
    final = (result.checks or {}).get("final") or {}
    problems = [
        issue["message"]
        for name in ("citations", "numbers")
        for issue in (final.get(name) or {}).get("issues", [])
    ]
    out = {
        "ok": result.status != "error",
        "status": result.status,
        "answer": result.answer,
        "answerability": result.answerability,
        "mode": result.mode,
        "route": (result.route or {}).get("route"),
        "sources": [
            {
                "n": s.n or None,
                "label": s.label,
                "document": s.document,
                "provision": s.provision,
                "status": s.status or None,
                "url": s.url,
            }
            for s in result.sources
        ],
        "tool_calls": [
            {
                "name": call["name"],
                "arguments": call["args"],
                "ok": bool(call["result"].get("ok")),
                "summary": tool_summary(call["name"], call["args"], call["result"]),
            }
            for call in result.tool_calls
        ],
        "checks": {
            "ran": bool(result.checks),
            "passed": final.get("passed"),
            "repaired": result.status == "repaired",
            "problems": problems,
        },
        "cost_usd": round(float(result.usage.get("cost_usd") or 0.0), 6),
        "seconds": round(result.timings_ms.get("total", 0.0) / 1000.0, 1),
    }
    if result.status == "error":
        out.update(error="answer_failed", message=f"{ERROR_TEXT} ({error_kind(result.error)})")
    return out


def call(runtime: Runtime, name: str, args: dict[str, Any]) -> dict[str, Any]:
    """One tool call, by name; never raises."""
    try:
        if name in TOOL_NAMES:
            store = runtime.store() if name == "get_article" else None
            return run_tool(name, args, store=store)
        if name == SEARCH_SPEC["name"]:
            return search_documents(runtime, args)
        if name == ANSWER_SPEC["name"]:
            return answer_question(runtime, args)
        return _error("unknown_tool", f"Không có công cụ {name!r}.")
    except Unavailable as exc:
        return _error(
            "unavailable",
            f"Chưa tải được chỉ mục hoặc mô hình ({exc}); xem nhật ký của máy chủ (stderr).",
        )
    except Exception as exc:  # a tool answers, never raises; the kind only, no details
        log.exception("tool %s failed", name)
        return _error("internal_error", f"Công cụ gặp lỗi: {type(exc).__name__}.")


def _result(payload: dict[str, Any]) -> types.CallToolResult:
    text = json.dumps(payload, ensure_ascii=False, indent=1)
    return types.CallToolResult(
        content=[types.TextContent(type="text", text=text)],
        structuredContent=payload,
        isError=not payload.get("ok", False),
    )


def build_server(runtime: Runtime) -> Server:
    server: Server = Server(SERVER_NAME, instructions=INSTRUCTIONS)

    @server.list_tools()
    async def list_tools() -> list[types.Tool]:
        return [
            types.Tool(
                name=spec["name"],
                description=spec["description"],
                inputSchema=spec["input_schema"],
                annotations=types.ToolAnnotations(
                    readOnlyHint=True, openWorldHint=spec["name"] in OPEN_WORLD
                ),
            )
            for spec in SPECS
        ]

    @server.call_tool()
    async def call_tool(name: str, arguments: dict[str, Any]) -> types.CallToolResult:
        started = time.perf_counter()
        payload = await anyio.to_thread.run_sync(call, runtime, name, dict(arguments or {}))
        log.info(
            "tool %s: %s in %.1f s",
            name,
            "ok" if payload.get("ok") else payload.get("error"),
            time.perf_counter() - started,
        )
        return _result(payload)

    return server
