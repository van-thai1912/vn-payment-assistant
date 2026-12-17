"""The demo's logic without Chainlit: app/ui.py only wires it to the UI.

- STARTERS: development-set questions that passed every check on the first pass in the agent's
  full run (STARTERS_REPORT); a test holds them to that.
- The pipeline setting: the agent (the default since Task 10) or the one-pass classic pipeline;
  the steps show the agent's route, the passages it added and its tool calls.
- welcome_text(): what the assistant covers (the documents, their status and dates, read from
  data/metadata.yaml), how to use it, and that answers are information, not legal advice.
- render_stage(): the text of each progress step, from AnswerPipeline.answer's on_stage events.
- final_message(): the answer with its [n] markers, the source list built by code, one side
  element per cited chunk (named "[n]", so the markers link to it), the status line and a footer
  with the question's time and cost.
- SpendGuard: no new question once the usage ledger passes DEMO_SPEND_CAP, or after 30 questions
  in a session.
- PipelineLoader: loads the demo's pipelines (generation.answer.default_pipelines: the agent and
  classic on one load of the index) in a background thread at startup.
- Local-only helpers for app/ui.py: is_loopback(), local_origins(), strip_external_links(), and
  privacy_report() (what tracing the running process has switched on).

Usage (the starter check: the starters through the agent, a few cents):
    uv run python -m app.demo             # every starter (dry run); eval/reports/demo_{ts}.json
    uv run python -m app.demo --limit 2   # the first 2
"""

from __future__ import annotations

import argparse
import ipaddress
import json
import os
import re
import sys
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

from generation.answer import (
    CHECKS_VERSION,
    PIPELINES,
    AnswerResult,
    default_pipelines,
    error_kind,
)
from generation.prompts import DOC_TYPES, vn_date
from generation.usage import LEDGER_PATH, read_ledger
from ingestion.metadata import raw_corpus_slugs
from retrieval.runtime import ROOT, git_info, memory_mb, now_vn, stamp

APP_NAME = "Trợ lý pháp lý thanh toán số"
QUESTIONS_PER_SESSION = 30
REPORTS_DIR = ROOT / "eval" / "reports"
# The run of the agent the demo answers with (ag1, generation.agent.DEFAULT_AGENT_VERSION) on the
# development set: Task 9's full run, checks c3. Task 10 picked the starters there by a rule:
# p2-08 (typed without diacritics: the restored query, a check_limit call and the Điều 26
# citation); the first accented installment question that passes every check on the first pass
# with a right tool call (p2-12); the first question whose Phụ lục 02/04 gold came from an
# appendix link, answered full on the first pass (q23); the first temporal question that passes
# (q30); and q49, refused.
STARTERS_REPORT = "answers_20261217-113029.json"
MAX_PROBLEMS_SHOWN = 5

# The mode setting: label -> value; the value's mode for the pipeline (None = the query step's).
MODE_ITEMS = {
    "Tự động (mặc định)": "auto",
    "Quy định hiện hành": "current",
    "Mọi phiên bản, cả bản gốc trước sửa đổi": "all",
}
MODE_VALUES: dict[str, str | None] = {"auto": None, "current": "current", "all": "all"}
# The pipeline setting (Task 10): label -> generation.answer pipeline; the agent is the default.
PIPELINE_ITEMS = {
    "Tác tử: định tuyến, công cụ tính toán, bổ sung đoạn (mặc định)": "agent",
    "Một lượt: tìm rồi trả lời (cách cũ, để so sánh)": "classic",
}


def pipeline_choice(value: str | None) -> str:
    """The pipeline a setting value names; anything else is the agent."""
    return value if value in PIPELINES else "agent"


ROUTE_TEXT = {
    "documents": "tra cứu văn bản",
    "calculation": "tính toán bằng công cụ",
    "out_of_scope": "ngoài phạm vi các văn bản, nên từ chối mà không tìm văn bản",
}
TOOL_TEXT = {
    "calc_installment": "trả góp",
    "calc_savings_interest": "lãi tiền gửi",
    "check_limit": "hạn mức ví điện tử",
}
MODE_TEXT = {
    "current": "quy định hiện hành",
    "all": "mọi phiên bản, gồm cả bản gốc trước sửa đổi",
}
# Step names: the UI shows "Đang …" while a step runs and "Đã …" when it ends (.chainlit/vi.json).
STAGE_TITLES = {
    "query": "hiểu câu hỏi",
    "retrieve": "tìm điều khoản liên quan",
    "correct": "bổ sung đoạn liên quan",
    "tools": "tính bằng công cụ",
    "answer": "viết câu trả lời",
    "check": "kiểm tra trích dẫn và con số",
    "repair": "viết lại câu trả lời một lần",
}
ANSWERABILITY_TEXT = {
    "full": "trả lời đầy đủ",
    "partial": "trả lời một phần",
    "none": "không tìm thấy nội dung này trong các đoạn trích",
}
LOADING_TEXT = (
    "Đang tải chỉ mục và mô hình bge-m3, có thể mất khoảng một phút. Trợ lý sẽ chào bạn khi"
    " sẵn sàng."
)


@dataclass(frozen=True)
class Starter:
    """A starter button. show_source: the [n] the GIF recorder opens in the side panel after the
    answer; show_step: the step whose output it opens (the agent's "tools" or "correct")."""

    id: str
    type: str
    label: str
    question: str
    show_source: str | None = None
    show_step: str | None = None


STARTERS = (
    Starter(
        "p2-08",
        "no_diacritics",
        "Gõ không dấu: chuyển thêm có vượt hạn mức?",
        "thang nay chuyen qua vi 88tr roi, chuyen them 15tr nua co bi vuot han muc ko",
        show_source="[1]",
    ),
    Starter(
        "p2-12",
        "calculation",
        "Tính trả góp: kỳ đầu và tổng tiền lãi",
        "Ngân hàng cho vay 48 triệu, 12 kỳ, mỗi kỳ trả 4 triệu tiền gốc cộng lãi 0,9%/tháng trên"
        " số còn nợ. Kỳ đầu tiên phải đóng bao nhiêu và tổng lãi là bao nhiêu?",
        show_step="tools",
    ),
    Starter(
        "q23",
        "multi_hop",
        "Chuyển 20 triệu: loại giao dịch và cách xác thực",
        "Mình chuyển 20 triệu từ tài khoản của mình sang tài khoản của người khác ở ngân hàng khác"
        " qua app, thì giao dịch này bị xếp vào loại nào và ngân hàng phải xác thực mình bằng cách"
        " gì?",
        show_step="correct",
    ),
    Starter(
        "q30",
        "temporal",
        "Mở ví bằng CMND cũ: trước đây và bây giờ",
        "Hồi trước mở ví điện tử thì dùng chứng minh nhân dân cũ được không? Bây giờ người Việt Nam"
        " cần giấy tờ tùy thân gì để mở ví?",
    ),
    Starter(
        "q49",
        "out_of_scope",
        "Câu hỏi ngoài phạm vi: ATM nuốt thẻ",
        "Cây ATM nuốt thẻ của mình thì bao lâu ngân hàng mới trả lại thẻ?",
    ),
)
STARTERS_BY_ID = {s.id: s for s in STARTERS}


# --- formatting -------------------------------------------------------------------------------


def vn_number(value: float, digits: int = 1) -> str:
    """12.5 -> '12,5' (Vietnamese decimal comma)."""
    return f"{value:.{digits}f}".replace(".", ",")


def _seconds(ms: float | None) -> str:
    return vn_number((ms or 0.0) / 1000.0, 1)


def _problems(problems: Sequence[str]) -> list[str]:
    shown = [f"- {p}" for p in problems[:MAX_PROBLEMS_SHOWN]]
    if len(problems) > MAX_PROBLEMS_SHOWN:
        shown.append(f"- … và {len(problems) - MAX_PROBLEMS_SHOWN} vấn đề khác")
    return shown


# --- welcome ----------------------------------------------------------------------------------


def _doc_name(doc: dict[str, Any]) -> str:
    if doc.get("doc_type") == "luat":
        return f"{doc.get('title', '').strip()} ({doc.get('doc_id', '')})"
    kind = DOC_TYPES.get(doc.get("doc_type") or "", "Văn bản")
    return f"{kind} {doc.get('doc_id', '')}"


def _doc_topic(doc: dict[str, Any]) -> str:
    """The title without its leading document type and its (văn bản hợp nhất)/(bản gốc …) tail."""
    if doc.get("doc_type") == "luat":
        return ""
    title = re.sub(r"\s*\((?:văn bản hợp nhất|bản gốc[^)]*)\)\s*$", "", doc.get("title") or "")
    kind = DOC_TYPES.get(doc.get("doc_type") or "", "")
    if kind and title.lower().startswith(kind.lower()):
        title = title[len(kind) :].strip()
    return title


def _status_text(doc: dict[str, Any], by_doc_id: dict[str, dict], corpus: set[str], today: date):
    status = doc.get("status")
    parts: list[str] = []
    if doc.get("consolidated"):
        merged = [d for d in doc.get("consolidates") or [] if d != doc.get("doc_id")]
        # an amending document without a metadata entry is named with the text's own type
        kind = DOC_TYPES.get(doc.get("doc_type") or "", "")
        names = ", ".join(
            _doc_name(by_doc_id[d]) if d in by_doc_id else f"{kind} {d}".strip() for d in merged
        )
        parts.append(f"văn bản hợp nhất, đang có hiệu lực (gồm sửa đổi của {names})")
        parts.append(f"bản gốc có hiệu lực từ {vn_date(doc.get('base_effective_date'))}")
        parts.append(f"sửa đổi mới nhất có hiệu lực từ {vn_date(doc.get('effective_date'))}")
    elif status == "amended":
        amenders = ", ".join(
            _doc_name(by_doc_id[d]) if d in by_doc_id else d for d in doc.get("amended_by") or []
        )
        parts.append(f"bản gốc, có hiệu lực từ {vn_date(doc.get('effective_date'))}")
        parts.append(f"đã được sửa đổi bởi {amenders}; dùng cho câu hỏi về quy định trước đây")
    elif status == "partially_repealed":
        parts.append(f"có hiệu lực từ {vn_date(doc.get('effective_date'))}")
        for part in doc.get("repealed_parts") or []:
            articles = ", ".join(str(a) for a in part.get("articles") or [])
            parts.append(f"Điều {articles} bị bãi bỏ từ {vn_date(part.get('effective_date'))}")
    elif status == "not_yet_effective":
        parts.append(f"chưa có hiệu lực, áp dụng từ {vn_date(doc.get('effective_date'))}")
    else:
        parts.append(f"đang có hiệu lực từ {vn_date(doc.get('effective_date'))}")
    parts += _application_texts(doc, by_doc_id)
    for amender_id in doc.get("amended_by") or []:
        amender = by_doc_id.get(amender_id)
        effective = (amender or {}).get("effective_date")
        if amender and effective and date.fromisoformat(str(effective)[:10]) > today:
            note = "" if amender.get("slug") in corpus else ", chưa có trong dữ liệu"
            parts.append(
                f"{_doc_name(amender)} sẽ sửa đổi văn bản này từ {vn_date(effective)}"
                f" (chưa có hiệu lực{note})"
            )
    return "; ".join(parts)


def _application_texts(doc: dict[str, Any], by_doc_id: dict[str, dict]) -> list[str]:
    """'Điều 3, Điều 10 Thông tư 77/2025/TT-NHNN áp dụng từ 01/07/2026 với …, từ 01/10/2026
    với …', from the document's application_dates (provisions of an amending text that apply
    later than it takes effect)."""
    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for item in doc.get("application_dates") or []:
        groups.setdefault((item["amended_by"], item["provisions"]), []).append(item)
    kind = DOC_TYPES.get(doc.get("doc_type") or "", "")
    texts = []
    for (amender_id, provisions), items in groups.items():
        amender = by_doc_id.get(amender_id)
        name = _doc_name(amender) if amender else f"{kind} {amender_id}".strip()
        dates = ", ".join(
            f"từ {vn_date(i['date'])} với {i['applies_to']}"
            for i in sorted(items, key=lambda i: str(i["date"]))
        )
        texts.append(f"{provisions} {name} áp dụng {dates}")
    return texts


def document_lines(metadata: Sequence[dict[str, Any]], today: date | None = None) -> list[str]:
    """One line per document in the corpus (a file or a download URL), current texts first."""
    today = today or now_vn().date()
    docs = list(metadata)
    corpus = raw_corpus_slugs(docs)
    by_doc_id = {d["doc_id"]: d for d in docs if not d.get("consolidated")}
    rank = {"in_force": 1, "partially_repealed": 2, "amended": 3}

    def order(doc: dict[str, Any]) -> tuple:
        return (0 if doc.get("consolidated") else rank.get(doc.get("status") or "", 4),)

    lines = []
    for doc in sorted((d for d in docs if d["slug"] in corpus), key=order):
        topic = _doc_topic(doc)
        name = f"**{_doc_name(doc)}**" + (f" {topic}" if topic else "")
        lines.append(f"- {name}: {_status_text(doc, by_doc_id, corpus, today)}.")
    return lines


def welcome_text(metadata: Sequence[dict[str, Any]], today: date | None = None) -> str:
    data_date = max(
        (str(d.get("retrieved_at"))[:10] for d in metadata if d.get("retrieved_at")), default=""
    )
    as_of = f" (dữ liệu lấy ngày {vn_date(data_date)})" if data_date else ""
    return "\n".join(
        [
            f"**{APP_NAME}** trả lời câu hỏi về ví điện tử và thanh toán không dùng tiền mặt, chỉ"
            " dựa trên các văn bản pháp luật dưới đây. Mỗi ý có dấu [n] chỉ tới điều, khoản được"
            " dẫn, kèm nguyên văn trích dẫn.",
            "",
            f"**Văn bản đang dùng**{as_of}:",
            *document_lines(metadata, today),
            "",
            "**Cách dùng:** hỏi bằng lời thường, có dấu hay không dấu đều được. Dưới mỗi câu trả"
            " lời có danh sách nguồn; bấm vào [n] để đọc nguyên văn đoạn được dẫn. Trợ lý cũng"
            " tính trả góp, lãi tiền gửi và hạn mức ví điện tử bằng công cụ, rồi nêu cách tính."
            " Trong phần cài đặt, chọn phạm vi (tự động, quy định hiện hành, hoặc mọi phiên bản"
            " để so sánh trước và sau sửa đổi) và cách trả lời: tác tử (mặc định) hoặc một lượt"
            " (cách cũ, để so sánh).",
            "",
            "**Lưu ý:** câu trả lời chỉ là thông tin tham khảo từ văn bản pháp luật, không phải tư"
            " vấn pháp lý. Câu hỏi được gửi tới mô hình Claude để trả lời; ứng dụng không lưu câu"
            f" hỏi. Mỗi phiên hỏi được tối đa {QUESTIONS_PER_SESSION} câu.",
            "",
            "Thử một câu hỏi mẫu:",
        ]
    )


def loader_error_text(error: str) -> str:
    if error.startswith("MissingAPIKeyError"):
        return "Chưa có LLM_API_KEY trong tệp .env, nên trợ lý chưa trả lời được. Xem .env.example."
    return f"Không tải được chỉ mục hoặc mô hình ({error_kind(error)}). Xem nhật ký trong terminal."


# --- progress steps ---------------------------------------------------------------------------


def _query_text(data: dict[str, Any]) -> str:
    lines = []
    if data.get("source") == "fallback":
        lines.append("Không xử lý được câu hỏi, nên dùng nguyên văn câu bạn gõ.")
    elif data.get("changed"):
        lines.append(f"Câu hỏi sau khi thêm dấu và viết đầy đủ: *{data.get('query', '')}*")
    else:
        lines.append("Câu hỏi giữ nguyên.")
    chooser = "theo cài đặt" if data.get("mode_source") == "setting" else "trợ lý tự chọn"
    lines.append(f"Phạm vi: {MODE_TEXT.get(data.get('mode') or '', data.get('mode'))} ({chooser}).")
    route = data.get("route")
    if route:  # the agent
        text = ROUTE_TEXT.get(route, route)
        tool = data.get("tool")
        if route == "calculation" and tool in TOOL_TEXT:
            text += f": {TOOL_TEXT[tool]} (công cụ {tool})"
        lines.append(f"Hướng xử lý: {text}.")
    return "\n\n".join(lines)


def _gate_text(gate: dict[str, Any]) -> str:
    top1, threshold = gate.get("top1_cosine"), gate.get("threshold")
    if threshold is None or top1 is None:
        return ""
    score = f"Độ tương đồng cao nhất {vn_number(top1, 2)}, ngưỡng {vn_number(threshold, 3)}"
    if gate.get("route_gated") is False:  # the agent's calculation route
        return f"{score}: ngưỡng không áp dụng cho câu hỏi tính toán."
    if gate.get("would_refuse") and gate.get("applied", True):
        return f"{score}: câu hỏi nằm ngoài phạm vi các văn bản, nên không gọi mô hình trả lời."
    return f"{score}: trong phạm vi."


def _retrieve_text(data: dict[str, Any]) -> str:
    lines = [
        f"{c['n']}. {c['document']}, {c['provision']}: “{c['snippet']}”"
        for c in data.get("chunks") or []
    ]
    gate = _gate_text(data.get("gate") or {})
    return "\n".join(lines) + (f"\n\n{gate}" if gate else "")


def _why_added(block: dict[str, Any]) -> str:
    source = block.get("source")
    if source == "appendix_link":
        kind = block.get("type")
        row = "hàng phụ lục cùng bảng" if kind == "row" else f"giao dịch loại {kind}"
        return f"nối từ bảng phân loại giao dịch ({row})"
    if source == "reference_link":
        return f"điều khoản được dẫn: {block.get('reference')}"
    return "tìm thêm theo phần còn thiếu"


def _correct_text(data: dict[str, Any]) -> str:
    labels = {c["n"]: c for c in data.get("chunks") or []}
    lines = []
    for block in data.get("added") or []:
        chunk = labels.get(block["n"], {})
        lines.append(
            f"{block['n']}. {chunk.get('document', '')}, {chunk.get('provision', '')}"
            f" ({_why_added(block)})"
        )
    followup = data.get("followup") or {}
    verdict = ""
    if followup.get("ran"):
        if followup.get("error"):
            verdict = "Kiểm tra ngữ cảnh: lỗi khi gọi mô hình, bỏ qua bước tìm thêm."
        elif followup.get("complete"):
            verdict = "Kiểm tra ngữ cảnh: các đoạn đã đủ để trả lời."
        else:
            missing = (followup.get("missing") or "một phần câu hỏi").strip().rstrip(".")
            verdict = (
                f"Kiểm tra ngữ cảnh, phần còn thiếu: {missing}."
                f" Tìm thêm: *{followup.get('query') or ''}*"
            )
    # A blank line before the verdict, or Markdown reads it as part of the list's last item.
    text = "\n\n".join(part for part in ("\n".join(lines), verdict) if part)
    return text or "Không cần bổ sung đoạn nào."


def _tools_text(data: dict[str, Any]) -> str:
    calls = data.get("calls") or []
    if not calls:
        error = f" ({data['error']})" if data.get("error") else ""
        return f"Mô hình không gọi công cụ nào{error}."
    return "\n".join(
        f"{i}. {c['name']}: {c.get('summary', '')} → {c.get('result', '')}"
        for i, c in enumerate(calls, start=1)
    )


def _answer_text(data: dict[str, Any]) -> str:
    if not data.get("ok"):
        return f"Lỗi khi gọi mô hình ({data.get('error') or 'không rõ'})."
    label = ANSWERABILITY_TEXT.get(data.get("answerability") or "", data.get("answerability"))
    return f"Xong sau {_seconds(data.get('ms'))} giây: {label}."


def _check_text(data: dict[str, Any]) -> str:
    s = data.get("stats") or {}
    if data.get("passed"):
        return (
            f"Đạt: {s.get('quotes_found', 0)}/{s.get('citations', 0)} trích dẫn có nguyên văn trong"
            f" đoạn được dẫn, {s.get('numbers_supported', 0)}/{s.get('numbers', 0)} con số khớp"
            f" văn bản, {s.get('sentences_with_marker', 0)}/{s.get('sentences_needing_marker', 0)}"
            " câu có số liệu hoặc căn cứ mang dấu [n]."
        )
    problems = data.get("problems") or []
    lines = [f"Chưa đạt, {len(problems)} vấn đề:", *_problems(problems)]
    if data.get("repair"):
        lines.append("Viết lại câu trả lời một lần với các lỗi trên.")
    return "\n".join(lines)


def _repair_text(data: dict[str, Any]) -> str:
    if not data.get("ok"):
        return f"Không viết lại được ({data.get('error') or 'không rõ'}); giữ bản đầu."
    if data.get("passed"):
        return "Bản viết lại đạt mọi kiểm tra."
    problems = data.get("problems") or []
    kept = "bản viết lại" if data.get("kept") == "repair" else "bản đầu"
    return f"Bản viết lại còn {len(problems)} vấn đề; giữ bản có ít vấn đề hơn ({kept})."


def render_stage(stage: str, data: dict[str, Any]) -> str:
    """The output of a finished step (an on_stage "end" event)."""
    render = {
        "query": _query_text,
        "retrieve": _retrieve_text,
        "correct": _correct_text,
        "tools": _tools_text,
        "answer": _answer_text,
        "check": _check_text,
        "repair": _repair_text,
    }.get(stage)
    return render(data) if render else ""


# --- the final message ------------------------------------------------------------------------


def _final_problems(result: AnswerResult) -> list[str]:
    final = (result.checks or {}).get("final") or {}
    return [
        issue["message"]
        for name in ("citations", "numbers")
        for issue in (final.get(name) or {}).get("issues", [])
    ]


def status_message(result: AnswerResult) -> str:
    """The status line under an answer."""
    status = result.status
    if status in ("answered", "repaired"):
        again = ", sau một lần viết lại" if status == "repaired" else ""
        return (
            f"✓ Đã kiểm tra tự động{again}: mọi trích dẫn có nguyên văn trong đoạn được dẫn và mọi"
            " con số khớp với văn bản."
        )
    if status == "failed_checks":
        problems = _final_problems(result)
        return "\n".join(
            [
                f"⚠ Chưa kiểm chứng được: câu trả lời còn {len(problems)} điểm chưa khớp với văn"
                " bản nguồn. Hãy đối chiếu với nguồn trước khi dùng.",
                *_problems(problems),
            ]
        )
    if status == "refused_by_gate":
        gate = result.gate or {}
        return (
            "⛔ Từ chối: câu hỏi nằm ngoài phạm vi các văn bản đang có (độ tương đồng"
            f" {vn_number(gate.get('top1_cosine') or 0.0, 2)}, dưới ngưỡng"
            f" {vn_number(gate.get('threshold') or 0.0, 3)}), nên trợ lý không gọi mô hình trả lời."
        )
    if status == "refused_by_route":
        return (
            "⛔ Từ chối: câu hỏi nằm ngoài phạm vi các văn bản đang có, nên trợ lý không tìm văn"
            " bản và không gọi mô hình trả lời."
        )
    if status == "refused_by_model":
        return (
            "⛔ Từ chối: không tìm thấy nội dung này trong các đoạn trích tìm được, nên trợ lý"
            " không trả lời."
        )
    return (
        f"❗ Lỗi: trợ lý chưa trả lời được ({error_kind(result.error) or 'lỗi hệ thống'})."
        " Vui lòng thử lại."
    )


def footer(result: AnswerResult, asked: int, limit: int = QUESTIONS_PER_SESSION) -> str:
    seconds = _seconds(result.timings_ms.get("total"))
    cost = vn_number(float(result.usage.get("cost_usd") or 0.0), 4)
    return f"_{seconds} giây · {cost} USD · câu {asked}/{limit} của phiên này_"


def element_text(result: AnswerResult, n: int) -> str:
    """The full text of context chunk n as the model saw it, under a "[n] document, provision"
    heading (the side panel stacks the chunks of an answer without their names), then the
    quotes the answer took from it and whether each one is found there."""
    entry = next((c for c in result.context if c.get("n") == n), None)
    if entry is None:
        return ""
    source = next((s for s in result.sources if s.n == n), None)
    lines = (entry.get("text") or "").split("\n")
    head, rest = lines[0], [line for line in lines[1:] if line.strip()]
    status = [line for line in rest if line.startswith("Tình trạng:")]
    body = [line for line in rest if not line.startswith("Tình trạng:")]
    title = f"[{n}] {source.document}, {source.provision}" if source else f"[{n}]"
    parts = [f"### {title}", f"_{head}_"]
    if status:
        parts.append(f"_{status[0]}_")
    parts += body
    quotes = [c for c in result.citations if c.get("id") == n]
    if quotes:
        parts.append("---")
        parts.append("**Trích dẫn trong câu trả lời:**")
        for c in quotes:
            mark = "có nguyên văn trong đoạn này" if c.get("found") else "không tìm thấy nguyên văn"
            parts.append(f"- “{c.get('quote', '')}” ({mark})")
    return "\n\n".join(parts)


# Chainlit opens its side panel on the side elements of an answer, stacked and titled with the
# last one's name: the note below comes last and names the panel.
SOURCES_PANEL_TITLE = "Các đoạn được dẫn"
SOURCES_PANEL_NOTE = (
    "_Trên đây là nguyên văn các đoạn mà câu trả lời dẫn tới, theo số [n]. Bấm vào một dấu [n]"
    " trong câu trả lời để xem riêng đoạn đó._"
)


@dataclass
class FinalMessage:
    content: str
    elements: list[tuple[str, str]] = field(default_factory=list)  # (name, markdown text)


def final_message(
    result: AnswerResult, asked: int, limit: int = QUESTIONS_PER_SESSION
) -> FinalMessage:
    """The answer, the source list, the status line and the footer; one element per source,
    then the note that titles the side panel."""
    parts = [result.answer.strip()]
    elements: list[tuple[str, str]] = []
    if result.sources:
        lines = ["**Nguồn** (bấm [n] để đọc nguyên văn đoạn được dẫn):"]
        for s in result.sources:
            if s.n == 0:  # a tool call (the agent): no chunk, no [n]
                lines.append(f"- {s.document}: {s.provision}")
                continue
            link = f" · [văn bản gốc]({s.url})" if s.url else ""
            lines.append(f"- [{s.n}] {s.document}, {s.provision} · {s.status}{link}")
            elements.append((f"[{s.n}]", element_text(result, s.n)))
        parts.append("\n".join(lines))
        if elements:
            elements.append((SOURCES_PANEL_TITLE, SOURCES_PANEL_NOTE))
    parts.append(status_message(result))
    parts.append(footer(result, asked, limit))
    return FinalMessage("\n\n".join(parts), elements)


# --- spend guard ------------------------------------------------------------------------------


@dataclass
class SpendGuard:
    """No new question once the ledger's total passes cap_usd, or after `per_session` questions
    in one session."""

    cap_usd: float
    per_session: int = QUESTIONS_PER_SESSION
    ledger_path: Path = LEDGER_PATH

    def spent(self) -> float:
        records = read_ledger(self.ledger_path)
        return round(sum(r.cost_usd or 0.0 for r in records if r.status == "ok"), 6)

    def check(self, asked: int) -> str | None:
        """A refusal message, or None when the question may go ahead. `asked`: questions this
        session has already asked."""
        if asked >= self.per_session:
            return (
                f"Phiên này đã hỏi đủ {self.per_session} câu, mức tối đa của bản demo. Bấm “Cuộc"
                " hỏi mới” để bắt đầu phiên khác."
            )
        spent = self.spent()
        if spent > self.cap_usd:
            return (
                "Bản demo đã dùng hết ngân sách gọi mô hình (đã chi"
                f" {vn_number(spent, 2)} USD, giới hạn {vn_number(self.cap_usd, 2)} USD), nên"
                " tạm dừng nhận câu hỏi mới."
            )
        return None


# --- loading ----------------------------------------------------------------------------------


class PipelineLoader:
    """Loads the pipeline once in a background thread; `ready`, `pipeline` or `error` after."""

    def __init__(
        self,
        load: Callable[[], Any] = default_pipelines,
        on_done: Callable[[PipelineLoader], None] | None = None,
    ) -> None:
        self._load = load
        self._on_done = on_done
        self._done = threading.Event()
        self.pipeline: Any = None
        self.error: str | None = None
        self.seconds: float | None = None
        self.memory: dict[str, Any] = {}

    def start(self) -> PipelineLoader:
        threading.Thread(target=self._run, name="pipeline-loader", daemon=True).start()
        return self

    def _run(self) -> None:
        started = time.perf_counter()
        try:
            self.pipeline = self._load()
        except Exception as exc:  # shown in the UI; the type and message, never a key
            self.error = f"{type(exc).__name__}: {exc}"
        self.seconds = round(time.perf_counter() - started, 1)
        self.memory = memory_mb()
        try:
            if self._on_done is not None:
                self._on_done(self)
        finally:
            self._done.set()

    @property
    def ready(self) -> bool:
        return self._done.is_set()

    def wait(self, timeout: float | None = None) -> bool:
        return self._done.wait(timeout)


# --- local only -------------------------------------------------------------------------------


def is_loopback(host: str | None) -> bool:
    if not host:
        return False
    if host.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(host.strip("[]")).is_loopback
    except ValueError:
        return False


def local_origins(port: int) -> list[str]:
    """The origins of the demo's own page, the only ones allowed to open its websocket."""
    return [f"http://localhost:{port}", f"http://127.0.0.1:{port}"]


_EXTERNAL_LINK = re.compile(r"<link\b[^>]*\bhref=\"https?://[^\"]*\"[^>]*>", re.IGNORECASE)


def strip_external_links(html: str) -> str:
    """The page without <link> tags to other hosts (Chainlit's template preconnects to Google
    Fonts and loads a font and the KaTeX stylesheet from CDNs), so the browser stays local."""
    return _EXTERNAL_LINK.sub("", html)


def privacy_report() -> dict[str, Any]:
    """What tracing the running process has switched on: the OpenTelemetry tracer provider
    (the default ProxyTracerProvider does nothing), Anthropic client methods wrapped by an
    instrumentation, whether Traceloop was initialized, the threads, and which of the variables
    that switch on chat storage or tracing are set (names only)."""
    report: dict[str, Any] = {}
    try:
        from opentelemetry import trace

        report["otel_tracer_provider"] = type(trace.get_tracer_provider()).__name__
    except ImportError:
        report["otel_tracer_provider"] = None
    wrapped = []  # instrumentations patch with wrapt proxies (the SDK's own decorators do not)
    try:
        import anthropic.resources.messages as messages

        for cls_name in ("Messages", "AsyncMessages"):
            attrs = vars(getattr(messages, cls_name, object))
            for attr in ("create", "stream", "parse"):
                if type(attrs.get(attr)).__module__.split(".")[0] == "wrapt":
                    wrapped.append(f"{cls_name}.{attr}")
    except ImportError:
        pass
    report["anthropic_methods_wrapped"] = wrapped
    tracing = sys.modules.get("traceloop.sdk.tracing.tracing")
    wrapper = getattr(tracing, "TracerWrapper", None)
    report["traceloop_imported"] = "traceloop.sdk" in sys.modules
    report["traceloop_initialized"] = bool(wrapper is not None and hasattr(wrapper, "instance"))
    report["threads"] = sorted(t.name for t in threading.enumerate())
    hf = sys.modules.get("huggingface_hub.constants")
    report["hf_hub_telemetry_disabled"] = getattr(hf, "HF_HUB_DISABLE_TELEMETRY", None)
    watched = (
        "LITERAL_API_KEY",
        "DATABASE_URL",
        "TRACELOOP_API_KEY",
        "OTEL_EXPORTER_OTLP_ENDPOINT",
    )
    report["env_set"] = [name for name in watched if os.environ.get(name)]
    return report


# --- the starter check ------------------------------------------------------------------------


def _event_summary(stage: str, state: str, data: dict[str, Any]) -> dict[str, Any]:
    """A short form of an on_stage event for the report and the log."""
    if state == "start":
        return {}
    if stage == "query":
        keys = ("changed", "mode", "mode_source", "source", "route", "tool")
        return {k: data.get(k) for k in keys} | {"query": data.get("query")}
    if stage == "correct":
        followup = data.get("followup") or {}
        return {
            "added": [f"{b.get('chunk_id')} ({b.get('source')})" for b in data.get("added") or []],
            "followup_ran": followup.get("ran"),
            "complete": followup.get("complete"),
        }
    if stage == "tools":
        return {"calls": [c.get("name") for c in data.get("calls") or []]}
    if stage == "retrieve":
        gate = data.get("gate") or {}
        return {
            "chunks": len(data.get("chunks") or []),
            "top1_cosine": gate.get("top1_cosine"),
            "would_refuse": gate.get("would_refuse"),
        }
    if stage == "answer":
        return {k: data.get(k) for k in ("ok", "answerability", "error")}
    if stage in ("check", "repair"):
        out = {"passed": data.get("passed"), "problems": len(data.get("problems") or [])}
        if stage == "check":
            out["repair"] = data.get("repair")
        else:
            out.update(status=data.get("status"), kept=data.get("kept"))
        return out
    return {}


def _stage_logger(sid: str, events: list[dict[str, Any]], log: Callable) -> Callable:
    started = time.perf_counter()

    def on_stage(stage: str, state: str, data: dict[str, Any]) -> None:
        t_ms = round((time.perf_counter() - started) * 1000.0, 1)
        summary = _event_summary(stage, state, data)
        events.append({"t_ms": t_ms, "stage": stage, "state": state, **summary})
        details = " ".join(f"{k}={v}" for k, v in summary.items())
        log(f"[{sid}] +{t_ms / 1000:6.2f} s  {stage:<8} {state:<5} {details}")

    return on_stage


def run_starters(pipeline: Any, starters: Sequence[Starter], log: Callable = print) -> list[dict]:
    """Each starter through the pipeline with an on_stage logger."""
    records = []
    for starter in starters:
        events: list[dict[str, Any]] = []
        on_stage = _stage_logger(starter.id, events, log)
        result = pipeline.answer(starter.question, on_stage=on_stage)
        log(
            f"[{starter.id}] {result.status} ({result.answerability}),"
            f" {result.timings_ms.get('total', 0) / 1000:.1f} s,"
            f" ${result.usage.get('cost_usd', 0.0):.4f}"
        )
        records.append(
            {
                "id": starter.id,
                "type": starter.type,
                "status": result.status,
                "answerability": result.answerability,
                "mode": result.mode,
                "query_source": result.query.get("source"),
                "gate": result.gate,
                "checks_passed": (result.checks.get("final") or {}).get("passed"),
                "sources": [f"[{s.n}] {s.document}, {s.provision}" for s in result.sources],
                "answer": result.answer,
                "events": events,
                "timings_ms": result.timings_ms,
                "usage": result.usage,
                "memory_mb": memory_mb(),
            }
        )
    return records


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Run the demo's starters through the pipeline")
    parser.add_argument("--limit", type=int, default=None, help="the first N starters")
    parser.add_argument("--reports-dir", type=Path, default=REPORTS_DIR)
    args = parser.parse_args(argv)

    from generation.answer import load_pipeline
    from generation.llm import LLM_PACKAGES, model_info
    from generation.settings import get_settings
    from retrieval.runtime import PACKAGES, device_report, package_versions

    starters = list(STARTERS[: args.limit] if args.limit is not None else STARTERS)
    started = now_vn()
    t0 = time.perf_counter()
    # the demo's default (the agent, read-only query cache, no reranker, the gate on), its own
    # ledger tag
    pipeline = load_pipeline(pipeline="agent", run="demo_check", read_only_cache=True)
    load_seconds = round(time.perf_counter() - t0, 1)
    after_load = memory_mb()
    print(f"pipeline loaded in {load_seconds} s; memory {after_load}")
    records = run_starters(pipeline, starters)
    settings = get_settings()
    report = {
        "experiment": "demo_check",
        "timestamp": started.isoformat(timespec="seconds"),
        "finished": now_vn().isoformat(timespec="seconds"),
        "git": git_info(),
        "dry_run": args.limit is None,
        "selection": f"{len(starters)} of {len(STARTERS)} starters",
        "config": {
            "settings": settings.describe(),
            "models": {role: model_info(role, settings) for role in ("query", "answer", "grade")},
            "prompt_versions": {
                "understand": pipeline.settings().get("understand_prompt"),
                "answer": pipeline.answer_prompt,
                "grade": pipeline.settings().get("grade_prompt"),
            },
            "checks_version": CHECKS_VERSION,
            "pipeline": pipeline.settings(),
        },
        "environment": {
            "device": device_report(getattr(pipeline.embedder, "device", "cpu")),
            "versions": package_versions((*PACKAGES, *LLM_PACKAGES)),
        },
        "load_seconds": load_seconds,
        "model_load_seconds": pipeline.load_seconds,
        "memory_mb": {"after_load": after_load, "after_questions": memory_mb()},
        "usage": pipeline.recorder.summary(),
        "starters": records,
    }
    args.reports_dir.mkdir(parents=True, exist_ok=True)
    path = args.reports_dir / f"demo_{stamp(started)}.json"
    path.write_text(
        json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n"
    )
    usage = report["usage"]
    print(
        f"\n{len(records)} starters: {usage.get('calls', 0)} calls,"
        f" {usage.get('input_tokens', 0):,} input and {usage.get('output_tokens', 0):,} output"
        f" tokens, ${usage.get('cost_usd', 0.0):.4f}\nreport: {path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
