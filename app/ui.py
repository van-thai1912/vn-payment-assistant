"""The Chainlit demo: `uv run chainlit run app/ui.py`, then http://localhost:8000.

The answer pipelines (the agent and classic on one load of the index and bge-m3; no reranker)
load once at startup in a background thread, and the page shows a loading message until they are
ready. Each question runs in a worker
thread through generation.answer.answer_question, with the agent (the default since Task 10) or,
by the "Cách trả lời" setting, the one-pass classic pipeline. Its progress events become Chainlit
steps: understanding the question (with the agent's route), finding provisions, the passages the
agent added and the tool calls it made, writing the answer, checking citations and numbers (the
repair nested when one runs); then the final message: the answer with its [n] markers, the source
list built by code, the full text of each cited chunk behind its [n], a status line and a footer
with the time and cost. The texts come from app/demo.py.

Local only, and nothing stored:
- it listens on 127.0.0.1 only and refuses to start on another host; its websocket accepts only
  its own page (http://localhost:<port> or http://127.0.0.1:<port>), so neither another machine
  nor another web site open in the browser can ask questions and spend the API budget;
- it refuses to start when LITERAL_API_KEY or DATABASE_URL is set, since Chainlit would then
  store the chats; without them no data layer, Literal AI client or tracing is set up;
- its page has no links to Google Fonts or jsDelivr (Chainlit's template has them);
- no question text in logs or on disk: the query cache is read-only and the usage ledger holds
  none;
- the spend guard: no new question once the ledger passes DEMO_SPEND_CAP (default $12) or after
  30 questions in a session.
"""

from __future__ import annotations

import asyncio
import functools
import logging
import os
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    # Chainlit puts app/ at sys.path[0] while it runs this file, then pops sys.path[0]. The repo
    # root goes in behind app/, so the pop takes app/ and the root stays on the path for the
    # imports made later: the background loader imports the agent and its tools package.
    _behind_app = bool(sys.path) and Path(sys.path[0]).resolve() == ROOT / "app"
    sys.path.insert(1 if _behind_app else 0, str(ROOT))

os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

import chainlit as cl
import chainlit.server as cl_server
import psutil
from chainlit.config import config as cl_config
from chainlit.context import context as cl_context
from chainlit.input_widget import Select
from chainlit.utils import utc_now

from app.demo import (
    LOADING_TEXT,
    MODE_ITEMS,
    MODE_VALUES,
    PIPELINE_ITEMS,
    STAGE_TITLES,
    STARTERS,
    STARTERS_BY_ID,
    PipelineLoader,
    SpendGuard,
    final_message,
    is_loopback,
    loader_error_text,
    local_origins,
    pipeline_choice,
    privacy_report,
    render_stage,
    strip_external_links,
    welcome_text,
)
from generation.answer import AnswerResult, answer_question
from generation.prompts import ERROR_TEXT
from generation.settings import get_settings
from retrieval.runtime import memory_mb

log = logging.getLogger("demo")

# --- local only -------------------------------------------------------------------------------

for _name in ("LITERAL_API_KEY", "DATABASE_URL"):
    if os.environ.get(_name):
        raise SystemExit(
            f"{_name} is set: Chainlit would store the chats. The demo stores none; unset it."
        )
if not is_loopback(cl_config.run.host):
    raise SystemExit(
        f"The demo listens on 127.0.0.1 only, not {cl_config.run.host}: drop --host and"
        " CHAINLIT_HOST, so that no one else can spend the API budget."
    )
# Chainlit turns the websocket's origin check off; accept only the demo's own page.
cl_server.sio.eio.cors_allowed_origins = local_origins(cl_config.run.port)
_page = cl_server.get_html_template
cl_server.get_html_template = lambda root_path: strip_external_links(_page(root_path))

# --- the pipeline -----------------------------------------------------------------------------


def _loaded(loader: PipelineLoader) -> None:
    since_launch = time.time() - psutil.Process().create_time()
    memory = loader.memory
    if loader.error:
        log.error("pipeline not loaded after %.1f s: %s", loader.seconds, loader.error)
        return
    log.info(
        "pipeline ready in %.1f s (%.1f s after launch); memory %s MB, peak %s MB",
        loader.seconds,
        since_launch,
        memory.get("rss_mb"),
        memory.get("peak_mb"),
    )
    log.info("tracing check: %s", privacy_report())


GUARD = SpendGuard(get_settings().demo_spend_cap)
LOADER = PipelineLoader(on_done=_loaded).start()
log.info("loading the pipeline (index, bge-m3) in the background")

# --- steps ------------------------------------------------------------------------------------


class StepView:
    """Chainlit steps driven by the pipeline's on_stage events. The repair step is nested in the
    check step, which stays open until the repair ends."""

    def __init__(self) -> None:
        self.steps: dict[str, cl.Step] = {}

    async def handle(self, stage: str, state: str, data: dict[str, Any]) -> None:
        if stage not in STAGE_TITLES:
            return
        if state == "start":
            parent = self.steps.get("check") if stage == "repair" else None
            step = cl.Step(
                name=STAGE_TITLES[stage],
                type="tool",
                parent_id=parent.id if parent else None,
                show_input=False,
            )
            step.start = utc_now()
            await step.send()
            self.steps[stage] = step
            return
        step = self.steps.get(stage)
        if step is None:
            return
        step.output = render_stage(stage, data)
        if stage == "check" and data.get("repair"):
            await step.update()  # open until the repair ends
            return
        step.end = utc_now()
        await step.update()
        check = self.steps.get("check")
        if stage == "repair" and check is not None:
            check.output = f"{check.output}\n\n{render_stage('repair', data)}"
            check.end = utc_now()
            await check.update()

    async def close(self) -> None:
        for step in self.steps.values():
            if step.end is None:
                step.end = utc_now()
                await step.update()


# --- chat -------------------------------------------------------------------------------------


@cl.on_chat_start
async def start() -> None:
    cl.user_session.set("asked", 0)
    cl.user_session.set("mode", "auto")
    cl.user_session.set("pipeline", "agent")
    await cl.ChatSettings(
        [
            Select(
                id="mode",
                label="Phạm vi văn bản",
                items=MODE_ITEMS,
                initial_value="auto",
                description="Tự động: trợ lý chọn theo câu hỏi. Mọi phiên bản: để so sánh quy"
                " định trước và sau sửa đổi.",
            ),
            Select(
                id="pipeline",
                label="Cách trả lời",
                items=PIPELINE_ITEMS,
                initial_value="agent",
                description="Tác tử: hiểu câu hỏi, tìm và bổ sung điều khoản, tính bằng công cụ"
                " khi cần. Một lượt: tìm 8 đoạn rồi trả lời, như phiên bản đầu.",
            ),
        ]
    ).send()
    message = None
    if not LOADER.ready:
        message = cl.Message(content=LOADING_TEXT)
        await message.send()
        await asyncio.to_thread(LOADER.wait)
    if LOADER.error:
        content, actions = loader_error_text(LOADER.error), []
    else:
        content = welcome_text(LOADER.pipeline["agent"].metadata)
        actions = [
            cl.Action(name="starter", payload={"id": s.id}, label=s.label, tooltip=s.question)
            for s in STARTERS
        ]
    if message is None:
        await cl.Message(content=content, actions=actions).send()
    else:
        message.content, message.actions = content, actions
        await message.update()


@cl.on_settings_update
async def settings_update(settings: dict[str, Any]) -> None:
    cl.user_session.set("mode", settings.get("mode") or "auto")
    cl.user_session.set("pipeline", pipeline_choice(settings.get("pipeline")))


@cl.on_message
async def on_message(message: cl.Message) -> None:
    await ask(message.content)


@cl.action_callback("starter")
async def on_starter(action: cl.Action) -> None:
    starter = STARTERS_BY_ID.get(str(action.payload.get("id")))
    if starter is None:
        return
    await cl.Message(content=starter.question, type="user_message").send()
    # Chainlit marks a typed question as a running task, but not an action: do it here, so the
    # steps show as running and the input waits.
    await cl_context.emitter.task_start()
    try:
        await ask(starter.question)
    finally:
        await cl_context.emitter.task_end()


async def drop_previous_sources() -> None:
    """Chainlit's side panel lists every side element of the conversation: remove the previous
    answer's, so the panel shows this answer's sources only. That answer keeps its source list,
    but its [n] markers no longer open the text."""
    for element in cl.user_session.get("side_elements") or []:
        await element.remove()
    cl.user_session.set("side_elements", [])


async def ask(question: str) -> None:
    question = question.strip()
    if not question:
        return
    asked = int(cl.user_session.get("asked") or 0)
    refusal = GUARD.check(asked)
    if refusal is not None:
        await cl.Message(content=refusal).send()
        return
    cl.user_session.set("asked", asked + 1)
    await drop_previous_sources()
    if not LOADER.ready:
        await asyncio.to_thread(LOADER.wait)
    if LOADER.error:
        await cl.Message(content=loader_error_text(LOADER.error)).send()
        return
    mode = MODE_VALUES.get(str(cl.user_session.get("mode") or "auto"))
    pipeline = pipeline_choice(cl.user_session.get("pipeline"))

    loop = asyncio.get_running_loop()
    events: asyncio.Queue = asyncio.Queue()

    def on_stage(stage: str, state: str, data: dict[str, Any]) -> None:  # worker thread
        loop.call_soon_threadsafe(events.put_nowait, (stage, state, data))

    job = loop.run_in_executor(
        None,
        functools.partial(
            answer_question, question, mode=mode, pipeline=pipeline, on_stage=on_stage
        ),
    )
    view = StepView()
    try:
        while True:
            getter = asyncio.ensure_future(events.get())
            done, _ = await asyncio.wait({getter, job}, return_when=asyncio.FIRST_COMPLETED)
            if getter in done:
                await view.handle(*getter.result())
                continue
            getter.cancel()
            break
        while not events.empty():
            await view.handle(*events.get_nowait())
        result: AnswerResult = job.result()
    except asyncio.CancelledError:
        await view.close()
        raise
    except Exception as exc:  # a bug, not an API error (those come back as status "error")
        log.error("question %d failed: %s", asked + 1, type(exc).__name__)
        await view.close()
        await cl.Message(content=f"{ERROR_TEXT}\n\n❗ ({type(exc).__name__})").send()
        return
    await view.close()
    final = final_message(result, asked + 1, GUARD.per_session)
    elements = [cl.Text(name=name, content=text, display="side") for name, text in final.elements]
    message = cl.Message(content=final.content)
    await message.send()
    # One at a time, in order: Chainlit sends a message's own elements concurrently, and its side
    # panel stacks them in arrival order and takes its title from the last (the note, here).
    for element in elements:
        await element.send(for_id=message.id)
    cl.user_session.set("side_elements", elements)
    memory = memory_mb()
    log.info(
        "question %d (%s): %s, %.1f s, $%.4f, %d calls; memory %s MB, peak %s MB",
        asked + 1,
        pipeline,
        result.status,
        result.timings_ms.get("total", 0.0) / 1000.0,
        result.usage.get("cost_usd", 0.0),
        result.usage.get("calls", 0),
        memory.get("rss_mb"),
        memory.get("peak_mb"),
    )
