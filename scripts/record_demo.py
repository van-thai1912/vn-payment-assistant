"""Record docs/demo.gif: the Chainlit demo answering its starters, driven with Playwright.

Usage:
    uv run python scripts/record_demo.py                  # every starter -> docs/demo.gif
    uv run python scripts/record_demo.py --limit 1        # the first starter only (a trial)
    uv run python scripts/record_demo.py --frames-dir D   # keep the raw frames in D

- The demo: one already listening on 127.0.0.1:8000 is reused; otherwise the script starts
  `python -m chainlit run app/ui.py --headless` and stops it at the end.
- The browser: the Microsoft Edge installed on Windows (Playwright channel "msedge"), headless, at
  1000x700 in the light theme, so no browser is downloaded.
- The run: wait for the welcome message and the starter buttons, then click the starters in their
  order (app.demo.STARTERS) and wait for each final message (its footer "câu k/30"). After an
  answer, the starter's show_source opens in the side panel ([1] after p2-08) and its show_step
  is expanded (the tool calls after the installment starter p2-12, the added passages after the
  appendix starter q23).
- The frames: a screenshot every --interval seconds while the page changes. A frame that differs
  little from the last kept one is dropped, and the time between kept frames is capped, so the
  waits are cut; each finished answer is held about --hold seconds.
- The GIF: Pillow, one adaptive palette for every frame (no dithering, so the Vietnamese text stays
  sharp), optimized. Over --max-mb it retries with half the in-between frames, then without
  DROPPABLE (q30).
- Raw frames (PNG), frames.json, the page text and the server log go to --frames-dir (by default a
  new temp folder outside the repo). A report goes to eval/reports/demo_gif_{ts}.json.

Cost: the answered starters call the API through the demo (a few cents; the understand step is
cached); the out-of-scope starter is refused. The cost is read from the usage ledger.
Pillow comes with llama-index-core.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image, ImageChops, ImageStat

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:  # run as a script, only scripts/ is on sys.path
    sys.path.insert(0, str(ROOT))

HOST = "127.0.0.1"
PORT = 8000
URL = f"http://localhost:{PORT}"
VIEWPORT = {"width": 1000, "height": 700}
DROPPABLE = ("q30",)  # left out first when the GIF is over budget
OUT_PATH = ROOT / "docs" / "demo.gif"
REPORTS_DIR = ROOT / "eval" / "reports"
SERVER_START_S = 300  # bge-m3 can take two minutes to load on a busy laptop
ANSWER_TIMEOUT_S = 180


# --- frames -----------------------------------------------------------------------------------


@dataclass
class Frame:
    image: Image.Image  # RGB
    ms: int  # display time in the GIF
    segment: str  # "welcome" or a starter id
    hold: bool = False  # a finished state shown for a set time


def difference(a: Image.Image, b: Image.Image, size: tuple[int, int] = (250, 175)) -> float:
    """Mean absolute difference (0-255) of two frames, compared small and in grey."""
    small_a = a.convert("L").resize(size)
    small_b = b.convert("L").resize(size)
    return ImageStat.Stat(ImageChops.difference(small_a, small_b)).mean[0]


class FrameLog:
    """Kept frames and their display times. An in-between frame shows for the real time until
    the next kept frame, between min_ms and max_ms; a near duplicate of the last kept frame is
    dropped; a hold frame shows for exactly its hold time."""

    # Screenshots are taken with animations off, so a page that is only waiting gives the same
    # picture: a low threshold keeps each new step line and still drops the wait.
    def __init__(self, threshold: float = 0.08, min_ms: int = 150, max_ms: int = 700) -> None:
        self.threshold = threshold
        self.min_ms = min_ms
        self.max_ms = max_ms
        self.frames: list[Frame] = []
        self._kept_at: float | None = None

    def _close_last(self, now: float) -> None:
        if self.frames and not self.frames[-1].hold and self._kept_at is not None:
            elapsed = int((now - self._kept_at) * 1000)
            self.frames[-1].ms = max(self.min_ms, min(self.max_ms, elapsed))

    def add(self, image: Image.Image, segment: str, now: float) -> bool:
        """An in-between frame; False when it is a near duplicate and was dropped."""
        if self.frames and difference(image, self.frames[-1].image) < self.threshold:
            return False
        self._close_last(now)
        self.frames.append(Frame(image, self.min_ms, segment))
        self._kept_at = now
        return True

    def hold(self, image: Image.Image, segment: str, ms: int, now: float) -> None:
        """A finished state shown for `ms`; it replaces a near-duplicate last frame."""
        if self.frames and difference(image, self.frames[-1].image) < self.threshold:
            last = self.frames[-1]
            last.ms = max(last.ms, ms) if last.hold else ms
            last.hold = True
            last.image = image
        else:
            self._close_last(now)
            self.frames.append(Frame(image, ms, segment, hold=True))
        self._kept_at = now

    def finish(self, now: float) -> list[Frame]:
        self._close_last(now)
        return self.frames


def thin(frames: Sequence[Frame]) -> list[Frame]:
    """Every hold frame and every other in-between frame; a dropped frame's time goes to the
    frame before it."""
    out: list[Frame] = []
    count = 0
    for frame in frames:
        if frame.hold:
            out.append(Frame(frame.image, frame.ms, frame.segment, True))
            count = 0
            continue
        count += 1
        if count % 2 == 0 and out and out[-1].segment == frame.segment and not out[-1].hold:
            out[-1].ms += frame.ms
            continue
        out.append(Frame(frame.image, frame.ms, frame.segment))
    return out


def without(frames: Sequence[Frame], segments: Sequence[str]) -> list[Frame]:
    return [f for f in frames if f.segment not in segments]


def encode_gif(frames: Sequence[Frame], colors: int = 128) -> bytes:
    """One adaptive palette for all frames (taken from a few of them), no dithering, looped."""
    if not frames:
        raise ValueError("no frames")
    picks = [frames[i].image for i in sorted({0, len(frames) // 3, 2 * len(frames) // 3, -1})]
    width, height = picks[0].size
    sample = Image.new("RGB", (width, height * len(picks)), "white")
    for i, image in enumerate(picks):
        sample.paste(image, (0, i * height))
    palette = sample.quantize(colors=colors, method=Image.Quantize.MEDIANCUT)
    quantized = [f.image.quantize(palette=palette, dither=Image.Dither.NONE) for f in frames]
    buffer = io.BytesIO()
    quantized[0].save(
        buffer,
        format="GIF",
        save_all=True,
        append_images=quantized[1:],
        duration=[f.ms for f in frames],
        loop=0,
        optimize=True,
    )
    return buffer.getvalue()


def fit_gif(frames: Sequence[Frame], max_bytes: int, colors: int = 128) -> tuple[str, bytes, list]:
    """The first encoding within max_bytes: all frames, half the in-between frames, then without
    DROPPABLE (and half the in-between frames)."""
    attempts = [
        ("all frames", list(frames)),
        ("half the in-between frames", thin(frames)),
        (f"without {' and '.join(DROPPABLE)}", thin(without(frames, DROPPABLE))),
    ]
    sizes = []
    for label, chosen in attempts:
        data = encode_gif(chosen, colors)
        sizes.append((label, len(data)))
        if len(data) <= max_bytes:
            return label, data, chosen
    raise SystemExit(f"the GIF stays over {max_bytes:,} bytes: {sizes}")


# --- the demo server --------------------------------------------------------------------------


def port_open(host: str = HOST, port: int = PORT) -> bool:
    with socket.socket() as sock:
        sock.settimeout(0.5)
        return sock.connect_ex((host, port)) == 0


def start_server(log_path: Path) -> subprocess.Popen:
    log = log_path.open("w", encoding="utf-8")
    env = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"}
    command = [sys.executable, "-m", "chainlit", "run", "app/ui.py", "--headless"]
    proc = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, env=env)
    deadline = time.monotonic() + SERVER_START_S
    while not port_open():
        if proc.poll() is not None:
            raise SystemExit(f"the demo stopped while starting; see {log_path}")
        if time.monotonic() > deadline:
            stop_server(proc)
            raise SystemExit(f"the demo did not start in {SERVER_START_S} s; see {log_path}")
        time.sleep(1.0)
    return proc


def stop_server(proc: subprocess.Popen) -> None:
    """Stop the demo and its child processes."""
    import psutil

    try:
        parent = psutil.Process(proc.pid)
    except psutil.NoSuchProcess:
        return
    procs = [*parent.children(recursive=True), parent]
    for p in procs:
        with contextlib.suppress(psutil.NoSuchProcess):
            p.terminate()
    _, alive = psutil.wait_procs(procs, timeout=10)
    for p in alive:
        p.kill()


# --- the recording ----------------------------------------------------------------------------


class Recorder:
    def __init__(self, page: Any, log: FrameLog, interval: float) -> None:
        self.page = page
        self.log = log
        self.interval = interval

    def _shot(self) -> Image.Image:
        png = self.page.screenshot(animations="disabled", caret="hide")
        return Image.open(io.BytesIO(png)).convert("RGB")

    def snap(self, segment: str) -> None:
        self.log.add(self._shot(), segment, time.monotonic())

    def hold(self, segment: str, seconds: float) -> None:
        self.log.hold(self._shot(), segment, int(seconds * 1000), time.monotonic())

    def until(self, done: Callable[[], bool], segment: str, timeout: float) -> None:
        deadline = time.monotonic() + timeout
        while True:
            self.snap(segment)
            if done():
                return
            if time.monotonic() > deadline:
                raise SystemExit(f"timed out after {timeout} s during {segment}")
            time.sleep(self.interval)


def scroll_to(locator: Any, block: str) -> None:
    locator.evaluate(f"e => e.scrollIntoView({{block: '{block}'}})")
    time.sleep(0.3)


def ask(page: Any, rec: Recorder, starter: Any, k: int, per_session: int, hold: float) -> None:
    """Click a starter, record until its final message, then hold the answer from its question
    down, and its end when the answer is taller than the window."""
    page.get_by_role("button", name=starter.label).click()
    page.mouse.move(5, 5)  # no tooltip over the button
    footer = page.get_by_text(f"câu {k}/{per_session} của phiên này")
    rec.until(lambda: footer.count() > 0, starter.id, ANSWER_TIMEOUT_S)
    time.sleep(0.5)
    question = page.get_by_text(starter.question, exact=True).last
    scroll_to(question, "start")
    rec.hold(starter.id, hold)
    scroll_to(footer.last, "end")
    rec.hold(starter.id, hold * 0.6)


def open_source(page: Any, rec: Recorder, segment: str, name: str, hold: float) -> None:
    """Open a cited chunk in the side panel, hold it, close it."""
    page.get_by_role("link", name=name).last.click()
    panel = page.get_by_role("complementary")
    rec.until(lambda: panel.count() > 0 and panel.first.is_visible(), segment, 20)
    time.sleep(0.5)
    rec.hold(segment, hold)
    panel.first.get_by_role("button").first.click()
    time.sleep(0.5)
    rec.snap(segment)


def open_step(page: Any, rec: Recorder, segment: str, title: str, hold: float) -> None:
    """Expand a finished step of the last answer ("Đã <title>"), hold its output, collapse it."""
    step = page.get_by_text(f"Đã {title}", exact=True).last
    scroll_to(step, "start")
    step.click()
    time.sleep(0.6)
    rec.hold(segment, hold)
    step.click()
    time.sleep(0.4)
    rec.snap(segment)


def record(starters: Sequence[Any], frames_dir: Path, interval: float, hold: float) -> FrameLog:
    from playwright.sync_api import sync_playwright

    from app.demo import QUESTIONS_PER_SESSION, STAGE_TITLES

    log = FrameLog()
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="msedge", headless=True)
        context = browser.new_context(
            viewport=VIEWPORT, device_scale_factor=1, color_scheme="light", locale="vi-VN"
        )
        page = context.new_page()
        page.goto(URL)
        first = page.get_by_role("button", name=starters[0].label)
        first.wait_for(timeout=SERVER_START_S * 1000)  # the welcome message and its buttons
        time.sleep(1.0)
        rec = Recorder(page, log, interval)
        intro = page.get_by_text("trả lời câu hỏi về ví điện tử và thanh toán", exact=False)
        scroll_to(intro.first, "start")
        rec.hold("welcome", hold * 0.8)
        scroll_to(first, "end")
        rec.hold("welcome", hold * 0.5)
        for k, starter in enumerate(starters, start=1):
            ask(page, rec, starter, k, QUESTIONS_PER_SESSION, hold)
            if starter.show_step:
                open_step(page, rec, starter.id, STAGE_TITLES[starter.show_step], hold)
            if starter.show_source:
                open_source(page, rec, starter.id, starter.show_source, hold)
        (frames_dir / "page_text.txt").write_text(page.inner_text("body"), encoding="utf-8")
        browser.close()
    log.finish(time.monotonic())
    return log


# --- main -------------------------------------------------------------------------------------


def ledger_totals() -> tuple[float, int, int, int]:
    from generation.usage import read_ledger

    ok = [r for r in read_ledger() if r.status == "ok"]
    return (
        sum(r.cost_usd or 0.0 for r in ok),
        len(ok),
        sum(r.input_tokens for r in ok),
        sum(r.output_tokens for r in ok),
    )


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=OUT_PATH)
    parser.add_argument("--frames-dir", type=Path, default=None)
    parser.add_argument("--limit", type=int, default=None, help="the first N starters")
    parser.add_argument("--interval", type=float, default=0.25, help="seconds between shots")
    parser.add_argument("--hold", type=float, default=3.0, help="seconds per finished answer")
    parser.add_argument("--max-mb", type=float, default=8.0)
    parser.add_argument("--colors", type=int, default=128)
    args = parser.parse_args(argv)

    from app.demo import STARTERS
    from retrieval.runtime import git_info, now_vn, stamp

    starters = list(STARTERS[: args.limit])
    frames_dir = args.frames_dir or Path(tempfile.mkdtemp(prefix="demo_frames_"))
    frames_dir.mkdir(parents=True, exist_ok=True)
    started = now_vn()
    spent_before = ledger_totals()
    server = None if port_open() else start_server(frames_dir / "server.log")
    print("reusing the demo on port 8000" if server is None else "started the demo on port 8000")
    try:
        log = record(starters, frames_dir, args.interval, args.hold)
    finally:
        if server is not None:
            stop_server(server)
            print("stopped the demo")
    spent_after = ledger_totals()
    frames = log.frames
    for i, frame in enumerate(frames):
        frame.image.save(frames_dir / f"frame_{i:03d}_{frame.segment}.png")
    label, data, chosen = fit_gif(frames, int(args.max_mb * 2**20), args.colors)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(data)
    length_s = round(sum(f.ms for f in chosen) / 1000.0, 1)
    cost = {
        "usd": round(spent_after[0] - spent_before[0], 6),
        "calls": spent_after[1] - spent_before[1],
        "input_tokens": spent_after[2] - spent_before[2],
        "output_tokens": spent_after[3] - spent_before[3],
    }
    manifest = [
        {"file": f"frame_{i:03d}_{f.segment}.png", "ms": f.ms, "segment": f.segment, "hold": f.hold}
        for i, f in enumerate(frames)
    ]
    (frames_dir / "frames.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    report = {
        "experiment": "demo_gif",
        "timestamp": started.isoformat(timespec="seconds"),
        "git": git_info(),
        "config": {
            "viewport": VIEWPORT,
            "browser": "msedge (headless)",
            "starters": [s.id for s in starters],
            "interval_s": args.interval,
            "hold_s": args.hold,
            "colors": args.colors,
            "max_mb": args.max_mb,
            "server": "started by the script" if server is not None else "reused",
        },
        "frames_captured": len(frames),
        "encoding": label,
        "frames_in_gif": len(chosen),
        "length_s": length_s,
        "size_bytes": len(data),
        "output": args.out.relative_to(ROOT).as_posix() if args.out.is_relative_to(ROOT) else None,
        "cost": cost,
    }
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    report_path = REPORTS_DIR / f"demo_gif_{stamp(started)}.json"
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n"
    )
    print(
        f"{args.out}: {len(data) / 2**20:.2f} MB, {length_s} s, {len(chosen)} frames ({label});"
        f" API ${cost['usd']:.4f} ({cost['calls']} calls)\nframes: {frames_dir}\n"
        f"report: {report_path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
