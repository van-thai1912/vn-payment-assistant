"""The demo GIF's frame logic (scripts/record_demo.py) on synthetic images. No browser."""

import io
import random

import pytest
from PIL import Image, ImageDraw

from scripts.record_demo import (
    Frame,
    FrameLog,
    difference,
    encode_gif,
    fit_gif,
    thin,
    without,
)


def page(lines: int, size=(200, 140), seed: int | None = None) -> Image.Image:
    """A white page with `lines` dark bars standing for lines of text."""
    image = Image.new("RGB", size, "white")
    draw = ImageDraw.Draw(image)
    rng = random.Random(seed)
    for i in range(lines):
        width = 150 if seed is None else rng.randint(40, 190)
        draw.rectangle([5, 5 + i * 9, width, 9 + i * 9], fill=(40, 40, 40))
    return image


def test_difference_sees_a_new_line_but_not_a_stray_pixel():
    base = page(2)
    assert difference(base, base.copy()) == 0
    assert difference(base, page(3)) > 0.35
    stray = base.copy()
    stray.putpixel((100, 100), (230, 230, 230))
    assert difference(base, stray) < 0.35


def test_near_duplicates_are_dropped_and_long_waits_are_cut():
    log = FrameLog(threshold=0.35, min_ms=150, max_ms=700)
    assert log.add(page(1), "seed-01", now=0.0)
    assert not log.add(page(1), "seed-01", now=0.25)  # the same picture
    assert log.add(page(2), "seed-01", now=10.0)  # ten seconds of waiting shown as 0.7 s
    log.hold(page(3), "seed-01", 3000, now=10.3)
    frames = log.finish(now=11.0)
    assert [f.ms for f in frames] == [700, 300, 3000]
    assert [f.hold for f in frames] == [False, False, True]


def test_a_hold_takes_over_a_near_duplicate_last_frame():
    log = FrameLog()
    log.add(page(1), "q49", now=0.0)
    log.hold(page(1), "q49", 3000, now=0.5)
    log.hold(page(1), "q49", 1800, now=1.0)  # still the same picture: the longer hold stays
    [frame] = log.finish(now=2.0)
    assert frame.hold and frame.ms == 3000


def test_thin_keeps_every_hold_and_every_other_in_between_frame_and_the_time():
    frames = [Frame(page(i), 200, "q30") for i in range(4)] + [Frame(page(9), 3000, "q30", True)]
    thinned = thin(frames)
    assert [f.ms for f in thinned] == [400, 400, 3000]
    assert sum(f.ms for f in thinned) == sum(f.ms for f in frames)
    assert [f.segment for f in without(frames, ["q30"])] == []


def test_the_gif_keeps_every_frame_and_its_time():
    frames = [
        Frame(page(1), 300, "seed-01"),
        Frame(page(2), 3000, "seed-01", True),
        Frame(page(3), 500, "q49"),
    ]
    gif = Image.open(io.BytesIO(encode_gif(frames)))
    durations = []
    for i in range(gif.n_frames):
        gif.seek(i)
        durations.append(gif.info["duration"])
    assert gif.n_frames == 3 and durations == [300, 3000, 500]
    assert gif.info.get("loop") == 0


def test_an_oversized_gif_falls_back_to_fewer_frames():
    frames = []
    for segment in ("seed-01", "q30", "q41", "q49"):
        frames += [Frame(page(12, seed=i * 7 + len(segment)), 200, segment) for i in range(6)]
        frames.append(Frame(page(14, seed=99 + len(frames)), 3000, segment, True))
    full = len(encode_gif(frames))
    label, data, chosen = fit_gif(frames, max_bytes=10**9)
    assert label == "all frames" and len(data) == full and len(chosen) == len(frames)
    label, data, chosen = fit_gif(frames, max_bytes=full - 1)
    assert label != "all frames" and len(data) < full and len(chosen) < len(frames)
    with pytest.raises(SystemExit):
        fit_gif(frames, max_bytes=100)
