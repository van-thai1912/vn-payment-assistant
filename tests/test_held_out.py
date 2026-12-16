"""The guard on the held-out test set v3: refused by content, whatever the file is called, unless
--end-of-phase, and then only as a full run that the report marks."""

import hashlib
import json

import pytest

import eval.retrieval as er
from eval import answer_eval, gate_calibration, ragas_eval

V3_QUESTION = {
    "id": "v3-01",
    "question": "Ví điện tử của mình có được tặng điểm khi nạp tiền không?",
    "type": "lookup",
    "mode": "current",
    "gold": [{"slug": "s", "article": "1", "clause": None}],
    "gold_answer": "Trả lời.",
    "verified": False,
    "source": "drafted-v3",
}
DEV_QUESTION = {
    **V3_QUESTION,
    "id": "q99",
    "question": "Một câu hỏi phát triển khác hẳn?",
    "source": "drafted",
}


def _write(path, questions):
    lines = [json.dumps(q, ensure_ascii=False) for q in questions]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_v3_is_frozen_with_one_sha256_in_the_file_the_constant_and_claude_md():
    """Hashes only, so a failure prints no v3 question."""
    raw = er.TESTSET_V3_PATH.read_bytes()
    carriage_returns = raw.count(b"\r")
    assert carriage_returns == 0, "questions_v3.jsonl must stay LF only (.gitattributes)"
    digest = hashlib.sha256(raw).hexdigest()
    assert digest == er.TESTSET_V3_SHA256
    claude_md = (er.ROOT / "CLAUDE.md").read_text(encoding="utf-8")
    assert f"`{digest}`" in claude_md


@pytest.fixture
def canonical(tmp_path, monkeypatch):
    """A canonical v3 file in tmp_path, standing in for eval/testset/questions_v3.jsonl."""
    path = _write(tmp_path / "questions_v3.jsonl", [V3_QUESTION])
    monkeypatch.setattr(er, "TESTSET_V3_PATH", path)
    monkeypatch.setattr(er, "TESTSET_V3_SHA256", None)
    return path


def test_a_renamed_copy_is_refused_by_its_source_tag(tmp_path, canonical):
    copy = _write(tmp_path / "anything.jsonl", [V3_QUESTION])
    with pytest.raises(er.HeldOutError, match="held-out test set v3 \\(v3-01\\)"):
        er.load_questions(copy)
    assert er.load_questions(copy, allow_held_out=True)[0]["id"] == "v3-01"


def test_a_file_merging_v3_with_other_questions_is_refused(tmp_path, canonical):
    merged = _write(tmp_path / "dev_and_more.jsonl", [DEV_QUESTION, V3_QUESTION])
    with pytest.raises(er.HeldOutError) as caught:
        er.load_questions(merged)
    assert "1 question(s)" in str(caught.value) and "v3-01" in str(caught.value)
    assert "q99" not in str(caught.value)
    assert er.load_questions(_write(tmp_path / "dev.jsonl", [DEV_QUESTION]))  # no v3 question


def test_an_edited_source_tag_is_still_caught_by_the_question_text(tmp_path, canonical):
    disguised = {
        **V3_QUESTION,
        "id": "x1",
        "source": "drafted",
        "question": "  ví điện tử của mình có được tặng điểm khi nạp tiền không ",
    }
    with pytest.raises(er.HeldOutError, match="x1"):
        er.load_questions(_write(tmp_path / "x.jsonl", [disguised]))


def test_the_frozen_sha256_catches_a_byte_copy(tmp_path, monkeypatch):
    monkeypatch.setattr(er, "TESTSET_V3_PATH", tmp_path / "missing.jsonl")  # no text match
    copy = _write(tmp_path / "copy.jsonl", [DEV_QUESTION])
    monkeypatch.setattr(er, "TESTSET_V3_SHA256", hashlib.sha256(copy.read_bytes()).hexdigest())
    with pytest.raises(er.HeldOutError):
        er.load_questions(copy)


def test_load_for_run_needs_end_of_phase_and_then_a_full_run(tmp_path, canonical):
    copy = _write(tmp_path / "renamed.jsonl", [V3_QUESTION])
    with pytest.raises(SystemExit, match="end-of-phase"):
        er.load_for_run(copy, end_of_phase=False, full_run=True)
    with pytest.raises(SystemExit, match="full run"):
        er.load_for_run(copy, end_of_phase=True, full_run=False)
    questions, held = er.load_for_run(copy, end_of_phase=True, full_run=True)
    assert held and questions[0]["id"] == "v3-01"
    dev = _write(tmp_path / "dev.jsonl", [DEV_QUESTION])
    assert er.load_for_run(dev, end_of_phase=False, full_run=False)[1] is False


def test_run_commands_stop_before_loading_any_model(tmp_path, canonical):
    copy = _write(tmp_path / "renamed.jsonl", [V3_QUESTION])
    answers = tmp_path / "answers.json"
    saved = {"timestamp": "2026-12-16T10:00:00+07:00", "testset": {}, "questions": []}
    answers.write_text(json.dumps(saved), encoding="utf-8")
    calls = [
        lambda: er.main(["--testset", str(copy), "--configs", "hybrid_noaccent"]),
        lambda: er.main(["--testset", str(copy), "--end-of-phase", "--limit", "3"]),
        lambda: answer_eval.main(["--testset", str(copy), "--full"]),
        lambda: answer_eval.main(["--testset", str(copy), "--end-of-phase"]),  # a dry run
        lambda: answer_eval.main(["--testset", str(copy), "--end-of-phase", "--limit", "2"]),
        lambda: ragas_eval.main([str(answers), "--testset", str(copy), "--end-of-phase"]),
        lambda: gate_calibration.main(["--testset", str(copy), "--end-of-phase"]),
        lambda: answer_eval.main(["--rescore", str(answers), "--testset", str(copy)]),
    ]
    for call in calls:
        with pytest.raises(SystemExit) as caught:
            call()
        assert "v3" in str(caught.value)


def test_an_end_of_phase_run_is_marked_in_its_report(tmp_path, canonical, monkeypatch):
    copy = _write(tmp_path / "renamed.jsonl", [V3_QUESTION])
    written = {}

    class Stub:
        def __init__(self, *args, **kwargs):
            self.load_seconds = 0.0

    monkeypatch.setattr(er, "load_metadata", lambda path: [])
    monkeypatch.setattr(er, "Embedder", Stub)
    monkeypatch.setattr(er, "Reranker", Stub)
    monkeypatch.setattr(er, "run_eval", lambda questions, *a, **k: {"n": len(questions)})
    monkeypatch.setattr(er, "write_report", lambda report, d: written.update(report) or d)
    monkeypatch.setattr(er, "format_tables", lambda report: "")
    args = ["--testset", str(copy), "--index-root", str(tmp_path), "--end-of-phase"]
    assert er.main([*args, "--reports-dir", str(tmp_path)]) == 0
    assert written == {"n": 1, "end_of_phase": True}

    written.clear()
    monkeypatch.setattr(answer_eval, "preflight_estimate", lambda *a, **k: {
        "estimated_cost_usd": 0.0, "basis": "test"})  # fmt: skip
    monkeypatch.setattr(answer_eval, "load_pipeline", lambda *a, **k: Stub())
    monkeypatch.setattr(answer_eval, "run_answers", lambda *a, **k: ([], False))
    monkeypatch.setattr(answer_eval, "build_report", lambda *a, **k: {"questions": []})
    monkeypatch.setattr(answer_eval, "write_report", lambda report, d: written.update(report) or d)
    monkeypatch.setattr(answer_eval, "format_metrics", lambda report: "")
    assert answer_eval.main(["--testset", str(copy), "--full", "--end-of-phase"]) == 0
    assert written["end_of_phase"] is True


def test_a_development_run_carries_no_end_of_phase_mark(tmp_path, canonical, monkeypatch):
    dev = _write(tmp_path / "dev.jsonl", [DEV_QUESTION])
    written = {}
    monkeypatch.setattr(er, "load_metadata", lambda path: [])
    monkeypatch.setattr(er, "Embedder", lambda **k: None)
    monkeypatch.setattr(er, "Reranker", lambda **k: None)
    monkeypatch.setattr(er, "run_eval", lambda questions, *a, **k: {"n": len(questions)})
    monkeypatch.setattr(er, "write_report", lambda report, d: written.update(report) or d)
    monkeypatch.setattr(er, "format_tables", lambda report: "")
    er.main(["--testset", str(dev), "--index-root", str(tmp_path), "--limit", "1"])
    assert written == {"n": 1}
