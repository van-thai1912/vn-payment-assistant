import json

import pytest
from conftest import CHUNKS, write_jsonl

import eval.kaggle as kaggle
from eval import kaggle_job
from eval.kaggle import (
    PINNED,
    REQUIREMENTS_PATH,
    check_indexes,
    lock_versions,
    requirements_text,
    stage,
)


def test_requirements_file_matches_uv_lock():
    assert REQUIREMENTS_PATH.read_text(encoding="utf-8") == requirements_text()
    versions = lock_versions()
    for name in PINNED:
        assert f"{name}=={versions[name]}" in requirements_text()
    pins = [line for line in requirements_text().splitlines() if not line.startswith("#")]
    assert not [line for line in pins if line.split("==")[0] in {"torch", "numpy", "scipy"}]


def test_stage_copies_only_the_three_dataset_files(tmp_path, monkeypatch):
    sources = {}
    for name in ("chunks.jsonl", "chunks_fixed.jsonl", "metadata.yaml"):
        sources[name] = tmp_path / "src" / name
        sources[name].parent.mkdir(exist_ok=True)
        sources[name].write_text(f"{name}\n", encoding="utf-8")
    (tmp_path / "src" / ".env").write_text("LLM_API_KEY=secret\n", encoding="utf-8")
    monkeypatch.setattr(kaggle, "DATASET_FILES", sources)
    out = tmp_path / "stage"
    digests = stage("someone", out)
    assert sorted(p.name for p in out.iterdir()) == [
        "chunks.jsonl",
        "chunks_fixed.jsonl",
        "dataset-metadata.json",
        "metadata.yaml",
    ]
    meta = json.loads((out / "dataset-metadata.json").read_text(encoding="utf-8"))
    assert meta["id"] == "someone/vn-payment-retrieval-data"
    assert set(digests) == set(sources)


def test_stage_needs_a_username(tmp_path, monkeypatch):
    monkeypatch.delenv("KAGGLE_USERNAME", raising=False)
    with pytest.raises(SystemExit):
        stage(None, tmp_path / "stage")


def test_kaggle_job_smoke_run_then_install_check(tmp_path, monkeypatch):
    data = tmp_path / "data"
    data.mkdir()
    write_jsonl(data / "chunks.jsonl", CHUNKS)
    twin = {**CHUNKS[0], "chunk_id": CHUNKS[0]["chunk_id"] + "-twin"}  # same text, other id
    write_jsonl(data / "chunks_fixed.jsonl", [*CHUNKS, twin])
    (data / "metadata.yaml").write_text(
        (kaggle.ROOT / "data" / "metadata.yaml").read_text(encoding="utf-8"), encoding="utf-8"
    )
    out = tmp_path / "out"
    code = kaggle_job.main(
        ["--smoke", "--data-dir", str(data), "--out", str(out), "--git-commit", "abc123"]
    )
    assert code == 0
    reports = list((out / "eval" / "reports").glob("retrieval_*.json"))
    assert len(reports) == 1
    report = json.loads(reports[0].read_text(encoding="utf-8"))
    assert report["git"]["commit"] == "abc123"
    assert report["job"]["smoke"] is True
    assert {c["index"] for c in report["configs"]} >= {"structured", "fixed"}
    assert (out / "metrics.json").exists()
    problems = check_indexes(out / "index", ["fixed", "structured"], out / "index" / "x.sqlite")
    assert problems and all("cache lacks" in p for p in problems)  # empty cache file given
    assert (
        check_indexes(
            out / "index", ["fixed", "structured"], out / "index" / "embedding_cache.sqlite"
        )
        == []
    )
