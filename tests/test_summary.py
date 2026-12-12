from test_eval_report import QUESTIONS

from eval.retrieval import run_eval
from eval.summary import END, START, full, readme_section, update_readme


def _report(tiny_index):
    index, embedder, reranker = tiny_index
    return run_eval(
        QUESTIONS,
        {"structured": index},
        embedder,
        reranker,
        git={"commit": "test", "dirty": False},
        warmup=False,
        log=lambda _: None,
    )


def test_full_markdown_has_every_table(tiny_index):
    report = _report(tiny_index)
    text = full(report, chunks={})
    for title in ("Main table", "Paired bootstrap", "by question type", "By document"):
        assert f"### {title}" in text or title in text
    assert "### Rerank budgets" in text and "### Refusal calibration" in text
    best_rerank = report["selection"]["best_rerank_config"]
    assert f"`{best_rerank}@top10_len512` | 10 | 512 |" in text


def test_readme_section_is_inserted_once_then_replaced(tiny_index, tmp_path):
    report = _report(tiny_index)
    readme = tmp_path / "README.md"
    readme.write_text(
        "# Project\n\nIntro.\n\n## Development\n\nuv run pytest -q\n", encoding="utf-8"
    )
    section = readme_section(report, "retrieval_x.json")
    update_readme(section, readme)
    first = readme.read_text(encoding="utf-8")
    assert first.index(START) < first.index("## Development")
    assert "## Retrieval evaluation (test set v1)" in first and "retrieval_x.json" in first
    update_readme(section.replace("retrieval_x.json", "retrieval_y.json"), readme)
    second = readme.read_text(encoding="utf-8")
    assert second.count(START) == 1 and second.count(END) == 1
    assert "retrieval_y.json" in second and "retrieval_x.json" not in second
    assert second.endswith("## Development\n\nuv run pytest -q\n")
