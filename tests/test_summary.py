from test_eval_report import QUESTIONS

from eval.retrieval import run_eval
from eval.summary import (
    END,
    END_V2,
    HELD_OUT_NOTE,
    START,
    START_V2,
    V2_FILE,
    compare_reports,
    comparison_text,
    full,
    readme_section,
    section_markers,
    update_readme,
    which_testset,
)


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


def test_a_v2_section_goes_after_v1_with_the_held_out_note(tiny_index, tmp_path):
    report = _report(tiny_index)
    readme = tmp_path / "README.md"
    readme.write_text(f"# P\n\n{START}\nv1\n{END}\n\n## Limits\n", encoding="utf-8")
    report["testset"]["path"] = V2_FILE
    label, held_out = which_testset(report)
    assert (label, held_out) == ("test set v2, held out", True)
    start, end = section_markers(held_out)
    update_readme(readme_section(report, "retrieval_v2.json"), readme, start, end, after=END)
    text = readme.read_text(encoding="utf-8")
    assert text.index(END) < text.index(START_V2) < text.index(END_V2) < text.index("## Limits")
    assert "### Retrieval evaluation (test set v2, held out)" in text and HELD_OUT_NOTE in text
    report["selection"]["best_rerank_config"] = None
    assert "The reranker configs were not run here" in readme_section(report, "r.json")


def test_before_and_after_in_two_groups():
    def config(name, ranks):
        records = [{"id": i, "type": "lookup", "gold_ranks": r} for i, r in ranks.items()]
        return {"name": name, "questions": records}

    questions = [
        {"id": "app", "gold": [{"slug": "s", "appendix": "01"}]},
        {"id": "a", "gold": [{"slug": "s", "article": "1", "clause": None}]},
        {"id": "b", "gold": [{"slug": "s", "article": "2", "clause": None}]},
    ]
    before = {"configs": [config("hybrid_noaccent", {"app": [1], "a": [2], "b": [None]})]}
    after = {"configs": [config("hybrid_noaccent", {"app": [None], "a": [2], "b": [1]})]}
    result = compare_reports(after, before, questions)
    (row,) = result["configs"]
    assert result["appendix_questions"] == ["app"]
    assert row["groups"]["appendix"]["before"]["recall@5"] == 1.0
    assert row["groups"]["appendix"]["after"]["recall@5"] == 0.0
    assert row["groups"]["other"]["n"] == 2 and row["other_moved"] == {
        "b": {"before": [None], "after": [1]}
    }
    assert row["bootstrap_other"]["recall@5"]["diff"] == 0.5
    text = comparison_text(result, ("after.json", "before.json"))
    assert "**Appendix questions (1)**" in text and "**Other in-scope questions (2)**" in text
    assert "- app: [1] → [None]" in text
