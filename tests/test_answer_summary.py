"""The answer-evaluation README section, built from hand-made reports. No network."""

from test_answer_eval import record

from eval.answer_eval import all_metrics
from eval.answer_summary import END, START, readme_section
from eval.ragas_eval import CAVEATS, summarize_scores
from eval.summary import update_readme


def reports():
    records = [
        record("a", "lookup"),
        record("p", "partial", answerability="partial"),
        record("o", "out_of_scope", answerability="none", status="refused_by_model"),
    ]
    answers = {
        "config": {
            "models": {"answer": {"model": "claude-haiku-5-5", "effort": "medium"}},
            "prompt_versions": {"query": "q1", "answer": "a2"},
            "pipeline": {"retrieval": "hybrid_noaccent", "top_k": 8, "gate_threshold": 0.579},
        },
        "testset": {"questions": 50},
        "rescored_from": "answers_x.json",
        "metrics": all_metrics(records),
    }
    rows = [
        {
            "id": r["id"],
            "type": r["type"],
            "scores": {name: {"value": 0.5} for name in ("faithfulness", "answer_relevancy",
                       "context_precision_with_reference", "context_recall",
                       "factual_correctness")},
            "usage": {"cost_usd": 0.01},
        }
        for r in records[:2]
    ]  # fmt: skip
    judge = {"model": "claude-haiku-5-5", "effort": "low"}
    ragas = {
        "config": {"judge": judge, "ragas_version": "0.4.4"},
        "caveats": CAVEATS,
        "scores": summarize_scores(rows),
    }
    return answers, ragas


def test_section_has_the_tables_and_the_caveats_next_to_the_scores():
    answers, ragas = reports()
    text = readme_section(answers, ragas, ("answers_y.json", "ragas_z.json"))
    assert text.startswith("## Answer evaluation (test set v1)")
    assert "gate at a dense top-1 cosine of 0.579" in text and "rescored" in text
    assert "| out of scope refused: gate / model / either | 0 / 1 / 1 of 1 |" in text
    assert "| answers passing every check |" in text
    assert "| faithfulness | 0.50 | 0.50 |" in text
    table_end = text.index("| questions | 2 |")
    caveat = text.index("> **Caveat.**")
    assert 0 < caveat - table_end < 200  # right below the RAGAS table
    assert "same model as the generator" in text and "English prompts" in text
    assert "eval/reports/answers_y.json" in text and "eval/reports/ragas_z.json" in text


def test_readme_block_is_added_once_then_replaced(tmp_path):
    answers, ragas = reports()
    readme = tmp_path / "README.md"
    readme.write_text("# P\n\n## Development\n\nuv run pytest -q\n", encoding="utf-8")
    update_readme(readme_section(answers, ragas, ("a1.json", "r1.json")), readme, START, END)
    update_readme(readme_section(answers, ragas, ("a2.json", "r2.json")), readme, START, END)
    text = readme.read_text(encoding="utf-8")
    assert text.count(START) == 1 and "a2.json" in text and "a1.json" not in text
    assert text.index(END) < text.index("## Development")
