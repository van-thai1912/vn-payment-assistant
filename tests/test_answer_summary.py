"""The answer-evaluation README section, built from hand-made reports. No network."""

import json

import pytest
from test_answer_eval import record

from eval import answer_summary
from eval.answer_eval import all_metrics
from eval.answer_summary import END, START, ragas_source_note, readme_section
from eval.ragas_eval import CAVEATS, summarize_scores
from eval.summary import HELD_OUT_NOTE, update_readme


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
    assert text.startswith("### Answer evaluation, one-pass pipeline (test set v1)")
    assert "gate at a dense top-1 cosine of 0.579" in text and "rescored" in text
    assert "\nThe one-pass pipeline: claude-haiku-5-5 (effort medium" in text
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


def test_the_check_rules_and_exempt_sentences_are_shown():
    answers, ragas = reports()
    answers["checks_version"] = "c2"
    for which in ("citations_first_pass", "citations_after_repair"):
        answers["metrics"][which]["sentences_exempt"] = 5
    text = readme_section(answers, ragas, ("answers_y.json", "ragas_z.json"))
    assert "rescored with check rules c2 (same" in text
    assert "| sentences exempt: numbers only from the question or today's date | 5 | 5 |" in text


def test_a_rescore_against_the_verified_test_set_says_so():
    answers, ragas = reports()
    answers["checks_version"] = "c2"
    answers["testset"]["regolded"] = True
    text = readme_section(answers, ragas, ("answers_y.json", "ragas_z.json"))
    assert "rescored with check rules c2 against the verified test set (same" in text


def test_a_note_says_when_ragas_scored_other_answers():
    answers, ragas = reports()
    ragas["questions"] = [{"id": "a"}, {"id": "p"}]
    ragas["answers_report"] = "answers_x_rescored.json"
    answers["questions"] = [{"id": "a", "answer": "A"}, {"id": "p", "answer": "P2"}]
    scored = {"questions": [{"id": "a", "answer": "A"}, {"id": "p", "answer": "P1"}]}
    note = ragas_source_note(answers, ragas, "answers_x_rescored-c2.json", scored)
    assert note.startswith("RAGAS scored the answers of `answers_x_rescored.json`")
    assert "1 of its 2 answers differs from the ones shown now (p)" in note
    text = readme_section(answers, ragas, ("answers_x_rescored-c2.json", "r.json"), scored)
    assert "> RAGAS scored the answers of" in text  # among the caveats, below the table
    assert ragas_source_note(answers, ragas, "answers_x_rescored.json", scored) is None
    same = ragas_source_note(answers, ragas, "other.json", {"questions": answers["questions"]})
    assert same.endswith("The 2 answers RAGAS scored are the same.")


def test_a_v2_section_with_the_prompt_comparison():
    answers, ragas = reports()
    answers["testset"] = {"questions": 20, "path": "questions_v2.jsonl"}
    answers["config"]["prompt_versions"]["answer"] = "a3"
    answers["questions"] = [
        record("a", "lookup"),
        record("p", "partial", answerability="partial"),
        record("o", "out_of_scope", answerability="none", status="refused_by_model"),
    ]
    other, other_ragas = reports()
    other["questions"] = [
        record("a", "lookup", answerability="partial"),
        record("p", "partial", answerability="partial"),
        record("o", "out_of_scope", answerability="none", status="refused_by_model"),
    ]
    other["metrics"] = all_metrics(other["questions"])
    compare = (other, other_ragas, ("answers_a2.json", "ragas_a2.json"))
    text = readme_section(answers, ragas, ("answers_a3.json", "ragas_a3.json"), None, compare)
    assert text.startswith("### Answer evaluation, one-pass pipeline (test set v2, held out)")
    assert "(2 in scope, 1 out of scope)" in text
    assert "Prompt a3 against prompt a2 on the same questions" in text
    assert "| measure | prompt a3 | prompt a2 |" in text
    assert (
        "| answers labelled partial, in-scope questions that are not of type partial | 0 of 1"
        " | 1 of 1 |" in text
    )
    assert text.rstrip().endswith(HELD_OUT_NOTE)


def test_readme_sections_are_the_one_pass_pipelines_so_an_agent_report_is_refused(
    tmp_path, monkeypatch
):
    answers, ragas = reports()
    answers["config"]["pipeline"]["pipeline"] = "agent"
    text = readme_section(answers, ragas, ("a.json", "r.json"))
    assert text.startswith("### Answer evaluation, agent (test set v1)")
    paths = {"a.json": answers, "r.json": ragas}
    for name, data in paths.items():
        (tmp_path / name).write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    readme = tmp_path / "README.md"
    readme.write_text("unchanged", encoding="utf-8")
    monkeypatch.setattr(answer_summary, "README_PATH", readme)
    with pytest.raises(SystemExit, match="one-pass pipeline's sections"):
        answer_summary.main([str(tmp_path / "a.json"), str(tmp_path / "r.json"), "--readme"])
    assert readme.read_text(encoding="utf-8") == "unchanged"
