import json

import pytest

from eval.metrics import matches
from eval.retrieval import QUESTION_TYPES, TESTSET_PATH, load_questions, validate_question
from ingestion.build_index import CHUNKS_PATH

FIXED_PATH = CHUNKS_PATH.with_name("chunks_fixed.jsonl")


def test_test_set_loads():
    questions = load_questions(TESTSET_PATH)
    assert questions
    assert all(q["type"] in QUESTION_TYPES for q in questions)
    assert all(not q["gold"] for q in questions if q["type"] == "out_of_scope")


def test_validation_catches_bad_questions():
    good = {
        "id": "x",
        "question": "Câu hỏi?",
        "type": "lookup",
        "mode": "current",
        "gold": [{"slug": "s", "article": "1", "clause": None}],
        "gold_answer": "...",
        "verified": False,
        "source": "seed",
    }
    assert validate_question(good) == []
    assert validate_question({**good, "type": "trivia"})
    assert validate_question({**good, "mode": "latest"})
    assert validate_question({**good, "gold": []})  # an in-scope question needs gold
    assert validate_question({**good, "type": "out_of_scope"})  # out of scope has none
    assert validate_question({**good, "gold": [{"slug": "s", "article": 1}]})  # not a string
    assert validate_question({key: v for key, v in good.items() if key != "gold_answer"})
    assert validate_question({**good, "gold_answer": " "})
    assert validate_question({**good, "source": "llm"})


GOOD = {
    "id": "x",
    "question": "Câu hỏi?",
    "type": "lookup",
    "mode": "current",
    "gold": [{"slug": "s", "article": "1", "clause": None}],
    "gold_answer": "Trả lời.",
    "verified": False,
    "source": "drafted",
}


def test_partial_is_an_in_scope_type_with_gold():
    assert validate_question({**GOOD, "type": "partial"}) == []
    assert validate_question({**GOOD, "type": "partial", "gold": []})


def test_no_diacritics_needs_an_accented_form():
    plain = {**GOOD, "type": "no_diacritics", "question": "vdt co dc ck sang tk ngan hang ko"}
    accented = "Ví điện tử có được chuyển khoản sang tài khoản ngân hàng không?"
    assert validate_question({**plain, "question_accented": accented}) == []
    assert validate_question(plain)  # missing
    assert validate_question({**plain, "question_accented": plain["question"]})  # no diacritics
    with_marks = {**plain, "question": "ví điện tử", "question_accented": accented}
    assert validate_question(with_marks)  # the question itself must have none
    assert validate_question({**GOOD, "question_accented": accented})  # other types: none


def test_review_flags_and_evidence():
    flagged = {**GOOD, "needs_attention": True, "attention_note": "Gold có thể thiếu khoản 4."}
    assert validate_question(flagged) == []
    assert validate_question({**GOOD, "needs_attention": False, "attention_note": ""}) == []
    assert validate_question({**GOOD, "needs_attention": True})  # a flag needs a note
    assert validate_question({**GOOD, "needs_attention": "yes", "attention_note": "x"})
    evidence = [{"slug": "s", "article": "1", "clause": None, "evidence": "tối đa"}]
    assert validate_question({**GOOD, "gold": evidence}) == []
    empty = [{"slug": "s", "article": "1", "clause": None, "evidence": " "}]
    assert validate_question({**GOOD, "gold": empty})


@pytest.mark.parametrize("path", [CHUNKS_PATH, FIXED_PATH], ids=["structured", "fixed"])
def test_every_gold_item_matches_a_chunk(path):
    if not path.exists():
        pytest.skip(f"{path.name} is not built")
    with path.open(encoding="utf-8") as fh:
        chunks = [json.loads(line) for line in fh]
    for question in load_questions(TESTSET_PATH):
        for item in question["gold"]:
            assert any(matches(c, item) for c in chunks), (question["id"], item)
