import json
from collections import Counter

import pytest

from eval.metrics import matches
from eval.retrieval import QUESTION_TYPES, TESTSET_PATH, load_questions, validate_question
from ingestion.build_index import CHUNKS_PATH

FIXED_PATH = CHUNKS_PATH.with_name("chunks_fixed.jsonl")


def test_seed_set_is_valid_with_two_questions_per_type():
    questions = load_questions(TESTSET_PATH)
    assert len(questions) == 12
    counts = Counter(q["type"] for q in questions)
    assert counts == {t: 2 for t in QUESTION_TYPES if t != "calculation"}
    assert all(q["source"] == "seed" and q["verified"] is False for q in questions)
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


@pytest.mark.parametrize("path", [CHUNKS_PATH, FIXED_PATH], ids=["structured", "fixed"])
def test_every_gold_item_matches_a_chunk(path):
    if not path.exists():
        pytest.skip(f"{path.name} is not built")
    with path.open(encoding="utf-8") as fh:
        chunks = [json.loads(line) for line in fh]
    for question in load_questions(TESTSET_PATH):
        for item in question["gold"]:
            assert any(matches(c, item) for c in chunks), (question["id"], item)
