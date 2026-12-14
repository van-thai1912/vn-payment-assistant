import json
from collections import Counter

import pytest

from eval.metrics import flat, matches
from eval.retrieval import (
    QUESTION_TYPES,
    TESTSET_PATH,
    TESTSET_V2_PATH,
    load_questions,
    validate_question,
)
from eval.review import coverage
from ingestion.build_index import CHUNKS_PATH
from ingestion.chunking_baseline import OVERLAP

FIXED_PATH = CHUNKS_PATH.with_name("chunks_fixed.jsonl")
TESTSETS = [TESTSET_PATH, TESTSET_V2_PATH]
TESTSET_IDS = ["v1", "v2"]


def questions_of(path):
    if not path.exists():
        pytest.skip(f"{path.name} is missing")
    return load_questions(path)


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


@pytest.mark.parametrize("testset", TESTSETS, ids=TESTSET_IDS)
@pytest.mark.parametrize("path", [CHUNKS_PATH, FIXED_PATH], ids=["structured", "fixed"])
def test_every_gold_item_matches_a_chunk(path, testset):
    if not path.exists():
        pytest.skip(f"{path.name} is not built")
    with path.open(encoding="utf-8") as fh:
        chunks = [json.loads(line) for line in fh]
    for question in questions_of(testset):
        for item in question["gold"]:
            assert any(matches(c, item) for c in chunks), (question["id"], item)


# --- test set v1 ------------------------------------------------------------------------------


def test_test_set_v1_composition_and_coverage():
    questions = load_questions(TESTSET_PATH)
    assert len(questions) == 50
    assert Counter(q["type"] for q in questions) == {
        "lookup": 12,
        "multi_hop": 8,
        "temporal": 8,
        "false_premise": 5,
        "no_diacritics": 5,
        "partial": 4,
        "out_of_scope": 8,
    }
    assert sum(q["source"] == "seed" for q in questions) == 12
    cov = coverage(questions)
    for slug in ("40-2024-tt-nhnn-vbhn", "52-2024-nd-cp", "50-2024-tt-nhnn-vbhn", "91-2025-qh15"):
        assert cov["by_doc"][slug] >= 5, slug
    assert cov["appendix_questions"] >= 3 and cov["note_questions"] >= 3
    for q in questions:
        if q["mode"] == "all":  # before/after questions cite the original and the VBHN
            assert {g["slug"] for g in q["gold"]} >= {"40-2024-tt-nhnn-goc", "40-2024-tt-nhnn-vbhn"}
        assert all(g.get("evidence") for g in q["gold"]), q["id"]


@pytest.mark.parametrize("testset", TESTSETS, ids=TESTSET_IDS)
def test_every_evidence_phrase_is_in_a_matching_chunk(testset):
    if not CHUNKS_PATH.exists():
        pytest.skip("chunks.jsonl is not built")
    with CHUNKS_PATH.open(encoding="utf-8") as fh:
        chunks = [json.loads(line) for line in fh]
    flat = {c["chunk_id"]: " ".join(c["text"].split()) for c in chunks}
    for question in questions_of(testset):
        for item in question["gold"]:
            phrase = " ".join(item["evidence"].split())
            found = [c for c in chunks if matches(c, item) and phrase in flat[c["chunk_id"]]]
            assert found, (question["id"], item)


def _body(chunk):
    """The chunk text without its breadcrumb, the note lines the chunker adds (one per amendment
    record) and, for an appendix row, the legend after them."""
    lines = chunk["text"].split("\n")
    end = chunk.get("legend_line") or len(lines)
    return "\n".join(lines[1 : end - len(chunk["amendments"])])


@pytest.mark.parametrize("testset", TESTSETS, ids=TESTSET_IDS)
def test_appendix_evidence_comes_from_the_body_and_fits_a_fixed_window(testset):
    """Appendix gold is matched on its evidence phrase: the phrase must come from the appendix
    body (fixed windows have no note lines), not from a legend, and be shorter than the window
    overlap, so that some window holds it whole."""
    if not (CHUNKS_PATH.exists() and FIXED_PATH.exists()):
        pytest.skip("chunks are not built")
    with CHUNKS_PATH.open(encoding="utf-8") as fh:
        chunks = [json.loads(line) for line in fh]
    with FIXED_PATH.open(encoding="utf-8") as fh:
        windows = [json.loads(line) for line in fh]
    items = [(q["id"], g) for q in questions_of(testset) for g in q["gold"] if g.get("appendix")]
    assert items
    for qid, item in items:
        phrase = flat(item["evidence"])
        assert len(phrase) < OVERLAP, (qid, item)
        parts = [
            c
            for c in chunks
            if c["slug"] == item["slug"]
            and c["kind"] == "appendix"
            and c["appendix"] == item["appendix"]
        ]
        assert any(phrase in flat(_body(c)) for c in parts), (qid, item)
        assert any(phrase in flat(w["text"]) for w in windows if matches(w, item)), (qid, item)


@pytest.mark.parametrize("testset", TESTSETS, ids=TESTSET_IDS)
def test_appendix_evidence_points_at_one_row_or_the_whole_appendix(testset):
    """A table appendix is chunked by row: an appendix gold's evidence must pick exactly one row
    (a group or a type), or every row when any of them answers (the dated note line is in each)."""
    if not CHUNKS_PATH.exists():
        pytest.skip("chunks.jsonl is not built")
    with CHUNKS_PATH.open(encoding="utf-8") as fh:
        chunks = [json.loads(line) for line in fh]
    for question in questions_of(testset):
        for item in question["gold"]:
            if not item.get("appendix"):
                continue
            rows = [
                c
                for c in chunks
                if c["slug"] == item["slug"]
                and c["kind"] == "appendix"
                and c["appendix"] == item["appendix"]
            ]
            hit = [c for c in rows if matches(c, item)]
            assert len(hit) == 1 or len(hit) == len(rows), (question["id"], item)


# --- test set v2 (held out) -------------------------------------------------------------------


def test_test_set_v2_composition_and_coverage():
    questions = questions_of(TESTSET_V2_PATH)
    assert len(questions) == 20
    assert Counter(q["type"] for q in questions) == {
        "lookup": 5,
        "multi_hop": 3,
        "temporal": 3,
        "false_premise": 2,
        "no_diacritics": 2,
        "partial": 2,
        "out_of_scope": 3,
    }
    assert all(q["source"] == "drafted-v2" and q["id"].startswith("v2-") for q in questions)
    assert coverage(questions)["appendix_questions"] >= 5
    for q in questions:
        if q["mode"] == "all":  # before/after questions cite the original and the VBHN
            assert {g["slug"] for g in q["gold"]} >= {"40-2024-tt-nhnn-goc", "40-2024-tt-nhnn-vbhn"}
        assert all(g.get("evidence") for g in q["gold"]), q["id"]


def _norm(text):
    return " ".join(text.lower().split()).strip(" ?.!")


def test_v2_repeats_no_v1_question():
    v1 = load_questions(TESTSET_PATH)
    seen = {_norm(q["question"]) for q in v1} | {
        _norm(q["question_accented"]) for q in v1 if q.get("question_accented")
    }
    for q in questions_of(TESTSET_V2_PATH):
        assert _norm(q["question"]) not in seen, q["id"]
        assert not q.get("question_accented") or _norm(q["question_accented"]) not in seen
    assert not {q["id"] for q in v1} & {q["id"] for q in questions_of(TESTSET_V2_PATH)}
