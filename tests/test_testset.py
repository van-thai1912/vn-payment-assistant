import json
from collections import Counter

import pytest

from eval import testset_check
from eval.metrics import flat, matches
from eval.reference_calc import expected_result
from eval.retrieval import (
    QUESTION_TYPES,
    TESTSET_P2_PATH,
    TESTSET_PATH,
    TESTSET_V2_PATH,
    TESTSET_V3_PATH,
    load_questions,
    validate_question,
)
from eval.review import coverage
from ingestion.build_index import CHUNKS_PATH
from ingestion.chunking_baseline import OVERLAP

FIXED_PATH = CHUNKS_PATH.with_name("chunks_fixed.jsonl")
# v3 is held out: these tests read it as data (allowed) and name its questions by id only.
TESTSETS = [TESTSET_PATH, TESTSET_V2_PATH, TESTSET_V3_PATH, TESTSET_P2_PATH]
TESTSET_IDS = ["v1", "v2", "v3", "p2"]
SIX_DOCUMENTS = (
    "40-2024-tt-nhnn-goc",
    "40-2024-tt-nhnn-vbhn",
    "41-2025-tt-nhnn",
    "50-2024-tt-nhnn-vbhn",
    "52-2024-nd-cp",
    "91-2025-qh15",
)


def questions_of(path):
    if not path.exists():
        pytest.skip(f"{path.name} is missing")
    return load_questions(path, allow_held_out=True)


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
    bad = [
        f"{q['id']} gold[{i}]"
        for q in questions_of(testset)
        for i, item in enumerate(q["gold"], 1)
        if not any(matches(c, item) for c in chunks)
    ]
    assert not bad, bad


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
    bad = []
    for question in questions_of(testset):
        for i, item in enumerate(question["gold"], 1):
            phrase = " ".join(item["evidence"].split())
            found = [c for c in chunks if matches(c, item) and phrase in flat[c["chunk_id"]]]
            if not found:
                bad.append(f"{question['id']} gold[{i}]")
    assert not bad, bad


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
    bad = []
    for qid, item in items:
        phrase = flat(item["evidence"])
        parts = [
            c
            for c in chunks
            if c["slug"] == item["slug"]
            and c["kind"] == "appendix"
            and c["appendix"] == item["appendix"]
        ]
        if not (
            len(phrase) < OVERLAP
            and any(phrase in flat(_body(c)) for c in parts)
            and any(phrase in flat(w["text"]) for w in windows if matches(w, item))
        ):
            bad.append(f"{qid} Phụ lục {item['appendix']}")
    assert not bad, bad


@pytest.mark.parametrize("testset", TESTSETS, ids=TESTSET_IDS)
def test_appendix_evidence_points_at_one_row_or_the_whole_appendix(testset):
    """A table appendix is chunked by row: an appendix gold's evidence must pick exactly one row
    (a group or a type), or every row when any of them answers (the dated note line is in each)."""
    if not CHUNKS_PATH.exists():
        pytest.skip("chunks.jsonl is not built")
    with CHUNKS_PATH.open(encoding="utf-8") as fh:
        chunks = [json.loads(line) for line in fh]
    bad = []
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
            if not (len(hit) == 1 or len(hit) == len(rows)):
                bad.append(f"{question['id']} Phụ lục {item['appendix']}")
    assert not bad, bad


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


# --- Task 8: test set v3 (held out) and the p2 development questions -------------------------


def _docs(questions):
    return Counter(slug for q in questions for slug in {g["slug"] for g in q["gold"]})


def test_test_set_v3_composition_and_coverage():
    questions = questions_of(TESTSET_V3_PATH)
    assert len(questions) == 60
    assert Counter(q["type"] for q in questions) == {
        "lookup": 12,
        "multi_hop": 9,
        "temporal": 8,
        "calculation": 9,
        "false_premise": 7,
        "partial": 3,
        "no_diacritics": 4,
        "out_of_scope": 8,
    }
    bad = [
        q["id"] for q in questions if q["source"] != "drafted-v3" or not q["id"].startswith("v3-")
    ]
    assert not bad, bad
    docs = _docs(questions)
    assert all(docs[slug] >= 3 for slug in SIX_DOCUMENTS), dict(docs)
    tools = Counter(q.get("expected_tool") for q in questions if q["type"] == "calculation")
    assert tools == {"check_limit": 3, "calc_installment": 3, "calc_savings_interest": 3}
    bad = [q["id"] for q in questions if q["type"] != "calculation" and "expected_tool" in q]
    assert not bad, bad  # v3's no_diacritics questions carry no tool
    bad = [q["id"] for q in questions if not all(g.get("evidence") for g in q["gold"])]
    assert not bad, bad


def test_p2_composition_and_focus():
    questions = questions_of(TESTSET_P2_PATH)
    assert len(questions) == 70
    assert Counter(q["focus"] for q in questions) == {
        "calculation": 20,
        "gate": 16,
        "false_premise": 14,
        "multi_hop": 10,
        "temporal": 5,
        "lookup": 5,
    }
    bad = [
        q["id"] for q in questions if q["source"] != "drafted-p2" or not q["id"].startswith("p2-")
    ]
    assert not bad, bad
    assert sum(q["type"] == "no_diacritics" for q in questions) == 8
    tools = [q for q in questions if "expected_tool" in q]
    assert len(tools) == 20 and all(q["focus"] == "calculation" for q in tools)
    gate = [q for q in questions if q["focus"] == "gate"]
    assert sum(q["type"] == "out_of_scope" for q in gate) == 8
    appendix_second_hop = [
        q
        for q in questions
        if q["focus"] == "multi_hop"
        and {g.get("appendix") for g in q["gold"]} >= {"01", "02"}
        or {g.get("appendix") for g in q["gold"]} >= {"03", "04"}
    ]
    assert len(appendix_second_hop) >= 4


def test_new_sets_pass_the_deterministic_checks():
    """eval.testset_check on v3 and p2: schema, gold units, evidence inside its clause, results
    recomputed, mode rules, near-duplicates. Failures are named by id and check only."""
    if not (TESTSET_V3_PATH.exists() and TESTSET_P2_PATH.exists() and CHUNKS_PATH.exists()):
        pytest.skip("v3, p2 or the chunks are missing")
    report = testset_check.run_checks([TESTSET_V3_PATH, TESTSET_P2_PATH])
    bad = [(f["path"], x["id"], x["check"]) for f in report["files"] for x in f["failures"]]
    assert not bad, bad


@pytest.mark.parametrize("path", [TESTSET_V3_PATH, TESTSET_P2_PATH], ids=["v3", "p2"])
def test_expected_results_are_the_reference_calculations(path):
    bad = [
        q["id"]
        for q in questions_of(path)
        if "expected_tool" in q
        and q["expected_result"] != expected_result(q["expected_tool"], q["expected_args"])
    ]
    assert not bad, bad
