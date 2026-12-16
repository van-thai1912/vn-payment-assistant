import json

import pytest

import eval.testset_check as tc
from eval.reference_calc import expected_result
from eval.retrieval import TESTSET_PATH, load_questions
from retrieval.text_norm import nfc

V = "40-2024-tt-nhnn-vbhn"
G = "40-2024-tt-nhnn-goc"
A = "41-2025-tt-nhnn"
S = "50-2024-tt-nhnn-vbhn"

ARTICLE_26 = (
    "TT 40 > Điều 26. Hạn mức giao dịch qua ví điện tử\n"
    "1. Tổng hạn mức tối đa là 100 (một trăm) triệu đồng Việt Nam trong một tháng.\n"
    "2. (được bãi bỏ)\n"
    "3. Tổng hạn mức không vượt quá 300 (ba trăm) triệu đồng Việt Nam trong một tháng."
)
UNITS = {
    ("26", None): ARTICLE_26.split("\n", 1)[1],
    (
        "26",
        "1",
    ): "1. Tổng hạn mức tối đa là 100 (một trăm)[^22] triệu đồng Việt Nam trong một tháng.",
    (
        "26",
        "3",
    ): "3. Tổng hạn mức không vượt quá 300 (ba trăm) triệu đồng Việt Nam trong một tháng.",
}


def _chunk(chunk_id, text, kind="article", article=None, clause=None, **extra):
    return {
        "chunk_id": chunk_id,
        "slug": chunk_id.split("#")[0],
        "kind": kind,
        "article": article,
        "clause": clause,
        "appendix": extra.pop("appendix", None),
        "text": text,
        "amendments": extra.pop("amendments", []),
        **extra,
    }


ROW_A = "Giao dịch loại A – Hình thức: Mã PIN"
ROW_B = "Giao dịch loại B – Hình thức: OTP"
CHUNKS = [
    _chunk(f"{V}#d26", ARTICLE_26, article="26"),
    _chunk(f"{V}#fn50", "TT 40 > Ghi chú [50]\nCó hiệu lực từ ngày 01/01/2026.", kind="note"),
    _chunk(f"{A}#d27", "TT 41 > Điều 27. Điều khoản thi hành\n1. Có hiệu lực từ 05/11/2025.",
           article="27"),
    *[
        _chunk(f"{S}#pl02-loai-{x.lower()}",
               f"PL 02 > Giao dịch loại {x}\n{row}\nGhi chú: …\nG: giá trị",
               kind="appendix", appendix="02", appendix_row=x, legend_line=3,
               amendments=[{"source_doc": "77/2025/TT-NHNN"}])
        for x, row in (("A", ROW_A), ("B", ROW_B))
    ],
]  # fmt: skip


@pytest.fixture(autouse=True)
def parsed(monkeypatch):
    monkeypatch.setattr(tc, "parsed_units", lambda slug: UNITS if slug == V else {})


# --- text forms and similarity ----------------------------------------------------------------


def test_fold_keeps_one_character_per_character():
    text = nfc("Đồng Việt Nam, HỌC PHÍ, ví điện tử")
    folded = tc.fold(text)
    assert folded == "dong viet nam, hoc phi, vi dien tu" and len(folded) == len(text)


def test_digits_fold_so_number_swapped_templates_look_alike():
    a = {"id": "a", "question": "Mình chuyển 20 triệu sang ngân hàng khác thì thuộc loại nào?"}
    b = {"id": "b", "question": "Mình chuyển 150 triệu sang ngân hàng khác thì thuộc loại nào?"}
    assert tc.similarity(a, b) == (1.0, 1.0)
    assert tc.near_duplicate(tc.similarity(a, b))


def test_an_accented_form_is_compared_too():
    plain = {"id": "x", "question": "moi thang chuyen qua vi toi da bao nhieu",
             "question_accented": "mỗi tháng chuyển qua ví tối đa bao nhiêu"}  # fmt: skip
    other = {"id": "y", "question": "Mỗi tháng chuyển qua ví tối đa bao nhiêu?"}
    assert tc.similarity(plain, other)[0] == 1.0


def test_the_thresholds_separate_v1s_known_pairs():
    """Measured before any new question was written: seed-01 / seed-11 (one question, accented
    and not) is a near-duplicate; seed-01 / q42 (same topic, another question) is not."""
    if not TESTSET_PATH.exists():
        pytest.skip("test set v1 is missing")
    by_id = {q["id"]: q for q in load_questions(TESTSET_PATH)}
    assert tc.near_duplicate(tc.similarity(by_id["seed-01"], by_id["seed-11"]))
    assert not tc.near_duplicate(tc.similarity(by_id["seed-01"], by_id["q42"]))


def test_nearest_skips_the_question_itself():
    pool = [{"id": "a", "question": "Hạn mức ví một tháng?"},
            {"id": "b", "question": "Hạn mức ví một tháng là bao nhiêu?"},
            {"id": "c", "question": "Đăng ký kết hôn cần giấy tờ gì?"}]  # fmt: skip
    (other, score), *_ = tc.nearest(pool[0], pool)
    assert other["id"] == "b" and score[0] > 0.5


# --- gold units and evidence ------------------------------------------------------------------


def test_a_clause_must_exist_in_the_parsed_text():
    assert tc.unit_problems({"slug": V, "article": "26", "clause": "3"}, CHUNKS) == []
    (problem,) = tc.unit_problems({"slug": V, "article": "26", "clause": "7"}, CHUNKS)
    assert "no such clause" in problem  # the article chunk alone would have matched it
    assert tc.unit_problems({"slug": V, "article": "99", "clause": None}, CHUNKS)
    assert tc.unit_problems({"slug": V, "note": "fn50"}, CHUNKS) == []
    assert tc.unit_problems({"slug": V, "note": "fn99"}, CHUNKS)


def test_evidence_must_sit_inside_its_own_clause():
    good = {"slug": V, "article": "26", "clause": "1", "evidence": "tối đa là 100 (một trăm) triệu"}
    assert tc.evidence_problems(good, CHUNKS) == []  # the [^22] mark is ignored
    wrong = {**good, "clause": "3"}  # the phrase is in the chunk, but in clause 1
    (problem,) = tc.evidence_problems(wrong, CHUNKS)
    assert "inside the clause" in problem
    assert tc.evidence_problems({**good, "evidence": "không có"}, CHUNKS)


def test_appendix_evidence_comes_from_one_row_body():
    assert tc.evidence_problems({"slug": S, "appendix": "02", "evidence": ROW_B}, CHUNKS) == []
    legend = {"slug": S, "appendix": "02", "evidence": "G: giá trị"}
    assert any("row body" in p for p in tc.evidence_problems(legend, CHUNKS))
    long = {"slug": S, "appendix": "02", "evidence": "x" * 250}
    assert any("characters" in p for p in tc.evidence_problems(long, CHUNKS))


# --- calculation, modes, probes ---------------------------------------------------------------


def _calc(**extra):
    args = {"deposit": 50_000_000, "annual_rate_percent": 6, "months": 6}
    return {
        "id": "c1",
        "type": "calculation",
        "mode": "current",
        "gold": [],
        "expected_tool": "calc_savings_interest",
        "expected_args": args,
        "expected_result": expected_result("calc_savings_interest", args),
        "gold_answer": "Tiền lãi là 1.500.000 đồng (cách tính tháng/12).",
        **extra,
    }


def test_calculation_results_are_recomputed_and_stated():
    assert tc.calculation_problems(_calc()) == []
    stale = _calc(expected_result={"interest": 1, "total_at_maturity": 1, "convention": "x"})
    assert any("differs" in p for p in tc.calculation_problems(stale))
    unstated = _calc(gold_answer="Tiền lãi là 1,5 triệu đồng.")
    assert tc.calculation_problems(unstated) == ["gold_answer does not state 1.500.000"]


def test_mode_rules():
    superseded = {G, A}
    q = {"type": "temporal", "mode": "current", "gold": [{"slug": A, "article": "27"}]}
    assert "R1" in tc.mode_problems(q, superseded)[0]
    assert tc.mode_problems({**q, "mode": "all"}, superseded) == []  # one superseded text is fine
    note = {"type": "temporal", "mode": "current", "gold": [{"slug": V, "note": "fn50"}]}
    assert tc.mode_problems(note, superseded) == []
    before = {"type": "temporal", "mode": "all", "gold": [{"slug": G, "article": "26"}]}
    assert "R2" in tc.mode_problems(before, superseded)[0]
    both = {**before, "gold": [*before["gold"], {"slug": V, "article": "26"}]}
    assert tc.mode_problems(both, superseded) == []
    past = {"type": "calculation", "mode": "all", "gold": [{"slug": G, "article": "26"}]}
    assert tc.mode_problems(past, superseded) == []  # only before/after questions need both


def test_probe_hits_are_accent_free_on_syllable_boundaries():
    chunks = [
        _chunk(f"{V}#d7", "TT 40 > Điều 7\nQuy đổi theo tỷ giá các bên thỏa thuận.", article="7")
    ]
    hits = tc.probe_hits({"oos_probes": ["ty gia", "gia"]}, chunks)
    assert [(h["probe"], h["phrase"]) for h in hits] == [("ty gia", "tỷ giá"), ("gia", "giá")]
    assert tc.probe_hits({"oos_probes": ["giao"]}, chunks) == []  # not inside "giá"
    assert "«tỷ giá»" in tc.format_hits(hits)


# --- coverage, shared units, a whole file -----------------------------------------------------


def test_coverage_counts_each_document_of_a_question_once():
    questions = [
        {"type": "lookup", "gold": [{"slug": V}, {"slug": V}, {"slug": A}]},
        {"type": "out_of_scope", "gold": []},
    ]
    table = tc.coverage_table(questions, [V, A, G])
    assert table[V] == {"lookup": 1} and table[A] == {"lookup": 1} and table[G] == {}
    assert table["(no gold)"] == {"out_of_scope": 1}


def test_shared_units_follow_clauses_rows_and_notes():
    v3 = [
        {
            "id": "v3-01",
            "gold": [
                {"slug": V, "article": "26", "clause": "1"},
                {"slug": S, "appendix": "02", "evidence": ROW_B},
            ],
        }
    ]
    p2 = [{"id": "p2-01", "gold": [{"slug": V, "article": "26", "clause": None}]},
          {"id": "p2-02", "gold": [{"slug": V, "article": "26", "clause": "3"}]},
          {"id": "p2-03", "gold": [{"slug": S, "appendix": "02", "evidence": ROW_A}]},
          {"id": "p2-04", "gold": [{"slug": S, "appendix": "02", "evidence": ROW_B}]}]  # fmt: skip
    shared = tc.shared_units(v3, p2, CHUNKS)
    assert shared == [
        {"unit": f"{V} Điều 26", "development": ["p2-01"], "v3": ["v3-01"]},
        {"unit": f"{S}#pl02-loai-b", "development": ["p2-04"], "v3": ["v3-01"]},
    ]


def _question(qid, source="drafted-p2", **extra):
    return {
        "id": qid,
        "question": "Ngân hàng có phải báo trước khi đổi phí không?",
        "type": "lookup",
        "mode": "current",
        "gold": [{"slug": V, "article": "26", "clause": "1", "evidence": "tối đa là 100"}],
        "gold_answer": "Trả lời.",
        "verified": False,
        "source": source,
        **({"focus": "lookup"} if source == "drafted-p2" else {}),
        **extra,
    }


def test_a_held_out_file_is_reported_by_ids_only(tmp_path):
    oos = _question("v3-02", source="drafted-v3", type="out_of_scope", gold=[],
                    question="Tỷ giá đô la hôm nay là bao nhiêu?",
                    oos_probes=["ty gia"])  # fmt: skip
    path = tmp_path / "held.jsonl"
    rows = [_question("v3-01", source="drafted-v3"), oos]
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", "utf-8")
    chunks = [*CHUNKS, _chunk(f"{V}#d7", "TT 40 > Điều 7\nTheo tỷ giá thỏa thuận.", article="7")]
    result = tc.check_file(path, chunks, None, [], {G, A}, {})
    assert result["held_out"] and result["failures"] == []
    (warning,) = result["warnings"]
    assert warning == {"id": "v3-02", "check": "oos_probes", "hits": 1}  # no phrase, no detail
    assert "Tỷ giá" not in json.dumps(result, ensure_ascii=False)


def test_fill_writes_expected_results(tmp_path):
    path = tmp_path / "calc.jsonl"
    q = _calc(id="p2-09", source="drafted-p2", focus="calculation", verified=False,
              question="Gửi 50 triệu 6 tháng lãi 6%/năm được bao nhiêu?")  # fmt: skip
    del q["expected_result"]
    path.write_text(json.dumps(q, ensure_ascii=False) + "\n", encoding="utf-8")
    assert tc.fill_results(path) == 1
    (saved,) = load_questions(path)
    assert saved["expected_result"]["interest"] == 1_500_000
    assert list(saved)[:5] == ["id", "question", "type", "focus", "mode"]
    assert tc.fill_results(path) == 0
