import csv

import pytest

from eval.review import (
    CSV_COLUMNS,
    apply_verdicts,
    excerpt,
    flag_missed,
    flag_oos,
    nearest_cell,
    read_csv,
    review_rows,
    write_csv,
)

V = "40-2024-tt-nhnn-vbhn"


def _chunk(chunk_id, text, kind="article", article=None, clause=None, appendix=None):
    return {
        "chunk_id": chunk_id,
        "slug": chunk_id.split("#")[0],
        "doc_id": "40/2024/TT-NHNN",
        "kind": kind,
        "article": article,
        "clause": clause,
        "appendix": appendix,
        "text": text,
    }


LIMIT_TEXT = (
    "1. Tổng hạn mức giao dịch qua các ví điện tử cá nhân của 01 khách hàng tại 01 tổ chức"
    " cung ứng dịch vụ ví điện tử tối đa là 100 (một trăm) triệu đồng Việt Nam trong một tháng."
)
CHUNKS = [
    _chunk(
        f"{V}#d26", f"TT 40 > Điều 26. Hạn mức giao dịch qua ví điện tử\n{LIMIT_TEXT}", article="26"
    ),
    _chunk(f"{V}#d24", "TT 40 > Điều 24. Liên kết ví\n1. Phải liên kết ví.", article="24"),
    _chunk(f"{V}#fn50", "TT 40 > Ghi chú [50]\nCó hiệu lực từ ngày 05/11/2025.", kind="note"),
]


def _question(qid, qtype="lookup", gold=None, **extra):
    gold = [{"slug": V, "article": "26", "clause": "1"}] if gold is None else gold
    return {
        "id": qid,
        "question": "Câu hỏi?",
        "type": qtype,
        "mode": "current",
        "gold": gold,
        "gold_answer": "Trả lời.",
        "verified": False,
        "source": "drafted",
        **extra,
    }


def _report(records, name="hybrid_noaccent"):
    return {"configs": [{"name": name, "questions": records}]}


def _record(qid, ranks, top):
    return {"id": qid, "gold_ranks": ranks, "top": [{"chunk_id": c, "score": 0.5} for c in top]}


# --- excerpts ---------------------------------------------------------------------------------


def test_excerpt_starts_at_the_evidence_and_is_cut_at_a_word():
    item = {"slug": V, "article": "26", "clause": "1", "evidence": "tối đa là 100 (một trăm)"}
    assert excerpt(item, CHUNKS).startswith("tối đa là 100 (một trăm) triệu đồng")
    short = excerpt(item, CHUNKS, limit=40)
    assert len(short) <= 40 and short.endswith("…") and not short[:-1].endswith(" ")
    no_evidence = {"slug": V, "article": "26", "clause": None}
    assert excerpt(no_evidence, CHUNKS).startswith("1. Tổng hạn mức")  # no breadcrumb
    assert "no chunk" in excerpt({"slug": V, "article": "99", "clause": None}, CHUNKS)


# --- pre-review flags -------------------------------------------------------------------------


def test_flag_marks_questions_without_a_gold_unit_in_the_top_5():
    two_gold = [
        {"slug": V, "article": "26", "clause": "1"},
        {"slug": V, "article": "24", "clause": None},
    ]
    questions = [
        _question("a", gold=two_gold),
        _question("b", gold=two_gold),
        _question("c", attention_note="Gold có thể thiếu khoản 4."),
        _question("oos", qtype="out_of_scope", gold=[]),
    ]
    report = _report(
        [
            _record("a", [None, 7], ["x", "y", "z"]),  # missed: flagged
            _record("b", [3, None], ["x", "y", f"{V}#d26"]),  # one unit in the top 5
            _record("c", [None], ["p", "q", "r"]),
            _record("oos", [], ["x"]),
        ]
    )
    assert flag_missed(questions, report) == ["a", "c"]
    flagged = {q["id"]: q for q in questions}
    assert flagged["a"]["needs_attention"] is True
    assert "gold ranks [None, 7]; top 3: x, y, z" in flagged["a"]["attention_note"]
    assert flagged["c"]["attention_note"].startswith("Gold có thể thiếu khoản 4. | Pre-review")
    assert "needs_attention" not in flagged["b"] and "needs_attention" not in flagged["oos"]
    with pytest.raises(SystemExit):
        flag_missed(questions, report, config="dense")


# --- the review CSV ---------------------------------------------------------------------------


def test_review_rows_put_flagged_questions_first_and_mark_gold_in_the_top_3():
    questions = [
        _question("a"),
        _question(
            "b",
            qtype="no_diacritics",
            question_accented="mỗi tháng chuyển tối đa bao nhiêu",
            needs_attention=True,
            attention_note="xem lại",
        ),
    ]
    questions[1]["question"] = "moi thang chuyen toi da bao nhieu"
    report = _report(
        [_record("a", [1], [f"{V}#d26", f"{V}#d24"]), _record("b", [None], [f"{V}#fn50"])]
    )
    rows = review_rows(questions, report, CHUNKS)
    assert [r["id"] for r in rows] == ["b", "a"]
    flagged, plain = rows
    assert (
        flagged["question"]
        == "moi thang chuyen toi da bao nhieu\n(có dấu) mỗi tháng chuyển tối đa bao nhiêu"
    )
    assert flagged["needs_attention"] == "yes" and flagged["local_top2"] == ""
    assert plain["local_top1"] == f"★ {V}#d26 — Điều 26. Hạn mức giao dịch qua ví điện tử"
    assert plain["local_top2"] == f"{V}#d24 — Điều 24. Liên kết ví"
    assert plain["gold_units"] == f"[1] {V}, Điều 26, khoản 1"
    assert plain["verdict"] == "" and plain["note"] == ""


TRICKY = {
    "id": "q1",
    "question": 'Chuyển 20 triệu, "gấp", có sao không?\n(có dấu) dòng hai',
    "gold_excerpt": "[1] tối đa là 100 (một trăm) triệu đồng; điểm đ, khoản 2",
    "verdict": "fix",
    "note": 'Sửa gold: thêm khoản 4, bỏ "điểm a"',
}


def _rows():
    rows = [{column: "" for column in CSV_COLUMNS} for _ in range(2)]
    rows[0].update(TRICKY)
    rows[1].update({"id": "q2", "verdict": "ok"})
    return rows


def test_csv_round_trip_keeps_vietnamese_quotes_commas_and_line_breaks(tmp_path):
    path = write_csv(_rows(), tmp_path / "review.csv")
    assert path.read_bytes().startswith(b"\xef\xbb\xbf")  # BOM: Excel reads UTF-8
    back = read_csv(path)
    assert back == _rows()


def test_csv_saved_by_excel_with_semicolons_still_reads(tmp_path):
    path = tmp_path / "excel.csv"
    with path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_COLUMNS, delimiter=";")
        writer.writeheader()
        writer.writerows(_rows())
    assert read_csv(path) == _rows()


def test_csv_in_another_encoding_stops_with_a_message(tmp_path):
    path = tmp_path / "ansi.csv"
    path.write_bytes("id,verdict,note\nq1,ok,Đúng\n".encode("cp1258"))  # Excel's ANSI save
    with pytest.raises(SystemExit, match="CSV UTF-8"):
        read_csv(path)


def test_apply_verdicts_sets_verified_only_for_ok():
    questions = [_question(i) for i in ("q1", "q2", "q3")]
    rows = [
        {"id": "q1", "verdict": "OK ", "note": ""},
        {"id": "q2", "verdict": "drop", "note": "trùng ý với q1"},
        {"id": "q3", "verdict": "", "note": ""},
        {"id": "q9", "verdict": "ok", "note": ""},
    ]
    result = apply_verdicts(questions, rows)
    assert [q["verified"] for q in questions] == [True, False, False]
    assert [r["id"] for r in result["drop"]] == ["q2"]
    assert [r["id"] for r in result["missing"]] == ["q3"]
    assert [r["id"] for r in result["unknown"]] == ["q9"]


# --- table appendices and a subset of questions -----------------------------------------------

S = "50-2024-tt-nhnn-vbhn"


def _row(chunk_id, text, row, name):
    return {
        **_chunk(chunk_id, text, kind="appendix", appendix="02"),
        "appendix_row": row,
        "appendix_row_name": name,
    }


ROWS = [
    _row(f"{S}#pl02-loai-a", "PL 02 > Giao dịch loại A\nGiao dịch loại A – Hình thức: PIN", "A",
         "Giao dịch loại A"),
    _row(f"{S}#pl02-loai-b", "PL 02 > Giao dịch loại B\nGiao dịch loại B – Hình thức: OTP", "B",
         "Giao dịch loại B"),
]  # fmt: skip


def test_appendix_units_name_the_rows_their_evidence_matches():
    one = {"slug": S, "appendix": "02", "evidence": "Giao dịch loại B – Hình thức: OTP"}
    every = {"slug": S, "appendix": "02", "evidence": "Hình thức:"}
    questions = [_question("t", gold=[one, every])]
    report = _report([_record("t", [1, 1], [f"{S}#pl02-loai-b"])])
    (row,) = review_rows(questions, report, ROWS)
    assert row["gold_units"].split("\n") == [
        f"[1] {S}, Phụ lục 02 (Giao dịch loại B)",
        f"[2] {S}, Phụ lục 02 (cả 2 dòng)",
    ]


def test_review_rows_can_keep_only_some_questions():
    questions = [_question("a"), _question("b"), _question("c")]
    report = _report([_record(q, [1], [f"{V}#d26"]) for q in "abc"])
    rows = review_rows(questions, report, CHUNKS, ids=["c", "a"])
    assert [r["id"] for r in rows] == ["a", "c"]
    with pytest.raises(SystemExit):
        review_rows(questions, report, CHUNKS, ids=["zz"])


# --- Task 8: sheets without a retrieval run, calculation and probe columns ---------------------


def test_a_sheet_without_a_report_has_no_retrieval_columns():
    calc = _question(
        "c1",
        qtype="calculation",
        gold=[],
        expected_tool="calc_savings_interest",
        expected_args={"deposit": 50_000_000, "annual_rate_percent": 6, "months": 6},
        expected_result={"interest": 1_500_000, "total_at_maturity": 51_500_000,
                         "convention": "months/12"},
    )  # fmt: skip
    rows = review_rows([_question("a"), calc], None, CHUNKS)
    assert all("local_top1" not in row for row in rows)
    plain, tool = rows
    assert plain["gold_chunks"] == f"[1] {V}#d26"
    assert tool["expected_tool"] == "calc_savings_interest" and plain["expected_tool"] == ""
    assert '"months": 6' in tool["expected_args"]
    assert '"interest": 1500000' in tool["expected_result"]


def test_probe_hits_flag_a_question_for_review_without_changing_it():
    oos = _question("o1", qtype="out_of_scope", gold=[], oos_probes=["han muc", "khong co dau"])
    before = dict(oos)
    assert flag_oos([oos], CHUNKS) == ["o1"]
    assert oos["needs_attention"] is True
    assert oos["attention_note"].startswith("OOS probe hits (review aid): han muc → ")
    assert "«Hạn mức»" in oos["attention_note"]
    assert {
        k: v for k, v in oos.items() if k not in ("needs_attention", "attention_note")
    } == before
    note = oos["attention_note"]
    assert flag_oos([oos], CHUNKS) == ["o1"] and oos["attention_note"] == note  # once only
    (row,) = review_rows([oos], None, CHUNKS)
    assert row["oos_probes"] == "han muc\nkhong co dau"
    assert row["oos_probe_hits"].startswith(f"han muc → {V}#d26 «Hạn mức»")
    clean = _question("o2", qtype="out_of_scope", gold=[], oos_probes=["khong co dau"])
    assert flag_oos([clean], CHUNKS) == [] and "needs_attention" not in clean


def test_a_v3_neighbour_shows_its_id_only_outside_v3s_own_sheet():
    v3 = {
        "id": "v3-07",
        "question": "Hạn mức ví một tháng tối đa là bao nhiêu tiền?",
        "source": "drafted-v3",
        "_file": "questions_v3.jsonl",
    }
    dev = _question("p2-01", source="drafted-p2", focus="lookup")
    dev["question"] = "Hạn mức ví mỗi tháng tối đa là bao nhiêu?"
    cell = nearest_cell(dev, [v3])
    assert cell.startswith("v3-07 (questions_v3.jsonl) ") and "Hạn mức" not in cell
    own = {**v3, "id": "v3-08"}
    assert nearest_cell(own, [v3]).endswith(": Hạn mức ví một tháng tối đa là bao nhiêu tiền?")
    (row,) = review_rows([dev], None, CHUNKS, pool=[v3])
    assert row["focus"] == "lookup" and row["nearest"] == cell


def test_write_csv_keeps_the_columns_of_its_rows(tmp_path):
    rows = review_rows([_question("a")], None, CHUNKS)
    path = write_csv(rows, tmp_path / "v3.csv")
    header = path.read_text(encoding="utf-8-sig").splitlines()[0].split(",")
    assert header == list(rows[0]) and "local_top1" not in header
    assert read_csv(path)[0]["id"] == "a"
