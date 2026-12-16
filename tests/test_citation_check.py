"""Citation check and the shared reference parser, with Vietnamese examples. No network."""

from dataclasses import dataclass, field
from datetime import date

import pytest

from guardrails.citation_check import (
    check_citations,
    chunk_holds,
    names_provision,
    needs_marker,
    normalize_quote,
    parse_markers,
    split_sentences,
)
from guardrails.number_check import question_numbers
from guardrails.references import find_references, mask_references


@dataclass
class Chunk:
    n: int
    text: str
    meta: dict = field(default_factory=dict)


D26 = Chunk(
    1,
    "40/2024/TT-NHNN – Thông tư (văn bản hợp nhất) > Điều 26. Hạn mức giao dịch qua ví điện tử\n"
    "Tình trạng: đang có hiệu lực (văn bản hợp nhất); áp dụng từ 05/11/2025.\n"
    "1. Tổng hạn mức giao dịch qua các ví điện tử cá nhân của 01 khách hàng tại 01 tổ chức "
    "cung ứng dịch vụ ví điện tử tối đa là 100 (một trăm) triệu đồng Việt Nam trong một tháng.\n"
    "Ghi chú: Khoản 1 được sửa đổi theo khoản 1 Điều 10 Thông tư 41/2025/TT-NHNN, hiệu lực từ "
    "05/11/2025.",
    {"article": "26", "clause": None, "kind": "article"},
)
D24_K1 = Chunk(
    2,
    "40/2024/TT-NHNN – Thông tư > Điều 24. Liên kết ví điện tử\nTình trạng: đang có hiệu lực.\n"
    "1. Khách hàng phải liên kết ví điện tử với tài khoản đồng Việt Nam tại ngân hàng.",
    {"article": "24", "clause": "1", "kind": "clause"},
)
AMEND = Chunk(
    3,
    "41/2025/TT-NHNN – Thông tư sửa đổi > Điều 10. Sửa đổi hạn mức giao dịch\n"
    "Tình trạng: văn bản sửa đổi, bổ sung.\nSửa đổi khoản 1 và khoản 3 Điều 26 như sau.",
    {"article": "10", "clause": None, "kind": "article"},
)
PL02 = Chunk(
    4,
    "50/2024/TT-NHNN – Thông tư > Phụ lục 02. XÁC NHẬN GIAO DỊCH\nTình trạng: đang có hiệu lực.\n"
    "Giao dịch loại B: SMS OTP hoặc Voice OTP.",
    {"appendix": "02", "kind": "appendix", "part": 1},
)
CONTEXT = [D26, D24_K1, AMEND, PL02]


def rules(report):
    return [issue.rule for issue in report.issues]


# --- references -------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "pairs"),
    [
        ("theo khoản 1 Điều 26 Thông tư 40/2024/TT-NHNN", [("26", "1")]),
        ("Điều 26 khoản 3", [("26", "3")]),
        ("Điều 26, khoản 3", [("26", "3")]),
        ("khoản 2, 3 Điều 12", [("12", "2"), ("12", "3")]),
        ("khoản 2 và khoản 3 Điều 12", [("12", "2"), ("12", "3")]),
        ("Điều 21, 22", [("21", None), ("22", None)]),
        ("các Điều 16, 17, 18", [("16", None), ("17", None), ("18", None)]),
        ("từ Điều 16 đến Điều 18", [("16", None), ("17", None), ("18", None)]),
        ("điểm a, b khoản 2 Điều 26", [("26", "2")]),
        ("khoản 3 Điều 26 và Điều 27", [("26", "3"), ("27", None)]),
        ("khoản 5a Điều 9", [("9", "5a")]),
    ],
)
def test_reference_pairs(text, pairs):
    found = [pair for ref in find_references(text) for pair in ref.pairs]
    assert found == pairs


def test_two_references_in_a_row_are_kept_apart():
    refs = find_references("Điều 26, khoản 3 Điều 27")
    assert [r.pairs for r in refs] == [[("26", None)], [("27", "3")]]


def test_common_words_are_not_references():
    texts = ("chuyển vào tài khoản 20 triệu đồng", "thời điểm a", "các khoản tiền", "pháp luật")
    for text in texts:
        assert not [r for r in find_references(text) if r.pairs or r.raw.startswith("điểm")]


def test_a_sum_of_money_after_khoan_is_not_a_clause():
    """Checks c3 (Task 9): "khoản 20 triệu đồng" is a sum, so the sentence names no provision."""
    for text in ("thêm khoản 20 triệu đồng", "khoản 2.000.000 đồng", "khoản 5% lãi", "khoản 3tr"):
        assert not [r for r in find_references(text) if r.pairs or r.raw.startswith("khoản")]
    found = [pair for ref in find_references("khoản 2,3 Điều 12") for pair in ref.pairs]
    assert found == [("12", "2"), ("12", "3")]


def test_appendices_and_masking():
    [ref] = find_references("Phụ lục 01 và 02")
    assert ref.appendices == ["01", "02"]
    masked = mask_references(
        "Chương II, Mục 3, Nhóm I.1, 76/VBHN-NHNN, Thông tư 41/2025, 52/2024/NĐ-CP, 100 triệu"
    )
    assert "100 triệu" in masked
    assert not any(ch.isdigit() for ch in masked.replace("100", ""))


# --- markers and sentences --------------------------------------------------------------------


def test_marker_forms():
    assert parse_markers("a [1] b [2][3] c [4, 5] d [6-8] e [^2]") == [1, 2, 3, 4, 5, 6, 7, 8]


def test_sentence_split_keeps_markers_after_the_period_with_their_sentence():
    text = "Hạn mức là 100 triệu đồng.[1] Ví phải liên kết ngân hàng. [2]\n- Giao dịch loại B [4]."
    sentences = split_sentences(text)
    assert [s.markers for s in sentences] == [[1], [2], [4]]
    assert sentences[0].plain == "Hạn mức là 100 triệu đồng."
    assert len(split_sentences("Số tiền 100.000.000 đồng [1].")) == 1


def test_which_sentences_need_a_marker():
    assert needs_marker("Hạn mức là 100 triệu đồng.")
    assert needs_marker("Theo Luật Bảo vệ dữ liệu cá nhân, bạn có quyền được biết.")
    assert needs_marker("Quy định này nằm ở điểm b của điều đó.")
    assert needs_marker("Thông tư 41/2025 sửa đổi quy định này.")
    assert not needs_marker("Bạn nên kiểm tra tài khoản ngân hàng của mình.")
    assert not needs_marker("Các văn bản không quy định mức phí cụ thể theo pháp luật hiện hành.")
    assert not needs_marker("Đến thời điểm này, ví vẫn dùng được.")


# --- the rules --------------------------------------------------------------------------------


def test_a_clean_answer_passes():
    answer = (
        "Mỗi tháng bạn được giao dịch tối đa 100 triệu đồng qua ví điện tử theo khoản 1 Điều 26"
        " Thông tư 40/2024/TT-NHNN [1]. Ví phải liên kết với tài khoản ngân hàng [2]."
    )
    citations = [
        {"id": 1, "quote": "tối đa là 100 (một trăm) triệu đồng Việt Nam trong một tháng"},
        {"id": 2, "quote": "Khách hàng phải liên kết ví điện tử với tài khoản đồng Việt Nam"},
    ]
    report = check_citations(answer, citations, CONTEXT)
    assert report.passed, report.issues
    assert report.stats["quotes_found"] == 2 and report.stats["references_consistent"] == 1


def test_marker_out_of_range():
    report = check_citations("Hạn mức là 100 triệu đồng [9].", [{"id": 7, "quote": "x"}], CONTEXT)
    assert rules(report).count("marker_out_of_range") == 2
    assert "[9]" in report.issues[0].message


def test_quotes_are_compared_after_normalization():
    # case, old tone placement ("hoà"), extra spaces, line breaks, outer quotes
    chunk = Chunk(1, "Điều 5.\nKhách hàng được  hòa giải\ntheo thỏa thuận.", {"article": "5"})
    quote = '"KHÁCH HÀNG được hoà giải theo thoả   thuận."'
    assert check_citations("Có [1].", [{"id": 1, "quote": quote}], [chunk]).passed
    assert normalize_quote(" “Tối đa 100.000.000 đồng.” ") == "tối đa 100000000 đồng"


def test_quote_not_found():
    report = check_citations(
        "Hạn mức là 100 triệu đồng [1].", [{"id": 1, "quote": "tối đa 200 triệu đồng"}], CONTEXT
    )
    assert rules(report) == ["quote_not_found"]


def test_sentence_without_marker():
    answer = "Hạn mức là 100 triệu đồng mỗi tháng. Bạn nên hỏi tổ chức cung ứng dịch vụ."
    report = check_citations(answer, [], CONTEXT)
    assert rules(report) == ["sentence_without_marker"]
    assert report.stats["sentences_needing_marker"] == 1


def test_reference_mismatch_and_what_counts_as_consistent():
    wrong = check_citations("Theo khoản 1 Điều 26 [2], hạn mức là 100 triệu đồng.", [], CONTEXT)
    assert rules(wrong) == ["reference_mismatch"]
    # the whole-article chunk holds any of its clauses
    assert check_citations("Khoản 3 Điều 26 quy định thêm hạn mức [1].", [], CONTEXT).passed
    # an amending article whose text names "khoản 3 Điều 26"
    assert check_citations("Khoản 3 Điều 26 đã được sửa đổi [3].", [], CONTEXT).passed
    # a note line naming "khoản 1 Điều 10 Thông tư 41/2025"
    assert check_citations("Sửa đổi theo khoản 1 Điều 10 Thông tư 41/2025 [1].", [], CONTEXT).passed
    # a clause chunk holds only its own clause
    assert not check_citations("Khoản 2 Điều 24 quy định [2].", [], CONTEXT).passed
    # a list of articles must all be held
    assert not check_citations("Điều 24, 25 quy định việc này [2].", [], CONTEXT).passed


def test_appendix_references():
    assert check_citations("Giao dịch loại B dùng OTP theo Phụ lục 02 [4].", [], CONTEXT).passed
    report = check_citations("Theo Phụ lục 01, cần OTP [4].", [], CONTEXT)
    assert rules(report) == ["reference_mismatch"]


def test_chunk_holds_uses_metadata_and_text():
    assert chunk_holds(D26.meta, D26.text, "26", None)
    assert chunk_holds(D26.meta, D26.text, "26", "4")  # whole article
    assert chunk_holds(D24_K1.meta, D24_K1.text, "24", "1")
    assert not chunk_holds(D24_K1.meta, D24_K1.text, "24", "2")
    assert chunk_holds(AMEND.meta, AMEND.text, "26", "3")
    assert not chunk_holds(AMEND.meta, AMEND.text, "26", "2")
    # an amending article titled with the whole article holds any of its clauses
    whole = "41/2025 > Điều 11. Sửa đổi, bổ sung Điều 27\nTình trạng: x.\nĐiều 27 như sau."
    assert chunk_holds({"article": "11"}, whole, "27", "2")
    assert not chunk_holds({"article": "11"}, whole, "12", None)


def test_an_answer_that_cites_nothing_fails_unless_it_is_a_refusal():
    broken = check_citations("Câu hỏi nói quy định này", [], CONTEXT, answerability="full")
    assert rules(broken) == ["answer_without_marker"]
    assert check_citations("Câu hỏi nói quy định này", [], CONTEXT, answerability="partial").issues
    refusal = "Các văn bản hiện có không quy định nội dung này."
    assert check_citations(refusal, [], CONTEXT, answerability="none").passed
    assert check_citations(refusal, [], CONTEXT).passed  # answerability unknown: no rule 5


# --- marker exemption (check rules c2) --------------------------------------------------------

TODAY = date(2026, 12, 12)


def test_names_provision():
    assert names_provision("Điều 8 không quy định việc này")
    assert names_provision("Theo khoản 3, mức này không đổi")
    assert names_provision("Phụ lục 01 không nêu loại giao dịch")
    assert names_provision("Thông tư 40/2024/TT-NHNN không quy định")
    assert names_provision("Văn bản 76/VBHN-NHNN không quy định")
    assert names_provision("Luật Bảo vệ dữ liệu cá nhân áp dụng cho mọi tổ chức")
    assert not names_provision("Hôm nay là 12/12/2026")
    assert not names_provision("Các văn bản hiện có không quy định trẻ 16 tuổi")


def test_a_sentence_whose_numbers_come_from_the_question_or_today_needs_no_marker():
    exempt = question_numbers(["Con mình 16 tuổi, mở ví được không?"], TODAY)

    def check(answer, rule=exempt):
        return check_citations(answer, [], CONTEXT, exempt=rule)

    report = check("Hôm nay là 12/12/2026, nên mốc này đã qua.")
    assert report.passed
    assert report.stats["sentences_exempt"] == 1 and report.stats["sentences_needing_marker"] == 0
    assert check(
        "Các văn bản hiện có không quy định trẻ 16 tuổi có được tự mở ví hay không."
    ).passed
    # the same sentences under check rules c1 (no exemption)
    assert rules(check("Hôm nay là 12/12/2026.", rule=None)) == ["sentence_without_marker"]


@pytest.mark.parametrize(
    "sentence",
    [
        "Người chưa đủ 18 tuổi cần người đại diện.",  # a number the question does not have
        "Quy định áp dụng từ năm 2026.",  # today's year alone is not today's date
        "Trẻ 16 tuổi cần 100 triệu đồng.",  # one of two numbers is not from the question
        "Điều 8 không nói về trẻ 16 tuổi.",  # names a provision
        "Thông tư 40/2024/TT-NHNN không nói về trẻ 16 tuổi.",  # names a document
        "40/2024/TT-NHNN không nói về trẻ 16 tuổi.",  # a document number
        "Phụ lục 01 không nói về trẻ 16 tuổi.",  # an appendix
        "Ứng dụng bản v2 không được hỗ trợ.",  # a digit but no number mention
    ],
)
def test_sentences_that_still_need_a_marker(sentence):
    exempt = question_numbers(["Con mình 16 tuổi, mở ví được không?"], TODAY)
    report = check_citations(sentence, [], CONTEXT, exempt=exempt)
    assert rules(report) == ["sentence_without_marker"]
    assert report.stats["sentences_exempt"] == 0


def test_an_abbreviated_amount_in_the_typed_question_counts():
    exempt = question_numbers(["tt don hang 3tr bang tk ngan hang co bat buoc otp ko"], TODAY)
    answer = "Văn bản hiện có không quy định đơn hàng 3 triệu đồng có bắt buộc OTP hay không."
    assert check_citations(answer, [], CONTEXT, exempt=exempt).passed
