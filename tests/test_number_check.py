"""Number check, with Vietnamese examples for every rule. No network."""

from dataclasses import dataclass, field
from datetime import date

import pytest

from guardrails.number_check import (
    Mention,
    check_numbers,
    extract_numbers,
    parse_number,
    question_numbers,
)


@dataclass
class Chunk:
    n: int
    text: str
    meta: dict = field(default_factory=dict)


def kinds(text):
    return [(m.kind, m.value, m.unit) for m in extract_numbers(text)]


def one(text):
    [mention] = extract_numbers(text)
    return mention


# --- extraction -------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "value"),
    [
        ("100.000.000", 1e8),
        ("1,5", 1.5),
        ("08", 8.0),
        ("1.5", 1.5),
        ("1.000,5", 1000.5),
    ],
)
def test_parse_number(text, value):
    assert parse_number(text) == value


def test_amounts_in_every_form_are_the_same_value():
    forms = [
        "100 (một trăm) triệu đồng",
        "100 triệu đồng",
        "100 triệu",
        "100.000.000 đồng",
        "100.000.000 VND",
        "100.000.000đ",
    ]
    for text in forms:
        assert one(text) == Mention("money", 1e8, "đồng", one(text).raw), text
    assert one("1,5 tỷ đồng").value == 1.5e9
    assert one("3tr").value == 3e6
    assert one("500k").value == 5e5
    assert one("300 (ba trăm) triệu đồng").value == 3e8


def test_dates_in_every_form():
    full = (2026, 7, 1)
    for text in ("01/7/2026", "01/07/2026", "1/7/2026", "ngày 01 tháng 7 năm 2026"):
        assert one(text) == Mention("date", full, raw=one(text).raw), text
    assert one("tháng 7/2026").value == (2026, 7, None)
    assert one("tháng 7 năm 2026").value == (2026, 7, None)
    assert one("ngày 05/11").value == (None, 11, 5)
    assert one("năm 2026").value == (2026, None, None)
    assert one("từ tháng 7").value == (None, 7, None)


def test_percent_duration_count_and_bare_numbers():
    assert kinds("0,5%") == [("percent", 0.5, "%")]
    assert kinds("5 phần trăm") == [("percent", 5.0, "%")]
    assert kinds("trong 07 ngày làm việc") == [("duration", 7.0, "ngày làm việc")]
    assert kinds("sau 12 tháng") == [("duration", 12.0, "tháng")]
    assert kinds("trong 72 giờ") == [("duration", 72.0, "giờ")]
    assert kinds("tối thiểu 08 ký tự") == [("count", 8.0, "ký tự")]
    assert kinds("con 16 tuổi") == [("count", 16.0, "tuổi")]
    assert kinds("có 3 cách") == [("number", 3.0, "")]


def test_legal_references_and_document_numbers_are_not_numbers():
    text = (
        "Theo khoản 2, 3 Điều 12 và Điều 21, 22, điểm a, b khoản 2 Điều 26 Thông tư"
        " 40/2024/TT-NHNN, Thông tư 41/2025, Nghị định 52/2024/NĐ-CP, Phụ lục 02, Chương II,"
        " Mục 3, Nhóm I.1 và văn bản 76/VBHN-NHNN [1][2]."
    )
    assert extract_numbers(text) == []


def test_list_numbering_is_not_a_number():
    assert extract_numbers("(1) mở ví;\n2. liên kết tài khoản") == []


def test_footnote_and_citation_markers_are_ignored():
    assert extract_numbers("ví điện tử[^2] có hạn mức [3]") == []


# --- matching ---------------------------------------------------------------------------------

LIMIT = Chunk(
    1,
    "40/2024/TT-NHNN > Điều 26. Hạn mức\nTình trạng: đang có hiệu lực; áp dụng từ 05/11/2025.\n"
    "1. Tối đa là 100 (một trăm) triệu đồng Việt Nam trong một tháng cho 01 khách hàng.",
)
DEADLINE = Chunk(
    2,
    "50/2024/TT-NHNN > Điều 12.\nTình trạng: đang có hiệu lực.\n"
    "Trả lời khách hàng trong thời hạn 07 ngày làm việc; mật khẩu tối thiểu 08 ký tự; áp dụng"
    " từ ngày 01 tháng 7 năm 2026.",
)
CONTEXT = [LIMIT, DEADLINE]


def check(answer, question=(), today=None):
    return check_numbers(answer, CONTEXT, question, today)


def test_supported_numbers_pass():
    answer = (
        "Hạn mức là 100.000.000 đồng mỗi tháng [1], áp dụng từ 05/11/2025 [1]. Mật khẩu phải có"
        " ít nhất 8 ký tự và tổ chức trả lời trong 7 ngày làm việc, từ 01/07/2026 [2]."
    )
    report = check(answer)
    assert report.passed, report.issues
    assert report.stats == {"numbers": 5, "numbers_supported": 5}


def test_coarser_dates_are_supported_by_finer_ones_not_the_reverse():
    assert check("Quy định áp dụng từ tháng 7/2026 [2].").passed
    assert check("Quy định áp dụng từ năm 2026 [2].").passed
    assert not check("Quy định áp dụng từ 15/07/2026 [2].").passed


def test_units_must_match():
    report = check("Tổ chức phải trả lời trong 7 ngày [2].")
    assert [i.rule for i in report.issues] == ["number_not_found"]
    assert report.issues[0].detail["unit"] == "ngày"


def test_a_number_found_nowhere_fails():
    report = check("Hạn mức là 200 triệu đồng mỗi tháng [1].")
    assert not report.passed and "200 triệu đồng" in report.issues[0].message


def test_numbers_must_be_in_the_chunks_the_sentence_cites():
    assert not check("Mật khẩu tối thiểu 8 ký tự [1].").passed
    assert check("Mật khẩu tối thiểu 8 ký tự [2].").passed


def test_a_sentence_without_markers_uses_every_chunk_the_answer_cites():
    assert check("Hạn mức là 100 triệu đồng [1]. Mật khẩu tối thiểu 8 ký tự.").passed is False
    assert check("Hạn mức là 100 triệu đồng [1][2]. Mật khẩu tối thiểu 8 ký tự.").passed


def test_numbers_from_the_question_and_today_are_allowed():
    question = "Sao ví của mình mỗi tháng chỉ được giao dịch có 50 triệu vậy?"
    answer = "Không phải 50 triệu đồng: hạn mức là 100 triệu đồng mỗi tháng [1]."
    assert check(answer, [question]).passed
    assert not check(answer).passed
    assert check("Thanh toán đơn hàng 3 triệu đồng [2].", ["tt don hang 3tr"]).passed
    today = date(2026, 12, 12)
    assert check("Hôm nay là 12/12/2026, quy định đã áp dụng [1].", today=today).passed


def test_question_numbers_takes_numbers_from_the_question_and_only_todays_full_date():
    today = date(2026, 12, 12)
    exempt = question_numbers(["Con mình 16 tuổi.", "gửi tiết kiệm kỳ hạn 6 tháng"], today)
    assert exempt("trẻ 16 tuổi")
    assert exempt("kỳ hạn 6 tháng")
    assert exempt("Hôm nay là 12/12/2026")
    assert exempt("hôm nay, ngày 12 tháng 12 năm 2026")
    assert not exempt("năm 2026")  # today's year alone
    assert not exempt("từ tháng 12")  # today's month alone
    assert not exempt("18 tuổi")
    assert not exempt("16 tuổi và 100 triệu đồng")
    assert not exempt("không có con số nào")
    assert not question_numbers([], None)("16 tuổi")
