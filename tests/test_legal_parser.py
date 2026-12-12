import pytest

from ingestion.legal_parser import (
    clean_body_lines,
    fold_for_matching,
    join_lines,
    parse_application_dates,
    parse_document,
    parse_footnote_head,
)


def page(number, *blocks, footnotes=()):
    """One page in the extract format: blocks between blank lines, then the footnote area."""
    text = f"<<<PAGE {number}>>>\n" + "\n\n".join(blocks)
    if footnotes:
        text += "\n\n<<<FOOTNOTES>>>\n" + "\n\n".join(footnotes)
    return text + "\n"


def parse(*pages):
    return parse_document("".join(pages), {"slug": "x", "doc_id": "1/2024/TT-NHNN", "title": "T"})


def nodes(tree):
    for node in tree:
        yield node
        yield from nodes(node["children"])


def by_id(parsed):
    return {node["id"]: node for node in nodes(parsed["tree"])}


def footnote(parsed, number):
    return next(f for f in parsed["footnotes"] if f["number"] == number)


def end(article):
    """A closing article: the body ends at its "./."."""
    return f"Điều {article}. Tổ chức thực hiện\n\nThông tư này có hiệu lực thi hành./."


# --- page clean-up ----------------------------------------------------------------------------


def test_leading_run_of_page_numbers_and_cong_bao_header_is_removed():
    lines = ["74", "74", " 74", "CÔNG BÁO/Số 885 + 886/Ngày 01-8-2024", "", "Điều 1. X", "74"]
    assert clean_body_lines(lines) == ["Điều 1. X", "74"]  # only the leading run goes
    assert clean_body_lines(["CÔNG BÁO/Số 206/Ngày 12-04-2026", " 81", "x"]) == ["x"]


def test_a_table_row_after_the_page_number_is_kept():
    assert clean_body_lines(["75", "1", "STT"]) == ["1", "STT"]


def test_punctuation_only_lines_are_dropped():
    assert clean_body_lines(["]", "Lê Minh Khái", "……………", "(1)"]) == ["Lê Minh Khái", "(1)"]


def test_wrapped_document_numbers_are_joined_without_a_space():
    assert join_lines(["Thông tư số 41/2025/TT-", "NHNN sửa đổi"]) == (
        "Thông tư số 41/2025/TT-NHNN sửa đổi"
    )
    assert join_lines(["Nghị định số 13/2023/", "NĐ-CP ngày"]) == "Nghị định số 13/2023/NĐ-CP ngày"
    assert join_lines(["(Straight-", "Through)", "  b  "]) == "(Straight- Through) b"


def test_fold_for_matching_normalises_tone_placement_and_case():
    assert fold_for_matching("CỘNG HOÀ XÃ HỘI") == fold_for_matching("Cộng hòa xã hội")
    assert fold_for_matching("Thuý") == "thúy"


# --- footnotes --------------------------------------------------------------------------------


def test_footnote_area_with_continuation_on_the_next_page():
    parsed = parse(
        page(
            1,
            "THÔNG TƯ",
            "Điều 1. Phạm vi điều chỉnh",
            "Thông tư này quy định về ví điện tử[^1].",
            footnotes=[
                "[^1] Điều này được sửa đổi theo quy định tại Điều 3 của Thông tư số 41/2025/TT-\n"
                "NHNN, có hiệu lực kể từ ngày 05/11/2025.",
                "“Căn cứ Luật A;",
            ],
        ),
        page(
            2,
            "Điều 2. Đối tượng áp dụng",
            "Ngân hàng[^2].",
            end(3),
            footnotes=["Căn cứ Luật B.”", "[^2] Điều này được bãi bỏ."],
        ),
    )
    first, second = footnote(parsed, 1), footnote(parsed, 2)
    assert first["text"].split("\n") == [
        "Điều này được sửa đổi theo quy định tại Điều 3 của Thông tư số 41/2025/TT-NHNN,"
        " có hiệu lực kể từ ngày 05/11/2025.",
        "“Căn cứ Luật A;",
        "Căn cứ Luật B.”",
    ]
    assert first["continued"] is True and first["pages"] == [1, 2]
    assert first["unit"] == "d1" and second["unit"] == "d2"
    assert first["source_doc"] == "41/2025/TT-NHNN"
    assert second["continued"] is False and second["action"] == "bãi bỏ"
    assert by_id(parsed)["d1"]["text"] == "Thông tư này quy định về ví điện tử."


@pytest.mark.parametrize(
    ("head", "expected"),
    [
        (
            "Khoản này được sửa đổi theo quy định tại khoản 1 Điều 10 của Thông tư số"
            " 41/2025/TT-NHNN sửa đổi, bổ sung một số điều của Thông tư số 40/2024/TT-NHNN quy"
            " định về hoạt động cung ứng dịch vụ trung gian thanh toán, có hiệu lực kể từ ngày"
            " 05/11/2025.",
            ("sửa đổi", "Khoản", "khoản 1 Điều 10", "41/2025/TT-NHNN", "Thông tư", "2025-11-05"),
        ),
        (
            "Điểm này được bãi bỏ theo quy định tại khoản 2 Điều 1 của Thông tư số 41/2025/TT-"
            " NHNN, có hiệu lực kể từ ngày 19/5/2026.",
            ("bãi bỏ", "Điểm", "khoản 2 Điều 1", "41/2025/TT-NHNN", "Thông tư", "2026-05-19"),
        ),
        (
            "Khoản này được sửa đổi, bổ sung theo quy định tại Khoản 1 Điều 19 của Nghị định số"
            " 52/2024/NĐ-CP, có hiệu lực thi hành kể từ ngày 01 tháng 3 năm 2026.",
            (
                "sửa đổi, bổ sung",
                "Khoản",
                "khoản 1 Điều 19",
                "52/2024/NĐ-CP",
                "Nghị định",
                "2026-03-01",
            ),
        ),  # fmt: skip
        (
            "Khoản này được bổ sung quy định tại Điều 9 của Thông tư số 77/2025/TT-NHNN, có hiệu"
            " lực kể từ ngày 01/3/2026.",
            ("bổ sung", "Khoản", "Điều 9", "77/2025/TT-NHNN", "Thông tư", "2026-03-01"),
        ),
        (
            "Phụ lục này được thay thế theo quy định tại Điều 10 của Thông tư số 77/2025/TT-NHNN"
            " sửa đổi, bổ sung một số điều của Thông tư số 50/2024/TT-NHNN.",
            ("thay thế", "Phụ lục", "Điều 10", "77/2025/TT-NHNN", "Thông tư", None),
        ),
        (
            "Điều 26 và Điều 27 của Thông tư số 41/2025/TT-NHNN, có hiệu lực kể từ ngày 05/11/2025"
            " quy định như sau:",
            (None, None, None, "41/2025/TT-NHNN", "Thông tư", "2025-11-05"),
        ),
        (
            "Khoản này được sửa đổi theo quy định tại Điều 2 của Thông tư số 1/2026/TT-NHNN, có"
            " hiệu lực kể từ ngày 31/02/2026.",
            ("sửa đổi", "Khoản", "Điều 2", "1/2026/TT-NHNN", "Thông tư", None),  # no 31 February
        ),
    ],
)
def test_parse_footnote_head(head, expected):
    result = parse_footnote_head(head)
    keys = ("action", "scope", "source_provision", "source_doc", "source_doc_type")
    assert (*(result[k] for k in keys), result["effective_date"]) == expected


# --- paragraphs and page breaks -------------------------------------------------------------


def test_paragraph_continues_on_the_next_page():
    wrapped = "2. Phối hợp với các Vụ, Cục, đơn vị có liên quan thuộc Ngân hàng Nhà nước, Bộ"
    parsed = parse(
        page(1, "Điều 1. Phạm vi", "1. Tổ chức cung ứng dịch vụ phải"),
        page(2, "thực hiện đúng quy định.", wrapped),
        page(3, "Công an, các cơ quan liên quan.", end(2)),
    )
    clauses = by_id(parsed)
    assert clauses["d1-k1"]["text"] == "1. Tổ chức cung ứng dịch vụ phải thực hiện đúng quy định."
    assert (clauses["d1-k1"]["page_start"], clauses["d1-k1"]["page_end"]) == (1, 2)
    assert clauses["d1-k2"]["text"] == wrapped + " Công an, các cơ quan liên quan."
    (join,) = parsed["capital_joins"]
    assert join["page"] == 3 and join["after"] == "Công an, các cơ quan liên quan."


def test_wrapped_lines_in_separate_blocks_on_one_page_are_joined():
    # PyMuPDF often puts each wrapped line in its own block.
    parsed = parse(
        page(
            1,
            "Điều 1. Phạm vi",
            "1. Phạm vi điều chỉnh",  # a short title line: the next block is a new paragraph
            "Thông tư này quy định về ví điện tử.",
            "2. Tổ chức đề nghị theo quy định tại khoản 2 Điều 24 Nghị định số 52/2024/NĐ-CP,"
            " Vụ Thanh toán có văn bản gửi lấy ý kiến của các",
            "Vụ, Cục, đơn vị có liên quan thuộc Ngân hàng Nhà nước;",  # after a full-width line
            "a) Thực hiện lệnh thanh toán của chủ ví điện tử sau khi đã kiểm",
            "tra tính hợp lệ;",  # lowercase: always a continuation
            end(2),
        )
    )
    units = by_id(parsed)
    assert units["d1-k1"]["text"] == "1. Phạm vi điều chỉnh\nThông tư này quy định về ví điện tử."
    assert units["d1-k2"]["text"].endswith("ý kiến của các Vụ, Cục, đơn vị có liên quan thuộc"
                                           " Ngân hàng Nhà nước;")  # fmt: skip
    assert units["d1-k2-a"]["text"] == (
        "a) Thực hiện lệnh thanh toán của chủ ví điện tử sau khi đã kiểm tra tính hợp lệ;"
    )


def test_no_join_after_closing_punctuation_a_heading_or_before_a_unit():
    parsed = parse(
        page(1, "Điều 1. Xử lý giao dịch"),
        page(2, "Tổ chức chủ trì xây dựng quy trình:", "a) Kiểm tra hồ sơ; hoặc"),
        page(3, "(ii) Đối chiếu dữ liệu;", "b) Lưu trữ"),
        page(4, "c) Báo cáo.", end(2)),
    )
    units = by_id(parsed)
    assert units["d1"]["title"] == "Xử lý giao dịch"
    assert units["d1"]["text"] == "Tổ chức chủ trì xây dựng quy trình:"
    assert units["d1-a"]["text"] == "a) Kiểm tra hồ sơ; hoặc\n(ii) Đối chiếu dữ liệu;"
    assert units["d1-b"]["text"] == "b) Lưu trữ"
    assert units["d1-c"]["text"] == "c) Báo cáo."
    assert parsed["capital_joins"] == []


def test_article_title_wrapping_into_a_new_block_stays_in_the_title():
    parsed = parse(page(1, "Điều 1. Các biện pháp đảm bảo an toàn khi cung ứng dịch vụ ví điện"),
                   page(2, "tử cho khách hàng", "Nội dung.", end(2)))  # fmt: skip
    assert by_id(parsed)["d1"]["title"] == (
        "Các biện pháp đảm bảo an toàn khi cung ứng dịch vụ ví điện tử cho khách hàng"
    )


# --- headings ---------------------------------------------------------------------------------


def test_headings_with_leading_space_wrapped_title_and_marker():
    parsed = parse(
        page(
            1,
            "Điều 1. Phạm vi",
            "Nội dung.",
            " Điều 2. Hợp đồng hoặc thỏa thuận giữa tổ chức cung ứng dịch vụ\n"
            "trung gian thanh toán và ngân hàng hợp tác",
            "Nội dung.",
            "Điều 3. Trách nhiệm phối hợp trong quy trình cấp Giấy phép[^39]",
            "Nội dung.",
            end(4),
            footnotes=[
                "[^39] Điều này được sửa đổi theo quy định tại Điều 1 của Thông tư số"
                " 22/2026/TT-NHNN, có hiệu lực kể từ ngày 19/5/2026."
            ],
        )  # fmt: skip
    )
    units = by_id(parsed)
    assert units["d2"]["title"] == (
        "Hợp đồng hoặc thỏa thuận giữa tổ chức cung ứng dịch vụ trung gian thanh toán và ngân"
        " hàng hợp tác"
    )
    assert units["d3"]["title"] == "Trách nhiệm phối hợp trong quy trình cấp Giấy phép"
    assert units["d3"]["footnotes"] == [39]
    assert footnote(parsed, 39)["unit"] == "d3"


def test_wrapped_references_are_not_headings():
    parsed = parse(
        page(
            1,
            "Điều 1. Phạm vi",
            "1. Tổ chức thực hiện theo quy định tại khoản 2",
            "Điều 24 Thông tư này;",  # no period after the number
            "Điều 10. Ngân hàng Nhà nước có trách nhiệm hướng dẫn.",  # out of sequence
            "Chương II Thông tư này quy định.",  # not a capitalised title
            end(2),
        )
    )
    assert [n["number"] for n in nodes(parsed["tree"]) if n["type"] == "article"] == ["1", "2"]
    text = by_id(parsed)["d1-k1"]["text"]
    assert "Điều 24 Thông tư này;" in text and "Điều 10. Ngân hàng" in text
    assert any("article '10' out of sequence" in w for w in parsed["warnings"])


def test_headings_and_clauses_that_start_inside_a_block():
    parsed = parse(
        page(
            1,
            "Chương I\nNHỮNG QUY ĐỊNH CHUNG",
            "Mục 1\nBẢO VỆ DỮ LIỆU CÁ NHÂN\nTRONG QUÁ TRÌNH XỬ LÝ\nĐiều 1. Sự đồng ý",
            "1. Khách hàng là các tổ chức, cá nhân.\n2. Phương thức xử lý xuyên suốt là phương\n"
            "thức trao đổi thông tin.",
            "3. Chính phủ quy định chi tiết Điều này.\n"
            "Điều 2. Bảo vệ dữ liệu đối với dữ liệu sinh\ntrắc học",
            "Nội dung.",
            end(3),
        )
    )
    units = by_id(parsed)
    assert units["chuong-I-muc-1"]["title"] == "BẢO VỆ DỮ LIỆU CÁ NHÂN TRONG QUÁ TRÌNH XỬ LÝ"
    assert [c["text"] for c in units["d1"]["children"]] == [
        "1. Khách hàng là các tổ chức, cá nhân.",
        "2. Phương thức xử lý xuyên suốt là phương thức trao đổi thông tin.",
        "3. Chính phủ quy định chi tiết Điều này.",
    ]
    assert units["d2"]["title"] == "Bảo vệ dữ liệu đối với dữ liệu sinh trắc học"


def test_chapter_and_section_titles_over_several_blocks_with_markers():
    parsed = parse(
        page(
            1,
            "Chương I",
            "QUY ĐỊNH CHUNG",
            "Điều 1. Phạm vi",
            "Chương II\nHOẠT ĐỘNG CUNG ỨNG",
            "Mục 1",
            "DỊCH VỤ HỖ TRỢ THU HỘ, CHI HỘ",
            "VÀ DỊCH VỤ CỔNG THANH TOÁN",
            "Điều 2. A",
            "Mục 2. HẠ TẦNG KỸ THUẬT CỦA HỆ THỐNG",
            "ONLINE BANKING",
            "Điều 3. B",
            "Chương III",
            "ĐIỀU KHOẢN THI HÀNH[^7],[^8]",
            end(4),
            footnotes=[
                "[^7] Điều 26 của Thông tư số 41/2025/TT-NHNN quy định như sau:",
                "[^8] Điều 5 của Thông tư số 22/2026/TT-NHNN quy định như sau:",
            ],
        )  # fmt: skip
    )
    units = by_id(parsed)
    assert units["chuong-I"]["title"] == "QUY ĐỊNH CHUNG"
    assert units["chuong-II"]["title"] == "HOẠT ĐỘNG CUNG ỨNG"
    assert units["chuong-II-muc-1"]["title"] == (
        "DỊCH VỤ HỖ TRỢ THU HỘ, CHI HỘ VÀ DỊCH VỤ CỔNG THANH TOÁN"
    )
    assert units["chuong-II-muc-2"]["title"] == "HẠ TẦNG KỸ THUẬT CỦA HỆ THỐNG ONLINE BANKING"
    assert units["chuong-III"]["title"] == "ĐIỀU KHOẢN THI HÀNH"
    assert units["chuong-III"]["footnotes"] == [7, 8]
    assert footnote(parsed, 7)["unit"] == "chuong-III" and footnote(parsed, 7)["chapter"] == "III"
    assert [n["id"] for n in parsed["tree"]] == ["chuong-I", "chuong-II", "chuong-III"]


def test_preamble_is_kept_as_metadata():
    parsed = parse(
        page(
            1,
            "THÔNG TƯ\nQuy định về hoạt động cung ứng dịch vụ trung gian thanh toán",
            "1. Thông tư số 41/2025/TT-NHNN ngày 05 tháng 11 năm 2025.",
            "Thống đốc ban hành Thông tư[^1],[^2].",
            "Chương I",
            "QUY ĐỊNH CHUNG",
            "Điều 1. Phạm vi",
            end(2),
            footnotes=[
                "[^1] Thông tư số 41/2025/TT-NHNN có căn cứ ban hành như sau:",
                "[^2] Thông tư số 22/2026/TT-NHNN có căn cứ ban hành như sau:",
            ],
        )  # fmt: skip
    )
    assert parsed["preamble"]["text"].split("\n") == [
        "THÔNG TƯ Quy định về hoạt động cung ứng dịch vụ trung gian thanh toán",
        "1. Thông tư số 41/2025/TT-NHNN ngày 05 tháng 11 năm 2025.",
        "Thống đốc ban hành Thông tư.",
    ]
    assert parsed["preamble"]["footnotes"] == [1, 2]
    assert footnote(parsed, 1)["unit"] == "preamble"
    assert parsed["tree"][0]["id"] == "chuong-I"


# --- khoản, điểm, repealed units, quotes ------------------------------------------------------


def test_clauses_and_points_with_markers_and_sub_points():
    parsed = parse(
        page(
            1,
            "Điều 1. Hạn mức",
            "1.[^1] Tổng hạn mức tối đa là 100 triệu đồng.",
            " 1a.[^2] Hạn mức bổ sung.",
            "2. Tổ chức phải:",
            "a) Kiểm tra;",
            "b) Đối chiếu;",
            "c) Lưu trữ;",
            "d) Báo cáo;",
            "đ)[^3] Thanh toán gồm:",
            "(i) Điện;",
            "(ii) Nước;",
            "e) Phối hợp:",
            "b1) Trình Thống đốc.",
            end(2),
        )
    )
    units = by_id(parsed)
    assert [c["number"] for c in units["d1"]["children"]] == ["1", "1a", "2"]
    assert [p["number"] for p in units["d1-k2"]["children"]] == ["a", "b", "c", "d", "đ", "e"]
    assert units["d1-k1"]["footnotes"] == [1] and units["d1-k1a"]["footnotes"] == [2]
    assert units["d1-k1"]["text"] == "1. Tổng hạn mức tối đa là 100 triệu đồng."
    assert units["d1-k2-đ"]["footnotes"] == [3]
    assert units["d1-k2-đ"]["text"] == "đ) Thanh toán gồm:\n(i) Điện;\n(ii) Nước;"
    assert units["d1-k2-e"]["text"] == "e) Phối hợp:\nb1) Trình Thống đốc."


def test_point_letters_may_skip_as_in_the_source_text():
    parsed = parse(page(1, "Điều 1. A", "1. B:", "a) C;", "b) D;", "d) E;", "a) F.", end(2)))
    units = by_id(parsed)
    assert [p["number"] for p in units["d1-k1"]["children"]] == ["a", "b", "d"]
    assert units["d1-k1-d"]["text"] == "d) E;\na) F."  # "a)" after "d)" is out of sequence
    assert any("điểm d follows b" in w for w in parsed["warnings"])
    assert any("point 'a' out of sequence" in w for w in parsed["warnings"])


def test_clause_out_of_sequence_stays_text():
    parsed = parse(page(1, "Điều 1. A", "1. Có hiệu lực từ năm", "20. Tổ chức thực hiện.", end(2)))
    assert [c["number"] for c in by_id(parsed)["d1"]["children"]] == ["1"]
    assert by_id(parsed)["d1-k1"]["text"] == "1. Có hiệu lực từ năm\n20. Tổ chức thực hiện."


def test_repealed_units_are_flagged():
    parsed = parse(
        page(
            1,
            "Điều 1. Hạn mức",
            "1. Còn hiệu lực.",
            "2.[^23] (được bãi bỏ)",
            "3. Tài khoản:",
            "a) Không dùng chung;",
            " b)[^25] (được bãi bỏ)",
            end(2),
        )
    )
    units = by_id(parsed)
    assert units["d1-k2"]["repealed"] is True and units["d1-k2"]["text"] == "2. (được bãi bỏ)"
    assert units["d1-k3-b"]["repealed"] is True and units["d1-k3-b"]["footnotes"] == [25]
    assert units["d1-k1"]["repealed"] is False and units["d1-k3"]["repealed"] is False


def test_quoted_articles_in_an_amending_text_stay_inside_their_unit():
    parsed = parse(
        page(
            1,
            "Điều 1. Sửa đổi, bổ sung một số khoản của Điều 21",
            "1. Sửa đổi, bổ sung khoản 2 như sau:",
            "“2. Tổ chức cung ứng dịch vụ ví điện tử thực hiện:",
            "a) Đối với ví điện tử của khách hàng cá nhân:",
            "(i) Trường hợp chủ ví điện tử sử dụng thẻ căn cước;",
            "b) Đối với ví điện tử của khách hàng tổ chức.”",
            "2. Bổ sung khoản 6 như sau:",
        ),
        page(
            2,
            "“6. Quy định tại khoản 2 Điều này không áp dụng.”",
            "Điều 2. Sửa đổi, bổ sung Điều 27",
            "“Điều 27. Điều khoản thi hành",
            "1. Thông tư này có hiệu lực từ ngày 05 tháng 11 năm 2025.",
            "2. Điều 6 có hiệu lực thi hành từ ngày 01 tháng 01 năm 2026./.”",
            "Điều 3. Hiệu lực thi hành",
            "Thông tư này có hiệu lực từ ngày ký./.",
            "KT. THỐNG ĐỐC",
        ),
    )
    units = by_id(parsed)
    assert [n["number"] for n in nodes(parsed["tree"]) if n["type"] == "article"] == ["1", "2", "3"]
    assert [c["number"] for c in units["d1"]["children"]] == ["1", "2"]
    assert units["d1-k1"]["children"] == []
    assert units["d1-k1"]["text"].split("\n") == [
        "1. Sửa đổi, bổ sung khoản 2 như sau:",
        "“2. Tổ chức cung ứng dịch vụ ví điện tử thực hiện:",
        "a) Đối với ví điện tử của khách hàng cá nhân:",
        "(i) Trường hợp chủ ví điện tử sử dụng thẻ căn cước;",
        "b) Đối với ví điện tử của khách hàng tổ chức.”",
    ]
    assert units["d1-k2"]["text"].endswith("“6. Quy định tại khoản 2 Điều này không áp dụng.”")
    assert units["d2"]["children"] == []  # the quoted "1." and "2." are not khoản of Điều 2
    assert units["d2"]["text"].startswith("“Điều 27. Điều khoản thi hành")
    assert parsed["body_end"]["reason"] == "./." and parsed["body_end"]["page"] == 2
    assert parsed["warnings"] == []


# --- end of the body and appendices -----------------------------------------------------------


@pytest.mark.parametrize(
    ("closing", "reason"),
    [
        ("Thông tư này có hiệu lực thi hành./.", "./."),
        ("Nơi nhận:\n- Như Điều 3;", "signature"),
        ("KT. THỐNG ĐỐC\nPHÓ THỐNG ĐỐC", "signature"),
        ("PHỤ LỤC 01\nDANH MỤC", "appendix heading"),
    ],
)
def test_body_ends_at_the_closing_mark_or_before_a_signature_or_appendix(closing, reason):
    parsed = parse(page(1, "Điều 1. Phạm vi", "1. Nội dung;", closing, "Văn bản sau phần thân."))
    assert parsed["body_end"]["reason"] == reason
    assert "Văn bản sau phần thân" not in by_id(parsed)["d1-k1"]["text"]


def test_form_appendices_are_skipped_and_table_appendices_kept():
    parsed = parse(
        page(1, "Điều 1. Phạm vi", "Thông tư này có hiệu lực./.", "KT. THỐNG ĐỐC"),
        page(
            2,
            "Phụ lục số 01[^5]\n(Ban hành kèm theo Thông tư số 41/2025/TT-NHNN)",
            "ĐƠN VỊ……",
            "CỘNG HOÀ XÃ HỘI CHỦ NGHĨA VIỆT NAM",
            "DANH SÁCH KHÁCH HÀNG CÁ NHÂN\nMỞ VÀ SỬ DỤNG VÍ ĐIỆN TỬ",
            footnotes=[
                "[^5] Phụ lục này được thay thế theo quy định tại Điều 25 của Thông tư số"
                " 41/2025/TT-NHNN, có hiệu lực kể từ ngày 05/11/2025."
            ],
        ),  # fmt: skip
        page(3, "Phụ lục số 02", "Mẫu số 01 Mẫu đơn đề nghị mở tài khoản"),
        page(
            4,
            "PHỤ LỤC 03[^6]\nPHÂN LOẠI GIAO DỊCH THANH TOÁN TRỰC TUYẾN",
            "(Ban hành kèm theo Thông tư số 77/2025/TT-NHNN)",
            "STT\nLoại hình giao dịch\nKhách hàng tổ chức[^1]",
            "Ghi chú:\n(1) Hộ kinh doanh áp dụng như khách hàng cá nhân.",
            "NGÂN HÀNG NHÀ NƯỚC\nVIỆT NAM",
            "Số: 25/VBHN-NHNN",
            "XÁC THỰC VĂN BẢN HỢP NHẤT",
            footnotes=[
                "[^6] Phụ lục này được thay thế theo quy định tại Điều 10 của Thông tư số"
                " 77/2025/TT-NHNN."
            ],
        ),  # fmt: skip
    )
    skipped = {a["number"]: a for a in parsed["skipped_appendices"]}
    assert set(skipped) == {"01", "02"}
    assert skipped["01"]["title"] == "DANH SÁCH KHÁCH HÀNG CÁ NHÂN MỞ VÀ SỬ DỤNG VÍ ĐIỆN TỬ"
    assert "CỘNG HÒA" in skipped["01"]["reason"] and "Mẫu số" in skipped["02"]["reason"]
    (kept,) = parsed["appendices"]
    assert kept["number"] == "03" and kept["title"] == "PHÂN LOẠI GIAO DỊCH THANH TOÁN TRỰC TUYẾN"
    assert kept["text"].split("\n") == [
        "(Ban hành kèm theo Thông tư số 77/2025/TT-NHNN)",
        "STT",
        "Loại hình giao dịch",
        "Khách hàng tổ chức(1)",
        "Ghi chú:",
        "(1) Hộ kinh doanh áp dụng như khách hàng cá nhân.",
    ]
    assert kept["footnotes"] == [6] and footnote(parsed, 6)["unit"] == "pl03"
    assert footnote(parsed, 5)["unit"] == "pl01" and footnote(parsed, 5)["action"] == "thay thế"


def test_text_without_page_lines_is_one_page():
    parsed = parse_document("Điều 1. Phạm vi\n\nNội dung./.\n")
    assert by_id(parsed)["d1"]["page_start"] == 1
    assert parsed["body_end"]["reason"] == "./."


TT77_QUOTE = (
    "Phụ lục này được thay thế theo quy định tại Điều 10 của Thông tư số 77/2025/TT-NHNN sửa"
    " đổi, bổ sung một số điều.\nKhoản 2 và khoản 3 Điều 12 của Thông tư số 77/2025/TT-NHNN quy"
    " định:\n“2. Đối với các đơn vị cung cấp dịch vụ thanh toán trực tuyến cho cả khách hàng cá"
    " nhân và tổ chức, thời gian áp dụng các quy định tại Điều 3, Điều 10 Thông tư này kể từ"
    " ngày 01 tháng 7 năm 2026.\n3. Đối với các đơn vị chỉ cung cấp dịch vụ thanh toán trực tuyến"
    " cho khách hàng tổ chức (không cung cấp dịch vụ cho khách hàng cá nhân), thời gian áp dụng"
    " các quy định tại Điều 3, Điều 10 Thông tư này kể từ ngày 01 tháng 10 năm 2026./.”"
)


def test_application_dates_quoted_in_a_footnote():
    assert parse_application_dates(TT77_QUOTE, "Điều 10") == [
        {
            "date": "2026-07-01",
            "applies_to": "các đơn vị cung cấp dịch vụ thanh toán trực tuyến cho cả khách hàng cá"
            " nhân và tổ chức",
            "provision": "khoản 2 Điều 12",
        },
        {
            "date": "2026-10-01",
            "applies_to": "các đơn vị chỉ cung cấp dịch vụ thanh toán trực tuyến cho khách hàng"
            " tổ chức",
            "provision": "khoản 3 Điều 12",
        },
    ]
    assert [d["date"] for d in parse_application_dates(TT77_QUOTE, "khoản 1 Điều 3")] == [
        "2026-07-01",
        "2026-10-01",
    ]
    assert parse_application_dates(TT77_QUOTE, "khoản 1 Điều 6") == []  # not listed
    assert parse_application_dates(TT77_QUOTE, None) == []
    plain = "Khoản này được sửa đổi theo quy định tại Điều 6 của Thông tư số 77/2025/TT-NHNN."
    assert parse_application_dates(plain, "Điều 6") == []
