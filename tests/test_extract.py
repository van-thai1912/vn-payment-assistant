from pathlib import Path

import docx
import pymupdf
import pytest

from ingestion.extract import (
    FOOTNOTE_SEPARATOR,
    Block,
    dieu_line_stats,
    extract_document,
    extract_pdf,
    extract_pdf_pages,
    find_repeated_edge_lines,
    footnote_marker_stats,
    is_likely_scanned,
    is_stamp_block,
    join_pages,
    split_page,
)
from ingestion.metadata import ROOT


def _doc(slug, ext):
    return {"slug": slug, "local_path": f"data/raw/{slug}.{ext}"}


def _raw_path(root, slug, ext):
    path = root / "data" / "raw" / f"{slug}.{ext}"
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def test_pdf_pages_get_markers_and_blank_page_is_counted(tmp_path):
    path = _raw_path(tmp_path, "two-pages", "pdf")
    pdf = pymupdf.open()
    page = pdf.new_page()
    for i in range(6):
        page.insert_text((72, 72 + 20 * i), f"Dieu {i + 1}. Pham vi dieu chinh cua thong tu nay.")
    pdf.new_page()  # blank second page
    pdf.save(path)

    report = extract_document(_doc("two-pages", "pdf"), root=tmp_path, out_dir=tmp_path / "out")
    text = (tmp_path / "out" / "two-pages.txt").read_text(encoding="utf-8")

    assert text.startswith("<<<PAGE 1>>>\nDieu 1. Pham vi")
    assert text.rstrip().endswith("<<<PAGE 2>>>")
    assert report.pages == 2
    assert report.near_empty_pages == [2]
    assert report.likely_scanned is False  # 1 of 2 pages is not "most" pages


def test_superscript_digit_after_word_becomes_footnote_marker(tmp_path):
    path = _raw_path(tmp_path, "footnotes", "pdf")
    pdf = pymupdf.open()
    page = pdf.new_page()
    page.insert_htmlbox(
        pymupdf.Rect(50, 50, 550, 150),
        '<p style="font-size:12px">Dieu 26. The word<sup>2</sup> next text.</p>',
    )
    # Word renders the footnote's own number at about 0.65 x the footnote text size.
    page.insert_htmlbox(
        pymupdf.Rect(50, 700, 550, 760),
        '<p style="font-size:10px"><sup style="font-size:6.5px">2</sup> Footnote text by X.</p>',
    )
    pdf.save(path)

    (page_text,) = extract_pdf_pages(path)
    lines = page_text.splitlines()

    assert "Dieu 26. The word[^2] next text." in lines  # "26" is body size: left alone
    assert "[^2] Footnote text by X." in lines
    assert footnote_marker_stats(page_text) == {
        "inline_markers": 1,
        "footnote_lines": 1,
        "inline_without_footnote": [],
        "footnote_without_inline": [],
    }


def test_adjacent_superscript_references_become_separate_markers(tmp_path):
    # Word writes two footnote references side by side as one superscript span "1,2".
    path = _raw_path(tmp_path, "adjacent", "pdf")
    pdf = pymupdf.open()
    pdf.new_page().insert_htmlbox(
        pymupdf.Rect(50, 50, 550, 150),
        '<p style="font-size:12px">ve dich vu trung gian thanh toan<sup>1,2</sup>.</p>',
    )
    pdf.save(path)

    (page_text,) = extract_pdf_pages(path)
    assert "ve dich vu trung gian thanh toan[^1],[^2]." in page_text.splitlines()


def test_page_number_alone_is_not_a_marker(tmp_path):
    path = _raw_path(tmp_path, "page-number", "pdf")
    pdf = pymupdf.open()
    page = pdf.new_page()
    page.insert_text((72, 72), "Body text of the page in twelve point.", fontsize=12)
    page.insert_text((300, 800), "7", fontsize=9)
    pdf.save(path)

    (page_text,) = extract_pdf_pages(path)
    assert "7" in page_text.splitlines()
    assert "[^" not in page_text


def test_footnote_marker_stats_reports_unpaired_numbers():
    text = "ví điện tử[^1] và[^2] khác\n\n[^1] Khoản này được sửa đổi.\n[^3] Lạc.\n"
    assert footnote_marker_stats(text) == {
        "inline_markers": 2,
        "footnote_lines": 2,
        "inline_without_footnote": ["2"],
        "footnote_without_inline": ["3"],
    }


def test_docx_keeps_paragraph_and_table_order(tmp_path):
    path = _raw_path(tmp_path, "sample", "docx")
    document = docx.Document()
    document.add_paragraph("Điều 1. Phạm vi điều chỉnh")
    table = document.add_table(rows=2, cols=2)
    table.cell(0, 0).text, table.cell(0, 1).text = "STT", "Nội dung"
    table.cell(1, 0).text, table.cell(1, 1).text = "1", "Ví điện tử"
    document.add_paragraph("Điều 2. Đối tượng áp dụng")
    document.save(path)

    report = extract_document(_doc("sample", "docx"), root=tmp_path, out_dir=tmp_path / "out")
    text = (tmp_path / "out" / "sample.txt").read_text(encoding="utf-8")

    assert text.splitlines() == [
        "Điều 1. Phạm vi điều chỉnh",
        "STT | Nội dung",
        "1 | Ví điện tử",
        "Điều 2. Đối tượng áp dụng",
    ]
    assert report.pages is None and report.status == "ok"
    assert report.dieu_lines["count"] == 2


def test_missing_and_legacy_files_are_reported(tmp_path):
    assert extract_document(_doc("absent", "pdf"), root=tmp_path).status == "manual download needed"
    held = extract_document(_doc("absent", "pdf"), root=tmp_path, held_by="40-2024-tt-nhnn-vbhn")
    assert held.status == "skipped: text held in 40-2024-tt-nhnn-vbhn"
    _raw_path(tmp_path, "old", "doc").write_bytes(b"\xd0\xcf\x11\xe0")
    report = extract_document(_doc("old", "doc"), root=tmp_path, out_dir=tmp_path / "out")
    assert report.status.startswith("skipped: legacy .doc")


@pytest.mark.parametrize(
    ("counts", "scanned"),
    [
        ([0, 0, 2500], True),  # 2 of 3 pages near empty
        ([0, 2500], False),  # exactly half is not "most"
        ([99, 99, 100], True),
        ([100, 100, 100], False),
        ([1800] * 40 + [30] * 2, False),  # a text document with a few short pages
        ([0] * 45, True),  # an image scan
        ([], True),
    ],
)
def test_is_likely_scanned(counts, scanned):
    assert is_likely_scanned(counts) is scanned


def test_dieu_line_stats_counts_only_lines_that_start_with_dieu():
    text = (
        "Điều 1. Phạm vi\n  Điều 2. Đối tượng\ntheo quy định tại Điều 3 của\nĐiều 4. Giải thích\n"
    )
    stats = dieu_line_stats(text)
    assert stats["count"] == 3
    assert stats["samples"] == ["Điều 1. Phạm vi", "Điều 2. Đối tượng", "Điều 4. Giải thích"]


def test_dieu_line_stats_finds_nothing_in_legacy_font_text():
    assert dieu_line_stats("§iÒu 1. Ph¹m vi\nÑieàu 2. Ñoái töôïng\n")["count"] == 0


def test_find_repeated_edge_lines():
    pages = [
        f"CÔNG BÁO/Số {n} + {n + 1}/Ngày 27-5-2024\n\nNội dung trang {n}\nkhác {n}\n\n{n}"
        for n in range(679, 689)
    ]
    pages[0] = "Lời mở đầu chỉ có một lần\n" + pages[0]
    found = {item["form"]: item for item in find_repeated_edge_lines(pages)}

    assert found["CÔNG BÁO/Số # + #/Ngày #-#-#"]["pages"] == 10
    assert found["CÔNG BÁO/Số # + #/Ngày #-#-#"]["example"].startswith("CÔNG BÁO/Số 679 + 680")
    assert found["#"]["pages"] == 10  # page numbers
    assert "Lời mở đầu chỉ có một lần" not in found


def test_find_repeated_edge_lines_orders_ties_by_text():
    pages = [f"CÔNG BÁO/Số {n}\nbody\n{n}" for n in range(10, 20)]
    forms = [item["form"] for item in find_repeated_edge_lines(pages)]
    assert forms == sorted(forms)  # same count on every page: ordered by text, not set order


def test_find_repeated_edge_lines_needs_two_pages():
    assert find_repeated_edge_lines(["CÔNG BÁO/Số 1\nx"]) == []


# --- footnote areas and signature stamps --------------------------------------------------------


def _blocks(*specs):
    """(text, size, y0) -> Block; every block is 12 points high."""
    return [Block(text, size, y0, y0 + 12) for text, size, y0 in specs]


BODY = [("Điều 1. Phạm vi điều chỉnh", 14.0, 60), ("1. Nội dung khoản một.", 14.0, 100)]


def test_footnote_area_starts_at_a_numbered_small_block():
    blocks = _blocks(("12", 12.0, 30), *BODY, ("[^1] Khoản này được sửa đổi.", 12.0, 700))
    split = split_page(blocks, 14.0, prev_had_area=False)
    assert [b.text for b in split.footnotes] == ["[^1] Khoản này được sửa đổi."]
    assert split.kind == "marker"
    assert [b.text for b in split.body] == ["12", BODY[0][0], BODY[1][0]]  # page number stays


def test_unnumbered_small_block_continues_the_previous_pages_footnote():
    blocks = _blocks(*BODY, ("tiếp theo của chú thích.", 12.0, 690), ("[^2] Mới.", 12.0, 720))
    split = split_page(blocks, 14.0, prev_had_area=True)
    assert split.kind == "continuation"
    assert [b.text for b in split.footnotes] == ["tiếp theo của chú thích.", "[^2] Mới."]


def test_small_blocks_without_numbers_stay_in_the_body():
    blocks = _blocks(*BODY, ("STT", 12.0, 600), ("Loại giao dịch", 12.0, 620))
    split = split_page(blocks, 14.0, prev_had_area=False)
    assert split.footnotes == [] and split.kind is None
    assert [b.text for b in split.small_kept] == ["STT", "Loại giao dịch"]
    assert len(split.body) == 4


def test_footnote_area_can_start_after_a_small_table():
    blocks = _blocks(*BODY, ("STT", 12.0, 600), ("[^52] Phụ lục này được thay thế.", 12.0, 720))
    split = split_page(blocks, 14.0, prev_had_area=False)
    assert split.kind == "after_small_blocks"
    assert [b.text for b in split.footnotes] == ["[^52] Phụ lục này được thay thế."]
    assert "STT" in [b.text for b in split.body]


def test_small_text_above_the_lowest_body_block_is_not_a_footnote():
    blocks = _blocks(("[^1] Ghi chú nhỏ phía trên.", 12.0, 40), *BODY)
    split = split_page(blocks, 14.0, prev_had_area=True)
    assert split.footnotes == []


def test_page_without_body_size_text_has_no_footnote_area():
    blocks = _blocks(("Mẫu số 01", 12.0, 60), ("[^3] Chú thích trong biểu mẫu.", 12.0, 700))
    split = split_page(blocks, 14.0, prev_had_area=True)
    assert split.footnotes == [] and len(split.body) == 2


def test_signature_stamp_blocks_are_dropped():
    stamp = "Người ký: CỔNG THÔNG TIN ĐIỆN TỬ CHÍNH PHỦ\nEmail: thongtin@chinhphu.vn\nCơ quan: X"
    blocks = _blocks(*BODY, (stamp, 7.7, 780))
    split = split_page(blocks, 14.0, prev_had_area=False)
    assert [b.text for b in split.stamps] == [stamp]
    assert all(b.text != stamp for b in split.body + split.footnotes)


@pytest.mark.parametrize(
    ("text", "size", "stamp"),
    [
        ("Ký bởi: CÔNG BÁO\nNgày ký: 2026-04-10", 8.0, True),
        ("Thời gian ký: 17.11.2025 14:54:39 +07:00", 7.7, True),
        ("Liên hệ: someone@example.vn", 8.0, True),
        ("Người ký: X", 12.0, False),  # body-size text that mentions a signer
        ("(1) Ghi chú của bảng.", 8.0, False),
    ],
)
def test_is_stamp_block(text, size, stamp):
    assert is_stamp_block(Block(text, size, 0, 10)) is stamp


def _pdf_body(page, lines=6):
    for i in range(lines):
        page.insert_text((72, 72 + 20 * i), f"Dieu {i + 1}. Body line in 14 point.", fontsize=14)


def _pdf_note(page, y, html):
    page.insert_htmlbox(pymupdf.Rect(72, y, 520, y + 40), f'<p style="font-size:12px">{html}</p>')


def test_pdf_footnote_area_and_continuation_are_written_after_the_separator(tmp_path):
    path = _raw_path(tmp_path, "notes", "pdf")
    pdf = pymupdf.open()
    first = pdf.new_page()
    _pdf_body(first)
    first.insert_htmlbox(
        pymupdf.Rect(72, 220, 520, 260), '<p style="font-size:14px">The word<sup>1</sup> end.</p>'
    )
    _pdf_note(first, 700, '<sup style="font-size:8px">1</sup> Footnote one starts here')
    first.insert_text((300, 800), "Email: someone@example.vn", fontsize=8)  # stamp
    second = pdf.new_page()
    _pdf_body(second)
    _pdf_note(second, 680, "and ends on the next page.")
    _pdf_note(second, 730, '<sup style="font-size:8px">2</sup> Footnote two.')
    pdf.save(path)

    pages, layout = extract_pdf(path)

    assert pages[0].splitlines()[-3:] == [
        "",
        FOOTNOTE_SEPARATOR,
        "[^1] Footnote one starts here",
    ]
    assert "The word[^1] end." in pages[0].splitlines()
    assert "someone@example.vn" not in pages[0]
    assert pages[1].split(FOOTNOTE_SEPARATOR + "\n")[1] == (
        "and ends on the next page.\n\n[^2] Footnote two."
    )
    assert layout.body_font_size == 14.0
    assert layout.footnote_area_pages == [1, 2]
    assert layout.continuation_blocks == [{"page": 2, "text": "and ends on the next page."}]
    assert layout.stamp_blocks == [{"page": 1, "text": "Email: someone@example.vn"}]


def test_pdf_small_table_without_numbers_stays_in_the_body(tmp_path):
    path = _raw_path(tmp_path, "table", "pdf")
    pdf = pymupdf.open()
    page = pdf.new_page()
    _pdf_body(page)
    _pdf_note(page, 700, "Small table cell")
    pdf.save(path)

    report = extract_document(_doc("table", "pdf"), root=tmp_path, out_dir=tmp_path / "out")
    text = (tmp_path / "out" / "table.txt").read_text(encoding="utf-8")

    assert FOOTNOTE_SEPARATOR not in text
    assert text.rstrip().endswith("Small table cell")
    assert report.footnote_area_pages == []
    assert report.small_blocks_kept_in_body == [
        {"page": 1, "blocks": 1, "first": "Small table cell"}
    ]


# --- ruled tables -----------------------------------------------------------------------------

REAL_PDF = ROOT / "data" / "raw" / "50-2024-tt-nhnn-vbhn.pdf"
TABLE_FIXTURE = Path(__file__).parent / "fixtures" / "50-2024-tt-nhnn-vbhn_p31-45.txt"
COLUMNS = (50, 100, 250, 450)
ROWS = (100, 130, 160, 190)


def _ruled_table_pdf(path, header):
    """A page with a line above, a 3 x 3 ruled table (one cell on two lines, one empty) and a
    line below. ASCII text: the base-14 fonts have no Vietnamese glyphs."""
    pdf = pymupdf.open()
    page = pdf.new_page()
    page.insert_text((50, 80), "Phu luc 01. Phan loai giao dich", fontsize=11)
    for x in COLUMNS:  # hairlines, as in the Công báo PDFs
        page.draw_line((x, ROWS[0]), (x, ROWS[-1]), width=0.3)
    for y in ROWS:
        page.draw_line((COLUMNS[0], y), (COLUMNS[-1], y), width=0.3)
    cells = [header, ("1", "Loai A", None), ("2", "Loai B", "")]
    for r, row in enumerate(cells):
        for c, text in enumerate(row):
            if text:
                page.insert_text((COLUMNS[c] + 4, ROWS[r] + 18), text, fontsize=11)
    page.insert_text((COLUMNS[2] + 4, ROWS[1] + 12), "Soft OTP", fontsize=9)
    page.insert_text((COLUMNS[2] + 4, ROWS[1] + 24), "hoac FIDO", fontsize=9)
    page.insert_text((50, 230), "Ghi chu: G la gia tri cua giao dich.", fontsize=11)
    pdf.save(path)


def test_a_ruled_table_with_an_stt_header_becomes_a_table_block(tmp_path):
    path = _raw_path(tmp_path, "table", "pdf")
    _ruled_table_pdf(path, ("STT", "Giao dich", "Hinh thuc"))
    pages, layout = extract_pdf(path)
    lines = [line.rstrip() for line in pages[0].splitlines() if line.strip()]
    assert lines == [
        "Phu luc 01. Phan loai giao dich",
        "<<<TABLE>>>",
        "STT | Giao dich | Hinh thuc",
        "1 | Loai A | Soft OTP hoac FIDO",
        "2 | Loai B |",
        "<<<END TABLE>>>",
        "Ghi chu: G la gia tri cua giao dich.",
    ]
    (table,) = layout.tables
    assert (table["page"], table["rows"], table["columns"], table["header_rows"]) == (1, 2, 3, 1)


def test_a_table_without_an_stt_header_stays_as_text(tmp_path):
    path = _raw_path(tmp_path, "other-table", "pdf")
    _ruled_table_pdf(path, ("So", "Giao dich", "Hinh thuc"))
    pages, layout = extract_pdf(path)
    assert "<<<TABLE>>>" not in pages[0] and layout.tables == []
    assert "Loai A" in pages[0]


def test_real_appendix_pages_match_the_fixture():
    if not REAL_PDF.exists():
        pytest.skip(f"{REAL_PDF.name} is missing")
    pages, layout = extract_pdf(REAL_PDF)
    text = join_pages(pages)
    assert text[text.index("<<<PAGE 31>>>") :] == TABLE_FIXTURE.read_text(encoding="utf-8")
    assert [t["page"] for t in layout.tables] == [31, 32, 33, 34, 35, 36, 37, 38, 40, 41, 43, 44]
    assert {t["header_rows"] for t in layout.tables if t["page"] in (40, 41)} == {2}
    assert all(t["merged_data_cells"] == 0 and t["bars_replaced"] == 0 for t in layout.tables)
