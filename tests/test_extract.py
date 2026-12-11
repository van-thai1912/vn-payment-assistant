import docx
import pymupdf
import pytest

from ingestion.extract import (
    dieu_line_stats,
    extract_document,
    extract_pdf_pages,
    find_repeated_edge_lines,
    footnote_marker_stats,
    is_likely_scanned,
)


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
