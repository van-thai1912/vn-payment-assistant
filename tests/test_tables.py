"""Appendix tables: TABLE blocks merged, rows rendered with their column labels, legend entries.

The fixture is the extracted text of pp. 31–45 of 50-2024-tt-nhnn-vbhn (Phụ lục 01–04), checked
against the PDF row by row; test_extract.py checks that the extractor still produces it.
"""

from pathlib import Path

import pytest

from ingestion.legal_parser import parse_document
from ingestion.tables import (
    EMPTY_CELL,
    TABLE_END,
    TABLE_START,
    legend_entries,
    paragraphs,
    parse_appendix,
    row_chunk_suffix,
    section_label,
    section_name,
)

FIXTURE = Path(__file__).parent / "fixtures" / "50-2024-tt-nhnn-vbhn_p31-45.txt"
BODY = "<<<PAGE 30>>>\nĐiều 1. Phạm vi\n\nThông tư này có hiệu lực./.\n"
PL01_GROUPS = ["I.1", "I.2", "I.3", "I.4", "II.1", "II.2", "II.3"]
TYPES = ["A", "B", "C", "D"]


@pytest.fixture(scope="module")
def appendices():
    text = BODY + FIXTURE.read_text(encoding="utf-8")
    parsed = parse_document(text, {"slug": "50-2024-tt-nhnn-vbhn"})
    return {a["number"]: a for a in parsed["appendices"]}


def rows_of(appendix):
    return {r["key"]: r for r in appendix["table"]["rows"] if r["kind"] != "section"}


def line_for(row, label):
    (line,) = [line for line in row["lines"] if f"– {label}: " in line or line.startswith(label)]
    return line.split(": ", 1)[1]


# --- the real tables --------------------------------------------------------------------------


def test_the_four_appendices_have_tables(appendices):
    assert sorted(appendices) == ["01", "02", "03", "04"]
    assert all(a.get("table") for a in appendices.values())
    assert all(len(a["text"].split("\n")) == len(a["line_pages"]) for a in appendices.values())


def test_phu_luc_01_has_every_group_with_every_type_column(appendices):
    table = appendices["01"]["table"]
    types = [f"Giao dịch loại {t}" for t in TYPES]
    assert table["labels"] == ["STT", "Loại hình giao dịch", *types]
    sections = [r["name"] for r in table["rows"] if r["kind"] == "section"]
    assert sections == ["I. Khách hàng cá nhân", "II. Khách hàng tổ chức(3)"]
    rows = rows_of(appendices["01"])
    assert list(rows) == PL01_GROUPS
    for key, row in rows.items():
        assert row["kind"] == "nhom" and row["name"] == f"Nhóm {key}"
        assert row["section"] == ("I. Khách hàng cá nhân" if key.startswith("I.") else sections[1])
        assert len(row["lines"]) == 1 + len(TYPES)  # the description, then one line per type
        assert row["lines"][0].startswith(f"Nhóm {key} – Loại hình giao dịch: ")
        for t in TYPES:
            value = line_for(row, f"Giao dịch loại {t}")
            assert value, (key, t)  # filled, or explicitly empty
    empty = {
        (k, t)
        for k, r in rows.items()
        for t in TYPES
        if line_for(r, f"Giao dịch loại {t}") == EMPTY_CELL
    }
    assert empty == {
        ("I.1", "B"), ("I.1", "C"), ("I.1", "D"),
        ("I.4", "A"), ("I.4", "B"),
        ("II.1", "A"), ("II.1", "C"), ("II.1", "D"),
        ("II.2", "A"), ("II.2", "B"),
        ("II.3", "A"), ("II.3", "B"),
    }  # fmt: skip
    assert line_for(rows["I.1"], "Giao dịch loại A") == "Tất cả các giao dịch."
    assert line_for(rows["II.1"], "Giao dịch loại B") == "Tất cả các giao dịch."


def test_rows_that_run_over_a_page_break_are_merged(appendices):
    rows = rows_of(appendices["01"])
    assert rows["I.1"]["pages"] == [31, 32]
    assert "- Chuyển tiền giữa các ví điện tử của một khách hàng" in rows["I.1"]["lines"][0]
    assert rows["I.3"]["pages"] == [33, 34]
    joined = "chủ Ví điện tử tại ngân hàng liên kết(1). - Rút tiền ra khỏi Ví"
    assert joined in rows["I.3"]["lines"][0]
    assert line_for(rows["I.3"], "Giao dịch loại D").endswith(
        "3. Trường hợp 3: Giao dịch thỏa mãn điều kiện: G > 500 triệu VND."
    )
    assert rows["II.2"]["pages"] == [35, 37]
    assert "(iii) G + T > 10 tỷ VND. 2. Trường hợp 2:" in line_for(rows["II.2"], "Giao dịch loại D")
    assert "II. Loại C2:" in line_for(rows["II.2"], "Giao dịch loại C")
    assert line_for(rows["II.3"], "Giao dịch loại D").endswith(
        "2. Trường hợp 2: Giao dịch thỏa mãn điều kiện: G > 500 triệu VND."
    )


def test_cells_keep_subscripts_and_marks(appendices):
    text = appendices["01"]["text"]
    assert "(ii) G + Tksth ≤ 20 triệu VND." in text
    assert " ksth" not in text and "T ksth" not in text and "[^" not in text
    for mark in ("liên kết(1)", "nước ngoài(2)", "Khách hàng tổ chức(3)"):
        assert mark in text


def test_phu_luc_02_has_types_a_to_d_by_customer_type(appendices):
    table = appendices["02"]["table"]
    base = "Hình thức xác nhận giao dịch thanh toán trực tuyến tối thiểu"
    assert table["labels"] == [
        "STT",
        "Giao dịch",
        f"{base} – Khách hàng cá nhân",
        f"{base} – Khách hàng tổ chức",
    ]
    rows = rows_of(appendices["02"])
    assert list(rows) == TYPES
    for t, row in rows.items():
        assert row["kind"] == "loai" and row["name"] == f"Giao dịch loại {t}"
        assert row["lines"][0].startswith(f"Giao dịch loại {t} – {base} – Khách hàng cá nhân: ")
        assert row["lines"][1].startswith(f"Giao dịch loại {t} – {base} – Khách hàng tổ chức: ")
        assert EMPTY_CELL not in "\n".join(row["lines"])
    assert "1. Loại giao dịch C1:" in rows["C"]["lines"][1]


def test_phu_luc_03_and_04_have_types_e_to_g(appendices):
    (row,) = rows_of(appendices["03"]).values()
    assert row["kind"] == "dong" and row["key"] == "1" and row["name"] is None
    assert row["lines"][0].startswith("Loại hình giao dịch: Các giao dịch thanh toán hàng hóa")
    assert [line.split(":", 1)[0] for line in row["lines"][1:]] == [
        "Giao dịch loại E",
        "Giao dịch loại F",
        "Giao dịch loại G",
    ]
    assert row["lines"][1] == "Giao dịch loại E: Giao dịch thỏa mãn điều kiện: G + T ≤ 5 triệu VND."
    rows = rows_of(appendices["04"])
    assert list(rows) == ["E", "F", "G"]
    assert rows["G"]["lines"][0].endswith("- Hoặc chữ ký điện tử an toàn; - Hoặc EMV 3DS.")


def test_intro_and_legend_are_paragraphs(appendices):
    table = appendices["01"]["table"]
    (intro,) = table["intro"]
    assert intro["text"] == (
        "(Ban hành kèm theo Thông tư số 77/2025/TT-NHNN ngày 31 tháng 12 năm 2025 của Thống đốc"
        " Ngân hàng Nhà nước Việt Nam)"
    )
    kinds = [(e["kind"], e["key"]) for e in table["legend"]]
    assert kinds == [
        ("header", None),
        ("symbol", "G"),
        ("symbol", "Tksth"),
        ("symbol", "T"),
        ("note", "1"),
        ("note", "2"),
        ("note", "3"),
    ]
    t = next(e for e in table["legend"] if e["key"] == "T")
    assert t["pages"] == [38, 39]  # the T definition runs over the page break
    assert t["text"].endswith("chủ động thanh toán từ thẻ.")
    assert appendices["02"]["table"]["intro"][0]["text"].endswith("Ngân hàng Nhà nước Việt Nam)")
    notes = [e for e in appendices["02"]["table"]["legend"] if e["kind"] == "general"]
    first = "- Các hình thức xác nhận quy định chi tiết tại Điều 11 Thông tư này."
    assert notes[0]["text"] == first
    assert "loại A, B, C2, C3." in notes[7]["text"]  # a wrapped list item is one paragraph


def test_each_row_carries_the_legend_entries_it_uses(appendices):
    table = appendices["01"]["table"]
    rows = rows_of(appendices["01"])

    def picked(key):
        return [(e["kind"], e["key"]) for e in legend_entries(table, rows[key])]

    head = [("header", None)]
    g, t, tksth = ("symbol", "G"), ("symbol", "T"), ("symbol", "Tksth")
    assert picked("I.1") == []
    assert picked("I.2") == [*head, g, t]
    assert picked("I.3") == [*head, g, tksth, t, ("note", "1")]
    assert picked("I.4") == [*head, g, t, ("note", "2")]
    assert picked("II.1") == [*head, ("note", "3")]  # its section carries the mark (3)
    assert picked("II.2") == [*head, g, tksth, t, ("note", "1"), ("note", "3")]
    assert picked("II.3") == [*head, g, t, ("note", "2"), ("note", "3")]
    pl02 = appendices["02"]["table"]
    types = rows_of(appendices["02"])
    general = [e for e in pl02["legend"] if e["kind"] == "general"]
    assert legend_entries(pl02, types["A"]) == [pl02["legend"][0], *general]
    assert legend_entries(pl02, types["B"])[-1]["kind"] == "note"  # "thiết bị(1)" is in type B


# --- small cases ------------------------------------------------------------------------------


def block(*rows, labels="STT | Loại | Giao dịch loại A | Giao dịch loại B"):
    return [TABLE_START, labels, *rows, TABLE_END]


def test_no_table_block_means_no_table():
    assert parse_appendix([(1, "Một dòng"), (1, "Dòng khác")]) is None


def test_continuation_rows_and_sections():
    lines = [
        *block("I | Khách hàng cá nhân |  | ", "1 | Nhóm I.1: - Chuyển tiền | Tất cả. | "),
        *block(" | giữa hai ví. |  | ", "2 | Nhóm I.2: Thanh toán | G ≤ 5 triệu VND. | G > 5"),
        *block(" |  |  | triệu VND."),
    ]
    pages = [1] * 5 + [2] * 5 + [3] * 4
    table = parse_appendix(list(zip(pages, lines, strict=True)))
    assert table.warnings == []
    section, first, second = table.rows
    assert (section.kind, section.name, section.lines) == (
        "section",
        "I. Khách hàng cá nhân",
        ["I. Khách hàng cá nhân"],
    )
    assert first.lines == [
        "Nhóm I.1 – Loại: - Chuyển tiền giữa hai ví.",
        "Nhóm I.1 – Giao dịch loại A: Tất cả.",
        f"Nhóm I.1 – Giao dịch loại B: {EMPTY_CELL}",
    ]
    assert first.pages == [1, 2] and first.section == "I. Khách hàng cá nhân"
    assert second.lines[-1] == "Nhóm I.2 – Giao dịch loại B: G > 5 triệu VND."
    assert second.pages == [2, 3]


def test_mismatched_labels_and_short_rows_are_reported():
    lines = [*block("1 | Nhóm I.1: A | x | y"), *block("2 | x", labels="STT | Khác")]
    table = parse_appendix([(1, line) for line in lines])
    assert any("labels differ" in w for w in table.warnings)
    assert any("has 2 cells, not 4" in w for w in table.warnings)
    assert table.rows[1].lines[-1].endswith(EMPTY_CELL)


def test_text_after_the_table_becomes_the_legend_and_text_before_the_intro():
    lines = [
        (1, "(Ban hành kèm theo Thông tư số 77/2025/TT-"),
        (1, "NHNN ngày 31 tháng 12 năm 2025)"),
        *[(1, line) for line in block("1 | Nhóm I.1: A | x | ")],
        (2, "Ghi chú:"),
        (2, "G: Giá trị của"),
        (2, "giao dịch."),
        (2, "(1) Ghi chú một."),
        (2, "- Một ý; + không tách"),
    ]
    table = parse_appendix(lines)
    assert [e.text for e in table.intro] == [
        "(Ban hành kèm theo Thông tư số 77/2025/TT-NHNN ngày 31 tháng 12 năm 2025)"
    ]
    assert [(e.kind, e.key, e.text) for e in table.legend] == [
        ("header", None, "Ghi chú:"),
        ("symbol", "G", "G: Giá trị của giao dịch."),
        ("note", "1", "(1) Ghi chú một."),
        ("general", None, "- Một ý; + không tách"),
    ]


def test_paragraph_rules():
    entries = paragraphs(
        [(1, "Tksth: tổng"), (1, "giá trị."), (1, "T: tổng giá trị,"), (2, "không bao gồm …")]
    )
    assert [(e.key, e.text, e.pages) for e in entries] == [
        ("Tksth", "Tksth: tổng giá trị.", [1, 1]),
        ("T", "T: tổng giá trị, không bao gồm …", [1, 2]),
    ]


def test_chunk_id_suffixes_and_section_labels():
    assert row_chunk_suffix({"kind": "nhom", "key": "II.2"}) == "nhom-ii-2"
    assert row_chunk_suffix({"kind": "loai", "key": "C"}) == "loai-c"
    assert row_chunk_suffix({"kind": "dong", "key": "1"}) == "dong-1"
    assert section_label("II. Khách hàng tổ chức(3)") == "II. Khách hàng tổ chức"
    assert section_name("II. Khách hàng tổ chức(3)") == "Khách hàng tổ chức"
    assert section_label(None) is None and section_name(None) is None
