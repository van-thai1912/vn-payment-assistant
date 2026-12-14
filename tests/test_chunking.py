import json

import pytest

from generation.prompts import provision_label
from ingestion.chunking import (
    ARTICLE_MAX,
    CHUNKS_PATH,
    CLAUSE_MAX,
    LEAD_IN_MAX,
    PART_TARGET,
    build_chunks,
    check_chunks,
)
from ingestion.legal_parser import parse_document

TITLE = "Thông tư thử"
LABEL = f"1/2024/TT-NHNN – {TITLE}"


def meta(**changes):
    doc = {
        "doc_id": "1/2024/TT-NHNN",
        "slug": "t",
        "title": TITLE,
        "doc_type": "thong_tu",
        "issuer": "Ngân hàng Nhà nước Việt Nam",
        "issued_date": "2024-07-17",
        "effective_date": "2024-07-17",
        "status": "in_force",
        "consolidated": False,
        "consolidates": [],
        "amended_by": [],
    }
    doc.update(changes)
    return doc


def page(number, *blocks, footnotes=()):
    text = f"<<<PAGE {number}>>>\n" + "\n\n".join(blocks)
    if footnotes:
        text += "\n\n<<<FOOTNOTES>>>\n" + "\n\n".join(footnotes)
    return text + "\n"


def chunks_for(*pages, **changes):
    doc = meta(**changes)
    parsed = parse_document("".join(pages), doc)
    return {c["chunk_id"]: c for c in build_chunks({doc["slug"]: parsed}, [doc])}


def sentence(n, start="Nội dung"):
    """About n characters of text that ends with a full stop."""
    text = start
    while len(text) < n - 1:
        text += " quy định"
    return text + "."


def content_lines(chunk):
    return chunk["text"].split("\n")[1:]


AMENDED = (
    "được sửa đổi theo quy định tại khoản {k} Điều 10 của Thông tư số 41/2025/TT-NHNN,"
    " có hiệu lực kể từ ngày 05/11/2025."
)


# --- one chunk per article --------------------------------------------------------------------


def test_short_article_is_one_chunk_with_a_breadcrumb():
    chunks = chunks_for(
        page(
            1,
            "Chương I",
            "QUY ĐỊNH CHUNG",
            "Mục 1",
            "DỊCH VỤ VÍ ĐIỆN TỬ",
            "Điều 1. Phạm vi điều chỉnh",
            "Thông tư này quy định về ví điện tử./.",
        )
    )
    (chunk,) = chunks.values()
    assert chunk["chunk_id"] == "t#d1" and chunk["kind"] == "article"
    assert chunk["text"].split("\n") == [
        f"{LABEL} > Chương I. QUY ĐỊNH CHUNG > Mục 1. DỊCH VỤ VÍ ĐIỆN TỬ > Điều 1. Phạm vi điều"
        " chỉnh",
        "Thông tư này quy định về ví điện tử./.",
    ]
    assert (chunk["chapter"], chunk["section"], chunk["article"]) == ("I", "1", "1")
    assert chunk["article_title"] == "Phạm vi điều chỉnh"
    assert (chunk["clause"], chunk["part"], chunk["appendix"]) == (None, None, None)
    assert chunk["char_count"] == len(chunk["text"])
    assert chunk["effective_from"] == "2024-07-17" and chunk["amendments"] == []
    assert (chunk["page_start"], chunk["page_end"]) == (1, 1)
    assert chunk["doc_id"] == "1/2024/TT-NHNN" and chunk["doc_status"] == "in_force"


def test_breadcrumb_without_chapter_or_section():
    chunks = chunks_for(page(1, "Điều 1. Sửa đổi Điều 8", "1. Bãi bỏ điểm c khoản 7./."))
    assert chunks["t#d1"]["text"].split("\n")[0] == f"{LABEL} > Điều 1. Sửa đổi Điều 8"


# --- split by khoản, điểm and paragraphs ------------------------------------------------------


def test_long_article_becomes_one_chunk_per_clause_with_the_intro_repeated():
    intro = "Trong Thông tư này, các từ ngữ sau đây được hiểu như sau:"
    clauses = [sentence(500, f"{n}. Khái niệm") for n in ("1", "1a", "2", "3")]
    chunks = chunks_for(page(1, "Điều 1. Giải thích từ ngữ", intro, *clauses, "Điều 2. Hết./."))
    assert sum(len(c) for c in clauses) > ARTICLE_MAX
    ids = [i for i in chunks if i.startswith("t#d1")]
    assert ids == ["t#d1-k1", "t#d1-k1a", "t#d1-k2", "t#d1-k3"]
    for chunk_id, clause in zip(ids, clauses, strict=True):
        chunk = chunks[chunk_id]
        assert chunk["kind"] == "clause" and chunk["part"] is None
        assert content_lines(chunk) == [intro, clause]
    assert chunks["t#d1-k1a"]["clause"] == "1a"
    assert chunks["t#d2"]["kind"] == "article"


def test_long_clause_is_split_between_points_with_its_lead_in_repeated():
    points = [sentence(450, f"{letter}) Biện pháp") for letter in "abcdđeg"]
    chunks = chunks_for(
        page(1, "Điều 1. Trách nhiệm", "1. Tổ chức phải báo cáo định kỳ.", "2. Tổ chức phải:"),
        page(2, *points, "Điều 2. Hết./."),
    )
    assert sum(len(p) for p in points) > CLAUSE_MAX
    parts = [c for i, c in chunks.items() if i.startswith("t#d1-k2-p")]
    assert [c["part"] for c in parts] == list(range(1, len(parts) + 1)) and len(parts) >= 3
    seen = []
    for k, chunk in enumerate(parts, start=1):
        lines = content_lines(chunk)
        assert lines[0] == "2. Tổ chức phải:"  # the short lead-in is repeated
        assert all(line in points for line in lines[1:])  # whole điểm only
        assert len("\n".join(lines[1:])) <= PART_TARGET
        assert chunk["kind"] == "clause" and chunk["clause"] == "2"
        # The lead-in (page 1) counts only where it first appears.
        assert (chunk["page_start"], chunk["page_end"]) == ((1 if k == 1 else 2), 2)
        seen += lines[1:]
    assert seen == points
    assert content_lines(chunks["t#d1-k1"]) == ["1. Tổ chức phải báo cáo định kỳ."]


def test_long_quoted_article_without_clauses_is_split_between_paragraphs():
    quoted = ["“Điều 41. Trách nhiệm phối hợp"] + [
        sentence(400, f"{n}. Trường hợp") for n in range(1, 9)
    ]
    quoted[-1] = quoted[-1] + "”"
    chunks = chunks_for(page(1, "Điều 1. Sửa đổi, bổ sung Điều 41", *quoted, "Điều 2. Hết./."))
    parts = [c for i, c in chunks.items() if i.startswith("t#d1-p")]
    assert len(parts) >= 3 and all(c["kind"] == "article" for c in parts)
    assert [line for c in parts for line in content_lines(c)] == quoted
    assert all(c["char_count"] <= PART_TARGET + 400 for c in parts)


def test_long_lead_in_appears_only_in_the_first_part():
    lead = sentence(LEAD_IN_MAX + 50, "2. Tổ chức phải thực hiện các nội dung sau đây và") + ":"
    points = [sentence(600, f"{letter}) Biện pháp") for letter in "abcde"]
    chunks = chunks_for(page(1, "Điều 1. Trách nhiệm", "1. Một.", lead, *points, "Điều 2. Hết./."))
    parts = [c for i, c in chunks.items() if i.startswith("t#d1-k2-p")]
    assert content_lines(parts[0])[0] == lead
    assert all(lead not in content_lines(c) for c in parts[1:])


# --- amendments, repealed units, effective dates ----------------------------------------------


def amended_doc_pages():
    return page(
        1,
        "Điều 1. Hạn mức giao dịch[^3]",
        "1.[^1] Tổng hạn mức tối đa là 100 triệu đồng.",
        "2.[^2] (được bãi bỏ)",
        "3. Tổ chức kiểm tra hạn mức.",
        "Điều 2. Tổ chức thực hiện",
        "Thông tư này có hiệu lực./.",
        footnotes=[
            "[^3] Điều này được sửa đổi theo quy định tại Điều 1 của Thông tư số 22/2026/TT-NHNN,"
            " có hiệu lực kể từ ngày 19/5/2026.",
            "[^1] Khoản này " + AMENDED.format(k=1),
            "[^2] Khoản này được bãi bỏ theo quy định tại khoản 2 Điều 10 của Thông tư số"
            " 41/2025/TT-NHNN, có hiệu lực kể từ ngày 05/11/2025.",
        ],
    )


def test_amendment_notes_and_repealed_text():
    chunk = chunks_for(amended_doc_pages())["t#d1"]
    assert content_lines(chunk) == [
        "1. Tổng hạn mức tối đa là 100 triệu đồng.",
        "2. (được bãi bỏ theo Thông tư 41/2025/TT-NHNN, từ 05/11/2025)",
        "3. Tổ chức kiểm tra hạn mức.",
        "Ghi chú: Khoản 1 được sửa đổi theo khoản 1 Điều 10 Thông tư 41/2025/TT-NHNN, hiệu lực"
        " từ 05/11/2025.",
        "Ghi chú: Khoản 2 được bãi bỏ theo khoản 2 Điều 10 Thông tư 41/2025/TT-NHNN, hiệu lực"
        " từ 05/11/2025.",
        "Ghi chú: Điều 1 được sửa đổi theo Điều 1 Thông tư 22/2026/TT-NHNN, hiệu lực từ"
        " 19/05/2026.",
    ]
    assert [a["footnote"] for a in chunk["amendments"]] == [1, 2, 3]
    assert chunk["amendments"][1] == {
        "footnote": 2,
        "action": "bãi bỏ",
        "scope": "Khoản",
        "source_doc": "41/2025/TT-NHNN",
        "source_provision": "khoản 2 Điều 10",
        "effective_date": "2025-11-05",
        "raw": "Khoản này được bãi bỏ theo quy định tại khoản 2 Điều 10 của Thông tư số"
        " 41/2025/TT-NHNN, có hiệu lực kể từ ngày 05/11/2025.",
    }
    assert chunk["effective_from"] == "2026-05-19"  # the latest amendment
    assert chunk["repealed"] is False


def test_article_footnotes_apply_to_every_clause_chunk():
    clauses = [sentence(700, f"{n}. Nội dung khoản") for n in (1, 2, 3)]
    chunks = chunks_for(
        page(
            1,
            "Điều 1. Trách nhiệm phối hợp[^4]",
            *clauses,
            "Điều 2. Hết./.",
            footnotes=["[^4] Điều này " + AMENDED.format(k=4)],
        )
    )
    for n in (1, 2, 3):
        chunk = chunks[f"t#d1-k{n}"]
        assert chunk["text"].endswith(
            "Ghi chú: Điều 1 được sửa đổi theo khoản 4 Điều 10 Thông tư 41/2025/TT-NHNN, hiệu lực"
            " từ 05/11/2025."
        )
        assert chunk["effective_from"] == "2025-11-05"


def test_effective_from_rules():
    vbhn = {
        "consolidated": True,
        "base_effective_date": "2024-07-17",
        "effective_date": "2026-05-19",
    }
    undated = page(
        1,
        "Điều 1. A",
        "1.[^1] Nội dung sửa đổi.",
        "Điều 2. B",
        "Nội dung gốc./.",
        footnotes=["[^1] Khoản này được sửa đổi theo quy định tại Điều 3 của Thông tư số"
                   " 77/2025/TT-NHNN."],
    )  # fmt: skip
    chunks = chunks_for(undated, **vbhn)
    assert chunks["t#d1"]["effective_from"] == "2026-05-19"  # amended, no date: the document's
    assert chunks["t#d2"]["effective_from"] == "2024-07-17"  # unamended consolidated: the base
    plain = chunks_for(undated, effective_date="2025-01-01")
    assert plain["t#d2"]["effective_from"] == "2025-01-01"


def test_repealed_clause_chunk_is_flagged():
    clauses = [sentence(900, "1. Nội dung"), "2.[^1] (được bãi bỏ)", sentence(900, "3. Nội dung")]
    chunks = chunks_for(
        page(
            1,
            "Điều 1. A",
            *clauses,
            "Điều 2. Hết./.",
            footnotes=[
                "[^1] Khoản này được bãi bỏ theo quy định tại Điều 8 của Thông tư số"
                " 41/2025/TT-NHNN, có hiệu lực kể từ ngày 05/11/2025."
            ],
        )  # fmt: skip
    )
    assert chunks["t#d1-k2"]["repealed"] is True
    assert content_lines(chunks["t#d1-k2"])[0] == (
        "2. (được bãi bỏ theo Thông tư 41/2025/TT-NHNN, từ 05/11/2025)"
    )
    assert chunks["t#d1-k1"]["repealed"] is False


# --- appendices and notes ---------------------------------------------------------------------


def test_kept_appendix_is_split_at_line_boundaries():
    rows = [f"Giao dịch loại {n} có giá trị trên {n} triệu đồng mỗi ngày" for n in range(60)]
    chunks = chunks_for(
        page(1, "Điều 1. Phạm vi", "Thông tư này có hiệu lực./.", "KT. THỐNG ĐỐC"),
        page(
            2,
            "PHỤ LỤC 03[^9]\nPHÂN LOẠI GIAO DỊCH THANH TOÁN TRỰC TUYẾN",
            "\n".join(rows[:30]),
            footnotes=[
                "[^9] Phụ lục này được thay thế theo quy định tại Điều 10 của Thông tư số"
                " 77/2025/TT-NHNN."
            ],
        ),  # fmt: skip
        page(3, "\n".join(rows[30:])),
    )
    parts = [c for i, c in chunks.items() if i.startswith("t#pl03-p")]
    assert len(parts) >= 2 and [c["part"] for c in parts] == list(range(1, len(parts) + 1))
    first = parts[0]
    assert first["text"].split("\n")[0] == (
        f"{LABEL} > Phụ lục 03. PHÂN LOẠI GIAO DỊCH THANH TOÁN TRỰC TUYẾN"
    )
    assert first["kind"] == "appendix" and first["appendix"] == "03"
    note = "Ghi chú: Phụ lục 03 được thay thế theo Điều 10 Thông tư 77/2025/TT-NHNN."
    assert all(c["text"].endswith(note) for c in parts)
    body = [line for c in parts for line in content_lines(c) if not line.startswith("Ghi chú")]
    assert body == rows
    assert (first["page_start"], parts[-1]["page_end"]) == (2, 3)


def test_footnotes_without_action_become_note_chunks():
    chunks = chunks_for(
        page(
            1,
            "THÔNG TƯ[^1]",
            "Chương I",
            "ĐIỀU KHOẢN THI HÀNH[^7],[^8]",
            "Điều 1. Hiệu lực thi hành",
            "1.[^2] Thông tư này có hiệu lực./.",
            footnotes=[
                "[^1] Thông tư số 41/2025/TT-NHNN có căn cứ ban hành như sau:",
                "[^7] Điều 26 và Điều 27 của Thông tư số 41/2025/TT-NHNN, có hiệu lực kể từ ngày"
                " 05/11/2025 quy định như sau:",
                "“Điều 27. Điều khoản thi hành\n1. Thông tư này có hiệu lực từ ngày 05 tháng 11"
                " năm 2025./.”",
                "[^8] Điều 5 của Thông tư số 22/2026/TT-NHNN quy định như sau:",
                "[^2] Khoản này " + AMENDED.format(k=1),
            ],
        )
    )
    note = chunks["t#fn7"]
    assert note["kind"] == "note" and note["chapter"] == "I"
    assert note["text"].split("\n") == [
        f"{LABEL} > Chương I. ĐIỀU KHOẢN THI HÀNH > Ghi chú [7]",
        "Điều 26 và Điều 27 của Thông tư số 41/2025/TT-NHNN, có hiệu lực kể từ ngày 05/11/2025"
        " quy định như sau:",
        "“Điều 27. Điều khoản thi hành",
        "1. Thông tư này có hiệu lực từ ngày 05 tháng 11 năm 2025./.”",
    ]
    assert note["effective_from"] == "2025-11-05" and note["amendments"] == []
    assert chunks["t#fn8"]["effective_from"] is None
    assert "t#fn1" not in chunks  # preamble footnote
    assert "t#fn2" not in chunks  # an amendment: a note line in the article chunk instead


def test_pending_amendment_note_comes_from_metadata():
    amending = meta(
        doc_id="436/2026/NĐ-CP",
        slug="436-2026-nd-cp",
        title="Nghị định sửa đổi, bổ sung một số điều của Nghị định số 52/2024/NĐ-CP",
        doc_type="nghi_dinh",
        issued_date="2026-12-05",
        effective_date="2027-03-01",
        status="not_yet_effective",
    )
    doc = meta(amended_by=["436/2026/NĐ-CP", "99/2099/TT-NHNN"])
    parsed = parse_document(page(1, "Điều 1. A", "Nội dung./."), doc)
    chunks = {c["chunk_id"]: c for c in build_chunks({"t": parsed}, [doc, amending])}
    note = chunks["t#amended-by-436-2026-nd-cp"]
    assert note["text"].split("\n") == [
        f"{LABEL} > Được sửa đổi, bổ sung bởi 436/2026/NĐ-CP",
        "Văn bản sửa đổi, bổ sung: 436/2026/NĐ-CP – Nghị định sửa đổi, bổ sung một số điều của"
        " Nghị định số 52/2024/NĐ-CP.",
        "Ngày ban hành: 05/12/2026. Ngày có hiệu lực: 01/03/2027. Tình trạng: chưa có hiệu lực.",
        "Toàn văn chưa có trong kho dữ liệu.",
    ]
    assert note["kind"] == "note" and note["effective_from"] == "2027-03-01"
    assert note["page_start"] is None
    assert len(chunks) == 2  # 99/2099 is not in the metadata: no note
    assert "Ghi chú" not in chunks["t#d1"]["text"]
    # Once the amending text is in the corpus, the note goes away.
    other = parse_document(page(1, "Điều 1. B", "Nội dung./."), amending)
    both = build_chunks({"t": parsed, "436-2026-nd-cp": other}, [doc, amending])
    assert not any("amended-by" in c["chunk_id"] for c in both)


# --- articles repealed by a later document (metadata: repealed_parts) --------------------------

REPEALER = meta(
    doc_id="22/2026/TT-NHNN",
    slug="22-2026-tt-nhnn",
    title="Thông tư sửa đổi, bổ sung một số điều",
    issued_date="2026-05-19",
    effective_date="2026-05-19",
)
REPEAL_NOTE = (
    "Ghi chú: Điều 1 được bãi bỏ theo khoản 2 Điều 6 Thông tư 22/2026/TT-NHNN, hiệu lực từ"
    " 19/05/2026."
)


def test_repealed_article_is_flagged_in_every_chunk_with_a_note():
    clauses = [sentence(900, f"{k}. Nội dung khoản") for k in (1, 2, 3)]
    doc = meta(
        status="partially_repealed",
        effective_date="2025-11-05",
        amended_by=["22/2026/TT-NHNN"],
        repealed_parts=[
            {
                "articles": ["1"],
                "repealed_by": "22/2026/TT-NHNN",
                "provision": "khoản 2 Điều 6",
                "effective_date": "2026-05-19",
            }
        ],
    )
    pages = page(1, "Điều 1. Trách nhiệm phối hợp", *clauses, "Điều 2. Hiệu lực", "Có hiệu lực./.")
    parsed = parse_document(pages, doc)
    chunks = {c["chunk_id"]: c for c in build_chunks({"t": parsed}, [doc, REPEALER])}
    repealed = [chunks[f"t#d1-k{k}"] for k in (1, 2, 3)]
    for chunk in repealed:
        assert chunk["repealed"] is True
        assert chunk["text"].endswith("\n" + REPEAL_NOTE)
        assert chunk["char_count"] == len(chunk["text"])
        assert chunk["amendments"] == [
            {
                "footnote": None,
                "action": "bãi bỏ",
                "scope": "Điều",
                "source_doc": "22/2026/TT-NHNN",
                "source_provision": "khoản 2 Điều 6",
                "effective_date": "2026-05-19",
                "raw": None,
            }
        ]
        assert chunk["effective_from"] == "2025-11-05"  # when the text took effect
        assert chunk["doc_status"] == "partially_repealed"
    other = chunks["t#d2"]
    assert other["repealed"] is False and "Ghi chú" not in other["text"]
    assert other["amendments"] == []


def test_no_pending_note_for_an_amending_text_a_consolidated_text_holds():
    vbhn = meta(
        slug="t-vbhn",
        title=f"{TITLE} (văn bản hợp nhất)",
        consolidated=True,
        consolidates=["1/2024/TT-NHNN", "22/2026/TT-NHNN"],
        base_effective_date="2024-07-17",
    )
    later = meta(
        doc_id="436/2026/NĐ-CP",
        slug="436-2026-nd-cp",
        title="Nghị định sửa đổi",
        doc_type="nghi_dinh",
        issued_date="2026-12-05",
        effective_date="2027-03-01",
        status="not_yet_effective",
    )
    doc = meta(status="amended", amended_by=["22/2026/TT-NHNN", "436/2026/NĐ-CP"])
    metadata = [vbhn, doc, REPEALER, later]
    parsed = {
        "t": parse_document(page(1, "Điều 1. A", "Nội dung./."), doc),
        "t-vbhn": parse_document(page(1, "Điều 1. A", "Nội dung mới./."), vbhn),
    }
    ids = {c["chunk_id"] for c in build_chunks(parsed, metadata)}
    # The check is on the amending text: the VBHN holds 22/2026, nothing holds 436/2026.
    assert "t#amended-by-22-2026-tt-nhnn" not in ids
    assert "t#amended-by-436-2026-nd-cp" in ids
    # Without the VBHN in the corpus, 22/2026 gets its note again.
    alone = {c["chunk_id"] for c in build_chunks({"t": parsed["t"]}, metadata)}
    assert "t#amended-by-22-2026-tt-nhnn" in alone


def test_quoted_application_dates_go_into_the_note_and_effective_from():
    rows = [f"Giao dịch loại {n} có giá trị trên {n} triệu đồng" for n in range(5)]
    chunks = chunks_for(
        page(1, "Điều 1. Phạm vi", "Thông tư này có hiệu lực./.", "KT. THỐNG ĐỐC"),
        page(
            2,
            "PHỤ LỤC 01[^9]\nPHÂN LOẠI GIAO DỊCH THANH TOÁN TRỰC TUYẾN",
            "\n".join(rows),
            footnotes=[
                "[^9] Phụ lục này được thay thế theo quy định tại Điều 10 của Thông tư số"
                " 77/2025/TT-NHNN.\nKhoản 2 và khoản 3 Điều 12 của Thông tư số 77/2025/TT-NHNN"
                " quy định:\n“2. Đối với các đơn vị phục vụ cả khách hàng cá nhân và tổ chức, thời"
                " gian áp dụng các quy định tại Điều 3, Điều 10 Thông tư này kể từ ngày 01 tháng 7"
                " năm 2026.\n3. Đối với các đơn vị chỉ phục vụ khách hàng tổ chức, thời gian áp"
                " dụng các quy định tại Điều 3, Điều 10 Thông tư này kể từ ngày 01 tháng 10 năm"
                " 2026./.”"
            ],
        ),
        effective_date="2026-03-01",
    )
    chunk = chunks["t#pl01-p1"]
    assert chunk["text"].endswith(
        "Ghi chú: Phụ lục 01 được thay thế theo Điều 10 Thông tư 77/2025/TT-NHNN, áp dụng từ"
        " 01/07/2026 đối với các đơn vị phục vụ cả khách hàng cá nhân và tổ chức; từ 01/10/2026"
        " đối với các đơn vị chỉ phục vụ khách hàng tổ chức (khoản 2, khoản 3 Điều 12 Thông tư"
        " 77/2025/TT-NHNN)."
    )
    assert chunk["effective_from"] == "2026-07-01"  # the earliest application date
    assert [a["date"] for a in chunk["amendments"][0]["application_dates"]] == [
        "2026-07-01",
        "2026-10-01",
    ]
    assert "application_dates" not in chunks["t#d1"]  # other records keep their fields


PL01_ROWS = ("i-1", "i-2", "i-3", "i-4", "ii-1", "ii-2", "ii-3")
TT77_DATED = [
    "50-2024-tt-nhnn-vbhn#d3-k3",
    *(f"50-2024-tt-nhnn-vbhn#pl01-nhom-{k}" for k in PL01_ROWS),
    *(f"50-2024-tt-nhnn-vbhn#pl02-loai-{t}" for t in "abcd"),
    *(f"50-2024-tt-nhnn-vbhn#pl04-loai-{t}" for t in "efg"),
]


def dated_line(chunk):
    """The chunk's last note line: the last line, or the line before its legend."""
    lines = chunk["text"].split("\n")
    return lines[chunk["legend_line"] - 1] if chunk.get("legend_line") else lines[-1]


def test_real_chunks_date_the_tt77_article_3_and_10_changes():
    if not CHUNKS_PATH.exists():
        pytest.skip("chunks.jsonl is not built")
    with CHUNKS_PATH.open(encoding="utf-8") as fh:
        chunks = [json.loads(line) for line in fh]
    dated = [c for c in chunks if any(a.get("application_dates") for a in c["amendments"])]
    assert sorted(c["chunk_id"] for c in dated) == sorted(TT77_DATED)
    for chunk in dated:
        assert chunk["effective_from"] == "2026-07-01", chunk["chunk_id"]
        assert "áp dụng từ 01/07/2026 đối với" in dated_line(chunk)


def test_real_chunks_mark_only_41_2025_articles_16_to_18_as_repealed():
    if not CHUNKS_PATH.exists():
        pytest.skip("chunks.jsonl is not built")
    with CHUNKS_PATH.open(encoding="utf-8") as fh:
        chunks = [json.loads(line) for line in fh]
    noted = sorted(
        c["chunk_id"] for c in chunks if "theo khoản 2 Điều 6 Thông tư 22/2026" in c["text"]
    )
    assert noted == [
        "41-2025-tt-nhnn#d16-p1",
        "41-2025-tt-nhnn#d16-p2",
        "41-2025-tt-nhnn#d16-p3",
        "41-2025-tt-nhnn#d17",
        "41-2025-tt-nhnn#d18",
    ]
    assert all(c["repealed"] for c in chunks if c["chunk_id"] in noted)
    assert not any("amended-by-22-2026" in c["chunk_id"] for c in chunks)


# --- checks -----------------------------------------------------------------------------------


def _chunk(chunk_id, text, kind="article", title="A"):
    return {
        "chunk_id": chunk_id,
        "text": text,
        "char_count": len(text),
        "kind": kind,
        "article_title": title,
    }


def test_check_chunks_flags_leftovers_empty_long_and_duplicate_chunks():
    checks = check_chunks(
        [
            _chunk("a#d1", "crumb\nví điện tử[^2]"),
            _chunk("a#d2", "crumb\nCÔNG BÁO/Số 1/Ngày 1-1-2024"),
            _chunk("a#d3", "crumb > Điều 3. Bãi bỏ khoản 4 Điều 24"),
            _chunk("a#pl01-p1", "crumb", kind="appendix", title=None),
            _chunk("a#d4", "crumb\n" + "x" * 3001),
            _chunk("a#d4", "crumb\n<<<PAGE 2>>>"),
        ]
    )
    assert [x["chunk_id"] for x in checks["leftovers"]] == ["a#d1", "a#d2", "a#d4"]
    assert checks["title_only"] == ["a#d3"]
    assert checks["empty"] == ["a#pl01-p1"]
    assert [x["chunk_id"] for x in checks["over_max"]] == ["a#d4"]
    assert checks["duplicate_ids"] == ["a#d4"]


# --- appendix tables: one chunk per row -------------------------------------------------------

TABLE_PAGE = page(
    2,
    "PHỤ LỤC 01[^9]\nPHÂN LOẠI GIAO DỊCH THANH TOÁN TRỰC TUYẾN",
    "(Ban hành kèm theo Thông tư số 77/2025/TT-NHNN)",
    "<<<TABLE>>>\n"
    "STT | Loại hình giao dịch | Giao dịch loại A | Giao dịch loại B\n"
    "I | Khách hàng cá nhân |  | \n"
    "1 | Nhóm I.1: Chuyển tiền của một khách hàng. | Tất cả các giao dịch. | \n"
    "2 | Nhóm I.2: Thanh toán hàng hóa. | G + T ≤ 5 triệu VND. | G + T > 5 triệu VND.\n"
    "<<<END TABLE>>>",
    "Ghi chú:\nG: Giá trị của giao dịch.\nT: Tổng giá trị giao dịch trong ngày.\n(1) Một ghi chú.",
    footnotes=[
        "[^9] Phụ lục này được thay thế theo quy định tại Điều 10 của Thông tư số 77/2025/TT-NHNN."
    ],
)
TABLE_NOTE = "Ghi chú: Phụ lục 01 được thay thế theo Điều 10 Thông tư 77/2025/TT-NHNN."
CRUMB = f"{LABEL} > Phụ lục 01. PHÂN LOẠI GIAO DỊCH THANH TOÁN TRỰC TUYẾN > I. Khách hàng cá nhân"


def test_a_table_appendix_gets_one_chunk_per_row_with_the_legend_last():
    chunks = chunks_for(
        page(1, "Điều 1. Phạm vi", "Thông tư này có hiệu lực./.", "KT. THỐNG ĐỐC"), TABLE_PAGE
    )
    appendix = {i: c for i, c in chunks.items() if c["kind"] == "appendix"}
    assert list(appendix) == ["t#pl01-nhom-i-1", "t#pl01-nhom-i-2"]
    first, second = appendix.values()
    assert first["text"].split("\n") == [
        f"{CRUMB} > Nhóm I.1",
        "Nhóm I.1 – Loại hình giao dịch: Chuyển tiền của một khách hàng.",
        "Nhóm I.1 – Giao dịch loại A: Tất cả các giao dịch.",
        "Nhóm I.1 – Giao dịch loại B: (để trống)",
        "(Ban hành kèm theo Thông tư số 77/2025/TT-NHNN)",
        TABLE_NOTE,
    ]
    assert first["legend_line"] is None  # its cells use no symbol: no legend
    assert second["text"].split("\n") == [
        f"{CRUMB} > Nhóm I.2",
        "Nhóm I.2 – Loại hình giao dịch: Thanh toán hàng hóa.",
        "Nhóm I.2 – Giao dịch loại A: G + T ≤ 5 triệu VND.",
        "Nhóm I.2 – Giao dịch loại B: G + T > 5 triệu VND.",
        "(Ban hành kèm theo Thông tư số 77/2025/TT-NHNN)",
        TABLE_NOTE,
        "Ghi chú:",
        "G: Giá trị của giao dịch.",
        "T: Tổng giá trị giao dịch trong ngày.",
    ]  # the note (1) is not used by this row
    assert second["legend_line"] == 6
    assert {k: second[k] for k in ("appendix", "appendix_row", "appendix_row_name")} == {
        "appendix": "01",
        "appendix_row": "I.2",
        "appendix_row_name": "Nhóm I.2",
    }
    assert second["appendix_section"] == "Khách hàng cá nhân" and second["part"] is None
    assert (second["page_start"], second["page_end"]) == (2, 2)
    assert second["char_count"] == len(second["text"])
    assert provision_label(second) == "Phụ lục 01, nhóm I.2"
    article = chunks["t#d1"]
    assert article["legend_line"] is None and article["appendix_row"] is None


def test_real_appendix_chunks_are_one_per_row_with_dates_before_the_legend():
    if not CHUNKS_PATH.exists():
        pytest.skip("chunks.jsonl is not built")
    with CHUNKS_PATH.open(encoding="utf-8") as fh:
        chunks = [json.loads(line) for line in fh]
    appendix = [c for c in chunks if c["kind"] == "appendix"]
    assert [c["chunk_id"].split("#")[1] for c in appendix] == [
        *(f"pl01-nhom-{k}" for k in PL01_ROWS),
        *(f"pl02-loai-{t}" for t in "abcd"),
        "pl03-dong-1",
        *(f"pl04-loai-{t}" for t in "efg"),
    ]
    for chunk in appendix:
        lines = chunk["text"].split("\n")
        legend = chunk["legend_line"]
        if legend is not None:
            assert lines[legend] == "Ghi chú:", chunk["chunk_id"]
        note_end = legend if legend is not None else len(lines)
        notes = lines[note_end - len(chunk["amendments"]) : note_end]
        assert all(line.startswith("Ghi chú: Phụ lục") for line in notes), chunk["chunk_id"]
        assert lines[note_end - len(chunk["amendments"]) - 1].startswith("(")  # the intro
    by_id = {c["chunk_id"].split("#")[1]: c for c in appendix}
    assert by_id["pl01-nhom-i-1"]["legend_line"] is None
    assert by_id["pl01-nhom-ii-2"]["appendix_section"] == "Khách hàng tổ chức"
    assert by_id["pl03-dong-1"]["amendments"] == []  # Phụ lục 03 was not replaced
