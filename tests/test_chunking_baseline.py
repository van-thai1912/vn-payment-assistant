import pytest

from ingestion.chunking_baseline import (
    build_fixed_chunks,
    covered,
    document_stream,
    uncovered_units,
    window_bounds,
)


def words(n, word="lời"):
    return " ".join([word] * n)


@pytest.mark.parametrize("length", [5_000, 12_345, 1_250, 900])
def test_windows_cover_the_text_with_overlap_and_cut_at_whitespace(length):
    text = (words(length // 4) + " ")[:length].strip()
    bounds = window_bounds(text, size=1200, overlap=200, min_tail=300)
    assert bounds[0][0] == 0
    assert bounds[-1][1] == len(text)
    for (s1, e1), (s2, _e2) in zip(bounds, bounds[1:], strict=False):
        assert e1 - s2 >= 200  # at least `overlap` shared characters
        assert e1 - s2 <= 210  # and only a word more
        assert e1 - s1 <= 1200
        assert text[e1].isspace() and (s2 == 0 or text[s2 - 1].isspace())
    assert bounds[-1][1] - bounds[-1][0] <= 1200 + 300


def test_a_short_tail_joins_the_last_window():
    text = words(330)  # 1,319 characters: a second window would add under 300 new ones
    assert window_bounds(text, size=1200, overlap=200, min_tail=300) == [(0, len(text))]


def test_a_text_without_spaces_is_cut_hard():
    bounds = window_bounds("x" * 3000, size=1200, overlap=200, min_tail=300)
    assert bounds[0] == (0, 1200)
    assert all(e - s <= 1500 for s, e in bounds)


def node(kind, number, text, children=(), title=""):
    return {
        "type": kind,
        "number": number,
        "title": title,
        "text": text,
        "paragraph_pages": [[1, 1]] * len([x for x in text.split("\n") if x]),
        "page_start": 1,
        "page_end": 1,
        "children": list(children),
    }


PARSED = {
    "tree": [
        node(
            "chapter",
            "I",
            "",
            [
                node(
                    "article",
                    "1",
                    "Lời dẫn của điều một:",
                    [
                        node("clause", "1", "1. " + words(150, "khoản")),
                        node(
                            "clause",
                            "2",
                            "2. Khoản hai có điểm:",
                            [node("point", "a", "a) Điểm a.")],
                        ),
                    ],
                    title="Phạm vi",
                ),
                node("article", "2", "Điều không có khoản. " + words(10)),
            ],
            title="QUY ĐỊNH CHUNG",
        )
    ],
    "appendices": [
        {
            "number": "01",
            "title": "BẢNG",
            "text": "dòng một\ndòng hai",
            "line_pages": [9, 9],
            "page_start": 9,
            "footnotes": [],
        }
    ],
    "footnotes": [
        {
            "number": 5,
            "text": "Thông tư sửa đổi có hiệu lực từ ngày 01/7/2026.",
            "action": None,
            "unit": "chuong-I",
            "chapter": "I",
            "section": None,
            "article": None,
            "pages": [3],
            "effective_date": "2026-07-01",
        }
    ],
}
DOC = {
    "doc_id": "9/2026/TT-NHNN",
    "slug": "9-2026-tt-nhnn",
    "title": "Thông tư thử",
    "doc_type": "thong_tu",
    "status": "in_force",
    "consolidated": False,
    "consolidates": [],
    "amended_by": [],
    "effective_date": "2026-01-01",
}


def test_stream_units_follow_the_structure():
    stream = document_stream(PARSED)
    units = [s.unit for s in stream.spans]
    assert units[0] is None  # Chương heading
    assert stream.lines[1] == "Điều 1. Phạm vi"
    assert units[1] == {"article": "1", "clause": None}
    assert {"article": "1", "clause": "2"} in units  # the point a) belongs to khoản 2
    assert units[-4] == {"article": "2", "clause": None}
    assert units[-1] == {"appendix": "01"}
    assert stream.text.count("\n") == len(stream.lines) - 1


def test_covered_counts_only_non_whitespace_overlap():
    stream = document_stream(PARSED)
    article_two = next(s for s in stream.spans if s.unit == {"article": "2", "clause": None})
    units, _ = covered(stream, article_two.start - 1, article_two.start)  # just the newline
    assert units == []
    units, pages = covered(stream, article_two.start, article_two.start + 5)
    assert units == [{"article": "2", "clause": None}]
    assert pages == [1, 1]


def test_fixed_records_cover_every_unit_and_window_notes_on_their_own():
    records = build_fixed_chunks({DOC["slug"]: PARSED}, [DOC], size=300, overlap=100)
    assert uncovered_units(PARSED, records) == []
    expected_ids = [f"{DOC['slug']}#w{i}" for i in range(1, len(records) + 1)]
    assert [r["chunk_id"] for r in records] == expected_ids
    notes = [r for r in records if r["source"] == "note"]
    assert len(notes) == 1
    assert notes[0]["units"] == [{"note": "fn5"}]
    assert notes[0]["text"].startswith("Thông tư sửa đổi")  # no breadcrumb line
    assert all(r["kind"] == "fixed" and r["article"] is None for r in records)
    body = [r for r in records if r["source"] == "body"]
    assert body[-1]["units"][-1] == {"appendix": "01"}
    assert body[-1]["page_end"] == 9
