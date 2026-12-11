import unicodedata

import pytest

from ingestion.metadata import slugify_doc_id


@pytest.mark.parametrize(
    ("doc_id", "slug"),
    [
        ("52/2024/NĐ-CP", "52-2024-nd-cp"),
        ("40/2024/TT-NHNN", "40-2024-tt-nhnn"),
        ("91/2025/QH15", "91-2025-qh15"),
        ("76/VBHN-NHNN", "76-vbhn-nhnn"),
        ("122/2026/VBHN-TT-NHNN", "122-2026-vbhn-tt-nhnn"),
        ("  52/2024/nđ-cp ", "52-2024-nd-cp"),
    ],
)
def test_slugify_doc_id(doc_id, slug):
    assert slugify_doc_id(doc_id) == slug


def test_slugify_decomposed_input_matches_composed():
    decomposed = unicodedata.normalize("NFD", "52/2024/NĐ-CP")
    assert slugify_doc_id(decomposed) == "52-2024-nd-cp"


def test_slugify_strips_vietnamese_tone_marks():
    assert slugify_doc_id("Luật Bảo vệ dữ liệu cá nhân") == "luat-bao-ve-du-lieu-ca-nhan"
