import copy
from datetime import date

import pytest

from ingestion.metadata import (
    METADATA_PATH,
    REQUIRED_FIELDS,
    is_allowed_url,
    load_metadata,
    slugify_doc_id,
    validate_documents,
    validate_entry,
)


@pytest.fixture(scope="module")
def docs():
    return load_metadata(METADATA_PATH)


def test_metadata_is_valid(docs):
    assert validate_documents(docs) == []


def test_metadata_has_documents(docs):
    assert len(docs) >= 5


def test_every_entry_has_all_required_fields(docs):
    for doc in docs:
        assert set(REQUIRED_FIELDS) <= set(doc), doc.get("slug")


def test_dates_are_iso(docs):
    for doc in docs:
        for field in ("issued_date", "effective_date"):
            assert date.fromisoformat(doc[field]).isoformat() == doc[field]


def test_slugs_are_unique_and_derived_from_doc_id(docs):
    slugs = [doc["slug"] for doc in docs]
    assert len(slugs) == len(set(slugs))
    for doc in docs:
        base = slugify_doc_id(doc["doc_id"])
        assert doc["slug"] == base or doc["slug"].startswith(base + "-")


def test_local_path_matches_slug(docs):
    for doc in docs:
        assert doc["local_path"].startswith(f"data/raw/{doc['slug']}.")


def test_source_urls_are_official(docs):
    for doc in docs:
        assert doc["source_url"] == "" or is_allowed_url(doc["source_url"]), doc["slug"]


# --- the validator itself catches bad entries -------------------------------------------------

GOOD = {
    "doc_id": "52/2024/NĐ-CP",
    "slug": "52-2024-nd-cp",
    "title": "Nghị định quy định về thanh toán không dùng tiền mặt",
    "doc_type": "nghi_dinh",
    "issuer": "Chính phủ",
    "issued_date": "2024-05-15",
    "effective_date": "2024-07-01",
    "status": "in_force",
    "consolidated": False,
    "consolidates": [],
    "amended_by": [],
    "source_url": "https://congbaocdn.chinhphu.vn/x/52-2024-nd-cp.pdf",
    "local_path": "data/raw/52-2024-nd-cp.pdf",
    "sha256": "",
    "retrieved_at": "",
    "notes": "",
}


def _with(**changes):
    entry = copy.deepcopy(GOOD)
    entry.update(changes)
    return entry


def test_good_entry_passes():
    assert validate_entry(GOOD) == []


def test_missing_field_is_reported():
    entry = copy.deepcopy(GOOD)
    del entry["effective_date"]
    assert any("missing field 'effective_date'" in e for e in validate_entry(entry))


@pytest.mark.parametrize("bad_date", ["15/05/2024", "2024-5-15", "2024-02-30", "2024-05-15T00:00"])
def test_non_iso_date_is_reported(bad_date):
    assert any("ISO date" in e for e in validate_entry(_with(issued_date=bad_date)))


@pytest.mark.parametrize(
    ("changes", "fragment"),
    [
        ({"slug": "52-2024-ND-CP"}, "lowercase"),
        ({"slug": "41-2025-tt-nhnn"}, "slug must be"),
        ({"local_path": "data/raw/other.pdf"}, "local_path"),
        ({"local_path": "data/raw/52-2024-nd-cp.txt"}, "local_path"),
        ({"source_url": "https://thuvienphapluat.vn/x.pdf"}, "allowed official site"),
        ({"source_url": "https://evil-datafiles.chinhphu.vn.example.com/x.pdf"}, "allowed"),
        ({"sha256": "abc"}, "sha256"),
        ({"retrieved_at": "2026-12-11T10:00:00"}, "UTC offset"),
        ({"doc_type": "decree"}, "doc_type"),
        ({"status": "active"}, "status"),
        ({"consolidated": "yes"}, "true or false"),
        ({"consolidated": True}, "consolidates"),
        ({"consolidates": ["40/2024/TT-NHNN"]}, "must be empty"),
        ({"title": ""}, "'title' must not be empty"),
    ],
)
def test_bad_values_are_reported(changes, fragment):
    errors = validate_entry(_with(**changes))
    assert any(fragment in e for e in errors), errors


def test_valid_optional_values_pass():
    entry = _with(
        sha256="a" * 64,
        retrieved_at="2026-12-11T19:30:00+07:00",
        slug="52-2024-nd-cp-goc",
        local_path="data/raw/52-2024-nd-cp-goc.docx",
    )
    assert validate_entry(entry) == []


def _consolidated(**changes):
    return _with(consolidated=True, consolidates=["52/2024/NĐ-CP"], **changes)


def test_consolidated_entry_with_base_effective_date_passes():
    assert validate_entry(_consolidated(base_effective_date="2024-07-01")) == []


@pytest.mark.parametrize("changes", [{}, {"base_effective_date": ""}])
def test_consolidated_entry_needs_base_effective_date(changes):
    errors = validate_entry(_consolidated(**changes))
    assert any("'base_effective_date' is required" in e for e in errors), errors


@pytest.mark.parametrize("bad_date", ["01/07/2024", "2024-02-30", 20240701])
def test_bad_base_effective_date_is_reported(bad_date):
    errors = validate_entry(_consolidated(base_effective_date=bad_date))
    assert any("base_effective_date" in e and "ISO date" in e for e in errors), errors


@pytest.mark.parametrize("value", ["", "2024-07-01"])
def test_base_effective_date_is_optional_for_other_texts(value):
    assert validate_entry(_with(base_effective_date=value)) == []


def test_consolidated_texts_in_metadata_have_base_effective_date(docs):
    for doc in docs:
        if doc["consolidated"]:
            assert doc.get("base_effective_date"), doc["slug"]
            assert doc["base_effective_date"] <= doc["effective_date"], doc["slug"]


def test_duplicate_slugs_are_reported():
    errors = validate_documents([copy.deepcopy(GOOD), copy.deepcopy(GOOD)])
    assert any("duplicate slug" in e for e in errors)


@pytest.mark.parametrize(
    ("url", "allowed"),
    [
        ("https://datafiles.chinhphu.vn/cpp/files/vbpq/2024/5/52-nd-cp.signed.pdf", True),
        ("https://congbaocdn.chinhphu.vn/CongBaoCP/VanBan/2024/x.pdf", True),
        ("https://www.sbv.gov.vn/documents/x.pdf", True),
        ("https://vbpl.vn/TW/Lists/vbpq/Attachments/1/x.docx", True),
        ("https://chinhphu.vn/x.pdf", False),
        ("https://luatvietnam.vn/x.pdf", False),
        ("ftp://datafiles.chinhphu.vn/x.pdf", False),
        ("", False),
    ],
)
def test_is_allowed_url(url, allowed):
    assert is_allowed_url(url) is allowed
