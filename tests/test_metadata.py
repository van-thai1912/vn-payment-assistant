import copy
from datetime import date

import pytest

from ingestion.metadata import (
    METADATA_PATH,
    REQUIRED_FIELDS,
    corpus_holds_text,
    is_allowed_url,
    load_metadata,
    raw_corpus_slugs,
    slugify_doc_id,
    text_holder,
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


# --- repealed_parts ---------------------------------------------------------------------------

REPEAL = {
    "articles": ["16", "17", "18"],
    "repealed_by": "22/2026/TT-NHNN",
    "provision": "khoản 2 Điều 6",
    "effective_date": "2026-05-19",
}


def _partly_repealed(**part_changes):
    return _with(
        status="partially_repealed",
        amended_by=["22/2026/TT-NHNN"],
        repealed_parts=[{**REPEAL, **part_changes}],
    )


def test_repealed_parts_pass():
    assert validate_entry(_partly_repealed()) == []
    assert validate_entry(_with(repealed_parts=[])) == []  # empty means none


@pytest.mark.parametrize(
    ("changes", "fragment"),
    [
        ({"articles": []}, "'articles'"),
        ({"articles": [16]}, "'articles'"),
        ({"repealed_by": "99/2099/TT-NHNN"}, "one of amended_by"),
        ({"provision": " "}, "'provision'"),
        ({"effective_date": "19/05/2026"}, "'effective_date'"),
        ({"date": "2026-05-19"}, "unknown field"),
    ],
)
def test_bad_repealed_parts_are_reported(changes, fragment):
    errors = validate_entry(_partly_repealed(**changes))
    assert any(fragment in e for e in errors), errors


def test_repealed_parts_need_a_repealed_status():
    entry = _partly_repealed()
    entry["status"] = "in_force"
    assert any("partially_repealed or repealed" in e for e in validate_entry(entry))
    assert any("must be a list" in e for e in validate_entry(_with(repealed_parts="16-18")))


# --- application_dates ------------------------------------------------------------------------

APPLY = {
    "amended_by": "77/2025/TT-NHNN",
    "provisions": "Điều 3, Điều 10",
    "date": "2026-07-01",
    "applies_to": "đơn vị chỉ cung cấp dịch vụ cho khách hàng tổ chức",
}


def _with_application(**item_changes):
    return _with(amended_by=["77/2025/TT-NHNN"], application_dates=[{**APPLY, **item_changes}])


def test_application_dates_pass():
    assert validate_entry(_with_application()) == []
    assert validate_entry(_with(application_dates=[])) == []  # empty means none


@pytest.mark.parametrize(
    ("changes", "fragment"),
    [
        ({"amended_by": "99/2099/TT-NHNN"}, "one of consolidates or amended_by"),
        ({"provisions": ""}, "'provisions'"),
        ({"applies_to": " "}, "'applies_to'"),
        ({"date": "01/07/2026"}, "'date'"),
        ({"effective_date": "2026-07-01"}, "unknown field"),
    ],
)
def test_bad_application_dates_are_reported(changes, fragment):
    errors = validate_entry(_with_application(**changes))
    assert any(fragment in e for e in errors), errors
    assert any("must be a list" in e for e in validate_entry(_with(application_dates="2026")))


def test_77_2025_articles_3_and_10_apply_later_in_the_tt_50_vbhn(docs):
    vbhn = next(d for d in docs if d["slug"] == "50-2024-tt-nhnn-vbhn")
    dates = [(a["amended_by"], a["provisions"], a["date"]) for a in vbhn["application_dates"]]
    assert dates == [
        ("77/2025/TT-NHNN", "Điều 3, Điều 10", "2026-07-01"),
        ("77/2025/TT-NHNN", "Điều 3, Điều 10", "2026-10-01"),
    ]
    assert "chỉ" in vbhn["application_dates"][1]["applies_to"]  # units serving only organisations


def test_41_2025_is_partly_repealed_by_22_2026(docs):
    by_slug = {d["slug"]: d for d in docs}
    amend = by_slug["41-2025-tt-nhnn"]
    assert amend["status"] == "partially_repealed"
    assert amend["amended_by"] == ["22/2026/TT-NHNN"]
    assert amend["repealed_parts"] == [REPEAL]
    later = by_slug["22-2026-tt-nhnn"]
    assert (later["issued_date"], later["effective_date"]) == ("2026-05-19", "2026-05-19")
    assert later["source_url"] == "" and later["sha256"] == ""


# --- the corpus already holds a document's text -----------------------------------------------

VBHN = {"doc_id": "1/2024/TT-NHNN", "slug": "1-2024-tt-nhnn-vbhn", "consolidated": True}
VBHN["consolidates"] = ["1/2024/TT-NHNN", "2/2025/TT-NHNN"]
ORIGINAL = {"doc_id": "1/2024/TT-NHNN", "slug": "1-2024-tt-nhnn-goc", "consolidated": False}
AMENDING = {"doc_id": "2/2025/TT-NHNN", "slug": "2-2025-tt-nhnn", "consolidated": False}
LATER = {"doc_id": "3/2026/TT-NHNN", "slug": "3-2026-tt-nhnn", "consolidated": False}
FAKE = [VBHN, ORIGINAL, AMENDING, LATER]


def test_text_holder_is_the_consolidated_text_in_the_corpus():
    corpus = [VBHN["slug"]]
    assert text_holder(ORIGINAL, FAKE, corpus) == VBHN["slug"]
    assert text_holder(AMENDING, FAKE, corpus) == VBHN["slug"]  # not in the corpus itself
    assert text_holder(LATER, FAKE, corpus) is None  # no VBHN covers it
    assert text_holder(VBHN, FAKE, corpus) is None  # a consolidated text is the holder
    assert not corpus_holds_text(ORIGINAL, FAKE, [ORIGINAL["slug"], AMENDING["slug"]])  # no VBHN


def test_real_metadata_22_2026_is_held_and_436_2026_is_not(docs):
    corpus = raw_corpus_slugs(docs)
    assert "22-2026-tt-nhnn" not in corpus and "436-2026-nd-cp" not in corpus
    by_slug = {d["slug"]: d for d in docs}
    assert text_holder(by_slug["22-2026-tt-nhnn"], docs, corpus) == "40-2024-tt-nhnn-vbhn"
    assert text_holder(by_slug["436-2026-nd-cp"], docs, corpus) is None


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
