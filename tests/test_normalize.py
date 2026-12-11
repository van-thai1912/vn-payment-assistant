import unicodedata

from ingestion.extract import normalize_text


def test_decomposed_text_becomes_nfc():
    decomposed = unicodedata.normalize("NFD", "Điều 26. Ví điện tử")
    assert decomposed != "Điều 26. Ví điện tử"
    result = normalize_text(decomposed)
    assert result == unicodedata.normalize("NFC", "Điều 26. Ví điện tử")
    assert unicodedata.is_normalized("NFC", result)


def test_normalize_is_idempotent():
    text = unicodedata.normalize("NFD", "Khoản 1. Tổ chức cung ứng dịch vụ trung gian thanh toán")
    once = normalize_text(text)
    assert normalize_text(once) == once


def test_line_endings_become_lf():
    assert normalize_text("Điều 1.\r\nĐiều 2.\rĐiều 3.\n") == "Điều 1.\nĐiều 2.\nĐiều 3.\n"


def test_tone_mark_placement_and_case_are_kept():
    # "hoà" and "hòa" are both valid NFC strings; display text keeps the original spelling.
    assert normalize_text("hoà") == unicodedata.normalize("NFC", "hoà")
    assert normalize_text("hoà") != normalize_text("hòa")
    assert normalize_text("ĐIỀU") == unicodedata.normalize("NFC", "ĐIỀU")
