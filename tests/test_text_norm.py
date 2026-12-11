import unicodedata

import pytest

from retrieval.text_norm import (
    has_diacritics,
    noaccent_tokens,
    normalize_index_text,
    pyvi_available,
    pyvi_tokens,
    remove_diacritics,
    segments,
    syllable_tokens,
    tokenize,
)


def nfc(text):
    return unicodedata.normalize("NFC", text)


def test_nfd_input_becomes_nfc_lowercase():
    decomposed = unicodedata.normalize("NFD", "Hạn Mức Ví Điện Tử")
    assert normalize_index_text(decomposed) == nfc("hạn mức ví điện tử")


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("hoà", "hòa"),
        ("Thuỷ", "thủy"),
        ("khoẻ", "khỏe"),
        ("hoá đơn", "hóa đơn"),
        ("tuỳ chọn", "tùy chọn"),
        ("toà án.", "tòa án."),
    ],
)
def test_old_tone_placement_on_open_syllables_moves(old, new):
    assert normalize_index_text(old) == nfc(new)


@pytest.mark.parametrize("word", ["hoàn thành", "khoản", "quý", "hoạt động", "quỳnh"])
def test_medial_and_qu_syllables_keep_their_mark(word):
    assert normalize_index_text(word) == nfc(word)


def test_both_tone_styles_give_the_same_tokens():
    assert syllable_tokens("hoà bình, thuỷ lợi") == syllable_tokens("hòa bình, thủy lợi")


def test_thousands_separators_join_but_dates_and_decimals_do_not():
    assert normalize_index_text("1.000.000 đồng") == nfc("1000000 đồng")
    assert normalize_index_text("1,000,000") == "1000000"
    assert normalize_index_text("ngày 05/11/2025") == nfc("ngày 05/11/2025")
    assert normalize_index_text("1,5 lần") == nfc("1,5 lần")


def test_punctuation_and_newlines_end_segments():
    text = nfc("Thông tư 41/2025/TT-NHNN – ví điện tử\nĐiều 26.")
    assert segments(normalize_index_text(text)) == [
        [nfc("thông"), nfc("tư"), "41"],
        ["2025"],
        ["tt"],
        ["nhnn"],
        [nfc("ví"), nfc("điện"), nfc("tử")],
        [nfc("điều"), "26"],
    ]


def test_syllable_tokens_add_bigrams_within_a_segment_only():
    tokens = syllable_tokens("Ví điện tử, hạn mức")
    assert tokens == [
        nfc(t) for t in ["ví", "điện", "tử", "ví_điện", "điện_tử", "hạn", "mức", "hạn_mức"]
    ]
    assert nfc("tử_hạn") not in tokens


def test_remove_diacritics_maps_d_bar():
    assert remove_diacritics(nfc("Hạn mức ví điện tử Đ")) == "Han muc vi dien tu D"


def test_noaccent_tokens_match_an_unaccented_query():
    assert set(noaccent_tokens("han muc vi dien tu")) <= set(noaccent_tokens("Hạn mức ví điện tử"))


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("hạn mức", True),
        ("đ", True),
        (unicodedata.normalize("NFD", "mức"), True),
        ("han muc vi dien tu", False),
        ("e-wallet 2025 limit?", False),
    ],
)
def test_has_diacritics(text, expected):
    assert has_diacritics(text) is expected


def test_tokenize_rejects_unknown_names():
    with pytest.raises(ValueError):
        tokenize("whitespace", "ví")


@pytest.mark.skipif(not pyvi_available()[0], reason="pyvi is not installed")
def test_pyvi_tokens_join_words_and_normalize():
    tokens = pyvi_tokens("Hạn mức ví điện tử là 1.000.000 đồng; hoà bình. Thông tư 41/2025/TT-NHNN")
    assert nfc("ví") in tokens
    assert nfc("điện_tử") in tokens
    assert nfc("hòa_bình") in tokens
    assert "1000000" in tokens
    assert {"41", "2025", "tt", "nhnn"} <= set(tokens)
    assert not any(ch in "".join(tokens) for ch in ".;/-")
