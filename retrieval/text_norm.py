"""Index-side text normalization and the BM25 tokenizers.

Everything here is for indexing and matching only. Display text and citations keep the original
text (CLAUDE.md: NFC for everything; tone-mark placement and lowercase only for indexing).

- normalize_index_text: NFC, lowercase, old-style tone placement on an open syllable moved to the
  new style ("hoà" -> "hòa", "thuỷ" -> "thủy", "khoẻ" -> "khỏe"), and thousands separators joined
  ("1.000.000" -> "1000000"). Medial positions keep their mark ("hoàn", "khoản", "quý"): both
  styles write them the same way.
- syllable_tokens: syllables plus syllable bigrams ("ví_điện"). Punctuation and line breaks end a
  segment, so no bigram crosses them.
- pyvi_tokens: pyvi word segmentation ("ví_điện_tử") on the NFC text, then each word normalized.
- noaccent_tokens: the syllable tokenizer over text without diacritics ("đ" -> "d"), for queries
  typed without accents.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Callable
from functools import lru_cache


def nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)


# Old style puts the mark on the first vowel of "oa", "oe", "uy" in an open syllable.
_TONE_FOLD = {
    nfc(old): nfc(new)
    for old, new in {
        "oà": "òa", "oá": "óa", "oả": "ỏa", "oã": "õa", "oạ": "ọa",
        "oè": "òe", "oé": "óe", "oẻ": "ỏe", "oẽ": "õe", "oẹ": "ọe",
        "uỳ": "ùy", "uý": "úy", "uỷ": "ủy", "uỹ": "ũy", "uỵ": "ụy",
    }.items()
}  # fmt: skip
# Only at the end of a syllable (no letter follows), and not after "q": in "quý" the "u" belongs
# to the consonant "qu", so the mark is on "y" in both styles.
_TONE_FOLD_RE = re.compile(
    "(?<!q)(" + "|".join(re.escape(k) for k in _TONE_FOLD) + r")(?![^\W\d_])"
)
_THOUSANDS = re.compile(r"(?<=\d)[.,](?=\d{3}(?!\d))")
# A segment ends at punctuation, an underscore run or a line break.
_SEGMENT_SPLIT = re.compile(r"[^\w\s]+|_+|\n+")
_SYLLABLE = re.compile(r"[^\W_]+")
# A pyvi word: letters/digits, syllables joined by "_".
_WORD = re.compile(r"[^\W_]+(?:_[^\W_]+)*")


def fold_tones(text: str) -> str:
    """Old-style tone placement on open syllables -> new style. Expects lowercase NFC text."""
    return _TONE_FOLD_RE.sub(lambda m: _TONE_FOLD[m.group(1)], text)


def join_thousands(text: str) -> str:
    """'1.000.000' and '1,000,000' -> '1000000'; '1,5' and '05/11/2025' are left alone."""
    return _THOUSANDS.sub("", text)


def normalize_index_text(text: str) -> str:
    """NFC, lowercase, new-style tone placement and joined thousands: for indexing only."""
    return join_thousands(fold_tones(nfc(text).lower()))


def remove_diacritics(text: str) -> str:
    """'Hạn mức ví điện tử' -> 'Han muc vi dien tu' ('đ' -> 'd')."""
    decomposed = unicodedata.normalize("NFD", text)
    stripped = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return nfc(stripped.replace("đ", "d").replace("Đ", "D"))


def has_diacritics(text: str) -> bool:
    """True when the text has any accent or tone mark, or the letter đ."""
    decomposed = unicodedata.normalize("NFD", text)
    return any(unicodedata.combining(ch) or ch in "đĐ" for ch in decomposed)


def segments(normalized: str) -> list[list[str]]:
    """Syllable lists between punctuation, underscores and line breaks."""
    out = []
    for part in _SEGMENT_SPLIT.split(normalized):
        syllables = _SYLLABLE.findall(part)
        if syllables:
            out.append(syllables)
    return out


def _with_bigrams(normalized: str) -> list[str]:
    tokens: list[str] = []
    for syllables in segments(normalized):
        tokens.extend(syllables)
        tokens.extend(f"{a}_{b}" for a, b in zip(syllables, syllables[1:], strict=False))
    return tokens


def syllable_tokens(text: str) -> list[str]:
    """Normalized syllables plus the bigrams of adjacent syllables in the same segment."""
    return _with_bigrams(normalize_index_text(text))


def noaccent_tokens(text: str) -> list[str]:
    """The syllable tokenizer over the text without diacritics."""
    return _with_bigrams(remove_diacritics(normalize_index_text(text)))


@lru_cache(maxsize=1)
def pyvi_available() -> tuple[bool, str]:
    """(True, "") when pyvi imports and its bundled model loads, else (False, reason)."""
    try:
        from pyvi import ViTokenizer

        ViTokenizer.tokenize(nfc("ví điện tử"))
    except Exception as exc:  # ImportError, or a pickled model the installed libraries reject
        return False, f"{type(exc).__name__}: {exc}"
    return True, ""


def pyvi_tokens(text: str) -> list[str]:
    """pyvi word segmentation, then each word normalized and split at punctuation."""
    from pyvi import ViTokenizer

    tokens: list[str] = []
    for line in join_thousands(nfc(text)).split("\n"):
        if not line.strip():
            continue
        for raw in ViTokenizer.tokenize(line).split():
            tokens.extend(_WORD.findall(normalize_index_text(raw)))
    return tokens


TOKENIZERS: dict[str, Callable[[str], list[str]]] = {
    "syllable": syllable_tokens,
    "pyvi": pyvi_tokens,
    "noaccent": noaccent_tokens,
}


def available_tokenizers() -> list[str]:
    """Tokenizer names that work in this environment (pyvi is optional)."""
    return [name for name in TOKENIZERS if name != "pyvi" or pyvi_available()[0]]


def tokenize(name: str, text: str) -> list[str]:
    if name not in TOKENIZERS:
        raise ValueError(f"unknown tokenizer {name!r}; expected one of {sorted(TOKENIZERS)}")
    return TOKENIZERS[name](text)
