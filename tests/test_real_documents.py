"""Checks on the real extracted texts; skipped when data/processed/text is missing."""

import pytest

from ingestion.legal_parser import TEXT_DIR, iter_nodes, parse_document

EXPECTED_ARTICLES = {
    "40-2024-tt-nhnn-vbhn": 54,
    "40-2024-tt-nhnn-goc": 54,
    "41-2025-tt-nhnn": 27,
    "50-2024-tt-nhnn-vbhn": 24,
    "52-2024-nd-cp": 38,
    "91-2025-qh15": 39,
}

pytestmark = pytest.mark.skipif(not TEXT_DIR.exists(), reason="data/processed/text is missing")


@pytest.mark.parametrize(("slug", "count"), EXPECTED_ARTICLES.items())
def test_article_numbers_run_from_one_to_n_without_duplicates(slug, count):
    path = TEXT_DIR / f"{slug}.txt"
    if not path.exists():
        pytest.skip(f"{path.name} is missing; run `uv run python -m ingestion.extract`")
    parsed = parse_document(path.read_text(encoding="utf-8"), {"slug": slug})
    numbers = [node["number"] for node in iter_nodes(parsed["tree"]) if node["type"] == "article"]
    assert numbers == [str(n) for n in range(1, count + 1)]
