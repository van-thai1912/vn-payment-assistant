import math

import pytest

from eval.metrics import (
    gold_ranks,
    hit_at,
    matches,
    mrr_at,
    ndcg_at,
    question_metrics,
    recall_at,
)

S = "40-2024-tt-nhnn-vbhn"


def chunk(kind="clause", article=None, clause=None, appendix=None, chunk_id=None, slug=S):
    return {
        "chunk_id": chunk_id or f"{slug}#x",
        "slug": slug,
        "kind": kind,
        "article": article,
        "clause": clause,
        "appendix": appendix,
    }


def window(*units, slug=S):
    return {"chunk_id": f"{slug}#w1", "slug": slug, "kind": "fixed", "units": list(units)}


ARTICLE_26 = {"slug": S, "article": "26", "clause": None}
CLAUSE_26_2 = {"slug": S, "article": "26", "clause": "2"}


# --- structured chunks --------------------------------------------------------------------------


def test_structured_article_and_clause_matching():
    whole = chunk("article", "26")
    k1, k2 = chunk("clause", "26", "1"), chunk("clause", "26", "2")
    assert matches(whole, ARTICLE_26) and matches(k1, ARTICLE_26)
    assert matches(whole, CLAUSE_26_2)  # the whole article contains khoản 2
    assert matches(k2, CLAUSE_26_2)
    assert not matches(k1, CLAUSE_26_2)
    assert not matches(chunk("clause", "25", "2"), CLAUSE_26_2)
    assert not matches(chunk("clause", "26", "2", slug="40-2024-tt-nhnn-goc"), CLAUSE_26_2)
    assert not matches(chunk("note", "26", chunk_id=f"{S}#fn50"), ARTICLE_26)


def test_structured_appendix_and_note_matching():
    appendix = chunk("appendix", appendix="02", chunk_id=f"{S}#pl02-p1")
    note = chunk("note", chunk_id=f"{S}#fn18")
    assert matches(appendix, {"slug": S, "appendix": "02"})
    assert not matches(appendix, {"slug": S, "appendix": "01"})
    assert matches(note, {"slug": S, "note": "fn18"})
    assert not matches(note, {"slug": S, "note": "fn50"})
    assert not matches(chunk("article", "18"), {"slug": S, "note": "fn18"})
    pending = chunk("note", chunk_id=f"{S}#amended-by-436-2026-nd-cp")
    assert matches(pending, {"slug": S, "note": "amended-by-436-2026-nd-cp"})


# --- fixed windows ------------------------------------------------------------------------------


def test_fixed_window_matching_mirrors_the_structured_rule():
    intro = window({"article": "26", "clause": None})
    k1 = window({"article": "26", "clause": "1"})
    k2 = window({"article": "25", "clause": "6"}, {"article": "26", "clause": "2"})
    assert matches(intro, ARTICLE_26) and matches(k1, ARTICLE_26) and matches(k2, ARTICLE_26)
    assert matches(k2, CLAUSE_26_2)
    assert not matches(intro, CLAUSE_26_2)  # the intro is not khoản 2
    assert not matches(k1, CLAUSE_26_2)
    assert not matches(window({"article": "26", "clause": "2"}, slug="x"), CLAUSE_26_2)


def test_fixed_window_appendix_and_note_matching():
    assert matches(window({"appendix": "02"}), {"slug": S, "appendix": "02"})
    assert not matches(window({"appendix": "01"}), {"slug": S, "appendix": "02"})
    assert matches(window({"note": "fn18"}), {"slug": S, "note": "fn18"})
    assert not matches(window({"article": "18", "clause": None}), {"slug": S, "note": "fn18"})


# --- appendix gold matched on its evidence phrase ------------------------------------------------

TYPE_C = {
    "slug": S,
    "appendix": "02",
    "evidence": "Giao dịch loại C - OTP gửi qua SMS/Voice",
}


def test_appendix_gold_with_evidence_matches_only_parts_holding_the_phrase():
    holds = {
        **chunk("appendix", appendix="02"),
        "text": "PL > Phụ lục 02\nGiao dịch\nloại C -\nOTP gửi qua SMS/Voice",
    }
    other = {**chunk("appendix", appendix="02"), "text": "PL > Phụ lục 02\nGiao dịch loại D - FIDO"}
    assert matches(holds, TYPE_C)  # whitespace and line breaks do not matter
    assert not matches(other, TYPE_C)  # another part of the same appendix
    assert matches(other, {"slug": S, "appendix": "02"})  # no evidence: any part, as before
    wrong = {**chunk("appendix", appendix="01"), "text": holds["text"]}
    assert not matches(wrong, TYPE_C)
    in_window = {
        **window({"appendix": "02"}),
        "text": "… Giao dịch loại C -  OTP gửi qua\nSMS/Voice …",
    }
    assert matches(in_window, TYPE_C)
    assert not matches({**window({"appendix": "02"}), "text": "Giao dịch loại B"}, TYPE_C)
    with pytest.raises(ValueError, match="needs the chunk text"):
        matches(chunk("appendix", appendix="02"), TYPE_C)
    # article, clause and note gold ignore evidence
    k2 = chunk("clause", "26", "2")
    assert matches(k2, {**CLAUSE_26_2, "evidence": "not in any text"})


# --- ranks and metrics --------------------------------------------------------------------------


def test_gold_ranks_take_the_first_match_within_k():
    ranked = [chunk("clause", "26", "1"), chunk("clause", "24", "1"), chunk("clause", "26", "2")]
    gold = [CLAUSE_26_2, {"slug": S, "article": "24", "clause": None}, ARTICLE_26]
    assert gold_ranks(ranked, gold) == [3, 2, 1]
    assert gold_ranks(ranked, gold, k=2) == [None, 2, 1]


def test_hit_recall_and_mrr():
    ranks = [3, None]
    assert hit_at(ranks, 1) == 0.0
    assert hit_at(ranks, 3) == 1.0
    assert recall_at(ranks, 5) == 0.5
    assert recall_at([1, 2], 5) == 1.0
    assert mrr_at(ranks) == pytest.approx(1 / 3)
    assert mrr_at([None]) == 0.0
    assert mrr_at([12], 10) == 0.0


def test_ndcg_per_gold_item():
    assert ndcg_at([1]) == 1.0
    assert ndcg_at([2]) == pytest.approx(1 / math.log2(3))
    assert ndcg_at([1, 2]) == 1.0
    assert ndcg_at([1, 3]) == pytest.approx((1 + 0.5) / (1 + 1 / math.log2(3)))
    assert ndcg_at([1, 1]) == 1.0  # one chunk covering both gold items is capped at 1
    assert ndcg_at([None, None]) == 0.0
    assert ndcg_at([11]) == 0.0


def test_question_metrics_row():
    row = question_metrics([2, None])
    assert row["hit@1"] == 0.0 and row["hit@3"] == 1.0
    assert row["recall@5"] == 0.5 and row["recall@10"] == 0.5
    assert row["mrr@10"] == 0.5
