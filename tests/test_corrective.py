"""The corrective step's link following and follow-up picks (generation.corrective). No models."""

import json
from types import SimpleNamespace

import pytest

from generation import corrective
from generation.prompts import ContextChunk
from ingestion.build_index import CHUNKS_PATH
from tools.errors import ToolError

APPX = corrective.APPENDIX_SLUG
VBHN = "40-2024-tt-nhnn-vbhn"


def block(n, chunk_id, text, **meta):
    meta = {"chunk_id": chunk_id, "slug": chunk_id.split("#")[0], **meta}
    lines = text.split("\n")
    rendered = "\n".join([lines[0], "Tình trạng: đang có hiệu lực.", *lines[1:]])
    return ContextChunk(n, chunk_id, meta, rendered, "đang có hiệu lực")


def row(n, group, cells, appendix="01"):
    lines = [f"50/2024/TT-NHNN – Thông tư > Phụ lục {appendix} > Nhóm {group}"]
    lines.append(f"Nhóm {group} – Loại hình giao dịch: Chuyển tiền.")
    for letter, cell in cells.items():
        lines.append(f"Nhóm {group} – Giao dịch loại {letter}: {cell}")
    lines += [
        "(Ban hành kèm theo Thông tư số 77/2025/TT-NHNN)",
        "Ghi chú:",
        "+ Hình thức xác nhận giao dịch loại D có thể xác nhận giao dịch loại A, B, C.",
    ]
    chunk_id = f"{APPX}#pl{appendix}-nhom-{group.lower().replace('.', '-')}"
    return block(n, chunk_id, "\n".join(lines), kind="appendix", appendix=appendix)


def nodes_for(letters, appendix="02"):
    return {
        f"{APPX}#pl{appendix}-loai-{x}": SimpleNamespace(
            metadata={"chunk_id": f"{APPX}#pl{appendix}-loai-{x}", "slug": APPX,
                      "kind": "appendix", "appendix": appendix, "retrieval": {"rank": 1}},
            text=f"50/2024 > Phụ lục {appendix} > Giao dịch loại {x.upper()}\nXác nhận {x}.",
        )
        for x in letters
    }  # fmt: skip


EMPTY = "(để trống)"


def test_row_types_reads_only_the_non_empty_cells():
    chunk = row(1, "I.4", {"A": EMPTY, "B": EMPTY, "C": "G ≤ 200 triệu VND.",
                           "D": "Loại D3: G > 500 triệu VND."})  # fmt: skip
    assert corrective.row_types(chunk.text) == ["C", "D"]  # legend lines are not cells


def test_appendix_links_bring_the_types_of_the_rows_found():
    context = [
        row(1, "I.1", {"A": "Tất cả các giao dịch.", "B": EMPTY, "C": EMPTY, "D": EMPTY}),
        row(2, "II.2", {"A": EMPTY, "B": EMPTY, "C": "I. Loại C1: …", "D": "I. Loại D1: …"}),
        block(3, f"{APPX}#pl02-loai-c", "50/2024 > Phụ lục 02 > Giao dịch loại C\nX.",
              kind="appendix", appendix="02"),
    ]  # fmt: skip
    added = corrective.appendix_links(context, nodes_for("abcd"))
    assert [a.chunk_id for a in added] == [f"{APPX}#pl02-loai-a", f"{APPX}#pl02-loai-d"]
    assert [a.detail["type"] for a in added] == ["A", "D"]
    assert added[0].source == "appendix_link" and "retrieval" not in added[0].meta
    assert added[0].detail["from"] == context[0].chunk_id


def test_appendix_links_respect_the_cap_the_mode_and_other_documents():
    four = row(1, "I.2", {"A": "x", "B": "y", "C": "z", "D": "w"})
    assert len(corrective.appendix_links([four], nodes_for("abcd"), limit=2)) == 2
    allowed = {f"{APPX}#pl02-loai-b"}
    only = corrective.appendix_links([four], nodes_for("abcd"), allowed=allowed)
    assert [a.chunk_id for a in only] == [f"{APPX}#pl02-loai-b"]
    card = row(1, "1", {"E": "G + T ≤ 5 triệu VND.", "F": "x", "G": "y"}, appendix="03")
    added = corrective.appendix_links([card], nodes_for("efg", appendix="04"))
    assert [a.chunk_id[-1] for a in added] == ["e", "f", "g"]
    other = block(1, f"{VBHN}#pl01-p1", "40/2024 > Phụ lục 01\nGiao dịch loại A: x",
                  kind="appendix", appendix="01")  # fmt: skip
    assert corrective.appendix_links([other], nodes_for("a")) == []


def test_appendix_links_wait_for_a_question_about_confirmation():
    assert corrective.asks_confirmation("Ngân hàng phải xác thực mình bằng cách gì?")
    assert corrective.asks_confirmation("tt don hang 3tr co bat buoc nhap otp ko")
    assert corrective.asks_confirmation("", "Có bắt quét khuôn mặt không?")
    assert not corrective.asks_confirmation("Chuyển thêm 20 triệu có vượt hạn mức không?")
    assert not corrective.asks_confirmation("Giao dịch này được xếp vào loại nào?")


def test_a_low_ranked_row_keeps_its_type_within_the_pair():
    """Like p2-51: the right row (Nhóm I.2, type B) ranks below rows naming only C and D."""
    four = {"A": "x", "B": "y", "C": "z", "D": "w"}
    context = [
        row(1, "II.2", {"A": EMPTY, "B": EMPTY, "C": "C1", "D": "D1"}),
        row(2, "1", {"E": "e", "F": "f", "G": "g"}, appendix="03"),
        row(3, "I.2", four),
    ]
    nodes = {**nodes_for("abcd"), **nodes_for("efg", appendix="04")}
    added = corrective.appendix_links(context, nodes)
    assert [a.detail["type"] for a in added] == ["A", "B", "C", "D"]  # the 01-02 pair first


def test_the_better_ranked_pair_goes_first_and_04_brings_back_03():
    pl04 = block(1, f"{APPX}#pl04-loai-e", "50/2024 > Phụ lục 04 > Giao dịch loại E\nMã PIN.",
                 kind="appendix", appendix="04")  # fmt: skip
    pl01 = row(2, "I.3", {"A": "x", "B": "y", "C": "z", "D": "w"})
    nodes = {
        **nodes_for("abcd"),
        **nodes_for("efg", appendix="04"),
        f"{APPX}#pl03-dong-1": SimpleNamespace(
            metadata={"chunk_id": f"{APPX}#pl03-dong-1", "slug": APPX, "kind": "appendix",
                      "appendix": "03"},
            text="50/2024 > Phụ lục 03\nGiao dịch loại E: x",
        ),
    }  # fmt: skip
    added = corrective.appendix_links([pl04, pl01], nodes)
    assert [a.chunk_id.split("#")[1] for a in added] == [
        "pl04-loai-f", "pl04-loai-g", "pl03-dong-1", "pl02-loai-a"]  # fmt: skip
    # ag2, a question not about a card: the card rows are not followed, the 01-02 pair is
    added = corrective.appendix_links([pl04, pl01], nodes, card_pair=False)
    assert [a.chunk_id.split("#")[1] for a in added] == [
        "pl02-loai-a", "pl02-loai-b", "pl02-loai-c", "pl02-loai-d"]  # fmt: skip


# --- ag2: rows that fit the question ----------------------------------------------------------


P2_52 = (
    "Doanh nghiệp của mình thành lập từ năm 2015, đã giao dịch với ngân hàng này nhiều năm. Kế"
    " toán cần trả nhà cung cấp 800 triệu sang ngân hàng khác bằng internet banking, hôm nay chưa"
    " có giao dịch nào khác. Theo bảng phân loại giao dịch thì khoản này thuộc loại gì, bắt buộc"
    " xác thực tối thiểu ra sao?"
)


@pytest.mark.parametrize(
    ("texts", "card"),
    [
        (("Mua vé xem phim online 300 nghìn bằng thẻ, ngân hàng có bắt nhập OTP không?",), True),
        (("thanh toan the online tren 100tr", "thanh toán thẻ online trên 100 triệu"), True),
        (("Thẻ tín dụng của mình thanh toán ở nước ngoài thì xác thực sao?",), True),
        (("Trả bằng Visa trên web thì cần OTP không?",), True),
        (("Thanh toán bằng credit card có cần mã PIN?",), True),
        ((P2_52,), False),
        (("Mình có thể chuyển 20 triệu qua app không?",), False),  # "thể", not "thẻ"
        (("thanh toan the online",), False),  # accent-free only: the restored query decides
        (("Ngân hàng cho xác thực bằng thẻ ma trận OTP được không?",), False),
        (("Mở ví cần thẻ căn cước không?",), False),
        (("", "thanh toán thẻ ghi nợ"), True),
    ],
)
def test_about_card(texts, card):
    assert corrective.about_card(*texts) is card


def card_question_context():
    pl04 = block(1, f"{APPX}#pl04-loai-e", "50/2024 > Phụ lục 04 > Giao dịch loại E\nMã PIN.",
                 kind="appendix", appendix="04")  # fmt: skip
    pl01 = row(2, "I.3", {"A": "x", "B": "y", "C": "z", "D": "w"})
    nodes = {**nodes_for("abcd"), **nodes_for("efg", appendix="04")}
    return [pl04, pl01], nodes


def test_follow_links_as_ag1_and_as_ag2():
    context, nodes = card_question_context()
    question = "Chuyển 20 triệu cho người khác thì ngân hàng phải xác thực bằng gì?"
    ag1, info1 = corrective.follow_links(context, question, question, nodes, None, None)
    assert [a.chunk_id.split("#")[1] for a in ag1][:2] == ["pl04-loai-f", "pl04-loai-g"]
    assert info1 == {"rule": "all", "asks_confirmation": True, "about_card": None, "budget": 6}
    ag2, info2 = corrective.follow_links(
        context, question, question, nodes, None, None, fit=True, budget=5
    )
    assert [a.chunk_id.split("#")[1] for a in ag2] == ["pl02-loai-a", "pl02-loai-b",
                                                       "pl02-loai-c", "pl02-loai-d"]  # fmt: skip
    assert info2["about_card"] is False and info2["budget"] == 5
    card_q = "Thanh toán thẻ 20 triệu thì ngân hàng phải xác thực bằng gì?"
    ag2_card, _ = corrective.follow_links(context, card_q, card_q, nodes, None, None, fit=True)
    assert ag2_card[0].chunk_id.endswith("pl04-loai-f")  # a card question keeps the card rows


def test_follow_links_keep_the_budget_for_references_and_the_followup():
    context = [
        row(1, "I.2", {"A": "x", "B": "y", "C": "z", "D": "w"}),
        clause_block(2, "28", "3", "3. Theo khoản 2 Điều 25 và khoản 4 Điều 19 Thông tư này."),
    ]
    question = "Thanh toán 6 triệu thì phải xác thực bằng gì?"
    six, _ = corrective.follow_links(context, question, question, nodes_for("abcd"), None,
                                     FakeStore())  # fmt: skip
    assert [a.source for a in six] == ["appendix_link"] * 4 + ["reference_link"] * 2
    five, _ = corrective.follow_links(context, question, question, nodes_for("abcd"), None,
                                      FakeStore(), fit=True, budget=5)  # fmt: skip
    assert [a.source for a in five] == ["appendix_link"] * 4 + ["reference_link"]
    none, info = corrective.follow_links(context, "Hạn mức là bao nhiêu?", "", nodes_for("abcd"),
                                         None, FakeStore(), fit=True, budget=5)  # fmt: skip
    assert [a.source for a in none] == ["reference_link"] * 2
    assert info["asks_confirmation"] is False


# --- reference links --------------------------------------------------------------------------


class FakeStore:
    docs = {VBHN: {"doc_type": "thong_tu", "consolidated": True}}

    def __init__(self, missing=()):
        self.calls = []
        self.missing = set(missing)

    def get_article(self, document, article, clause=None):
        self.calls.append((document, article, clause))
        if (article, clause) in self.missing:
            raise ToolError("clause_not_found", "không có")
        return {
            "document": {"doc_id": "40/2024/TT-NHNN", "slug": document, "title": "Thông tư",
                         "status": "in_force"},
            "article": article, "article_title": "Tên điều", "clause": clause,
            "text": f"{clause}. Nội dung khoản {clause} Điều {article}.",
            "status": "in_force", "effective_from": "2025-11-05", "amendments": [],
        }  # fmt: skip


def clause_block(n, article, clause, body):
    return block(n, f"{VBHN}#d{article}-k{clause}",
                 f"40/2024/TT-NHNN > Điều {article}. Tên\n{body}\nGhi chú: khoản 9 Điều 9 sửa",
                 kind="clause", article=article, clause=clause)  # fmt: skip


def test_clause_references_keep_same_document_clauses_only():
    body = (
        "3. Theo điểm b khoản 2 Điều 25 Thông tư này, khoản 1 Điều này và khoản 2 Điều 24"
        " Nghị định số 52/2024/NĐ-CP, và Điều 30."
    )
    chunk = clause_block(1, "26", "3", body)
    assert corrective.clause_references(chunk.text, "26") == [("25", "2")]


def test_reference_links_fetch_clauses_from_the_top_chunks():
    context = [
        clause_block(1, "28", "3", "3. Tạm dừng giao dịch tại khoản 2 Điều 25 Thông tư này."),
        clause_block(2, "25", "6", "6. Xem khoản 4 Điều 19."),
        clause_block(3, "18", "2", "2. Như khoản 2 Điều 25 Thông tư này."),
        clause_block(4, "10", "1", "1. Như khoản 1 Điều 11."),  # rank 4: not followed
    ]
    store = FakeStore()
    added = corrective.reference_links(context, store)
    assert [a.chunk_id for a in added] == [f"{VBHN}#d25-k2", f"{VBHN}#d19-k4"]
    first = added[0]
    assert first.meta["kind"] == "clause" and first.meta["article"] == "25"
    assert first.meta["clause"] == "2" and first.source == "reference_link"
    assert first.text.split("\n")[0].endswith("Điều 25. Tên điều")
    assert first.detail == {"from": f"{VBHN}#d28-k3", "reference": "khoản 2 Điều 25"}
    assert ("40-2024-tt-nhnn-vbhn", "11", "1") not in store.calls


def test_reference_links_skip_clauses_present_missing_or_over_the_cap():
    present = block(2, f"{VBHN}#d25", "40/2024 > Điều 25. X\n1. a\n2. b", kind="article",
                    article="25")  # fmt: skip
    context = [clause_block(1, "28", "3", "3. Theo khoản 2 Điều 25 và khoản 4 Điều 19."), present]
    # Điều 25 is in the context as one chunk, so only khoản 4 Điều 19 is fetched
    assert [a.meta["article"] for a in corrective.reference_links(context, FakeStore())] == ["19"]
    assert corrective.reference_links(context, FakeStore(), limit=0) == []
    assert corrective.reference_links(context, FakeStore(missing={("19", "4")})) == []


def test_followup_picks_new_chunks_only():
    linked = block(9, f"{VBHN}#d25-k2", "40/2024 > Điều 25\n2. x", kind="clause", article="25",
                   clause="2", added_by="reference_link")  # fmt: skip
    present = [block(1, f"{VBHN}#d26", "x\ny", kind="article", article="26"), linked]
    hits = [
        ({"chunk_id": f"{VBHN}#d26", "slug": VBHN, "article": "26"}, "a"),
        ({"chunk_id": f"{VBHN}#d25-k2", "slug": VBHN, "article": "25", "clause": "2"}, "b"),
        ({"chunk_id": f"{VBHN}#d27-k1", "slug": VBHN, "article": "27", "clause": "1"}, "c"),
        ({"chunk_id": f"{VBHN}#d28", "slug": VBHN, "article": "28"}, "d"),
        ({"chunk_id": f"{VBHN}#d29", "slug": VBHN, "article": "29"}, "e"),
    ]
    picks = corrective.followup_picks(hits, present)
    assert [p.chunk_id for p in picks] == [f"{VBHN}#d27-k1", f"{VBHN}#d28"]
    assert [p.detail["rank"] for p in picks] == [3, 4] and picks[0].source == "followup"


def test_appendix_cells_of_the_real_corpus():
    if not CHUNKS_PATH.exists():
        pytest.skip("chunks.jsonl is not built")
    with CHUNKS_PATH.open(encoding="utf-8") as fh:
        rows = {c["chunk_id"]: c for c in map(json.loads, fh) if c["slug"] == APPX}
    types = {cid.split("#")[1]: corrective.row_types(c["text"]) for cid, c in rows.items()
             if c.get("appendix") in ("01", "03")}  # fmt: skip
    assert types["pl01-nhom-i-1"] == ["A"]
    assert types["pl01-nhom-i-4"] == ["C", "D"] and types["pl01-nhom-ii-1"] == ["B"]
    assert types["pl01-nhom-ii-2"] == ["C", "D"] and types["pl01-nhom-i-2"] == list("ABCD")
    assert types["pl03-dong-1"] == ["E", "F", "G"]
    for letter in "abcd":
        assert f"{APPX}#pl02-loai-{letter}" in rows
    for letter in "efg":
        assert f"{APPX}#pl04-loai-{letter}" in rows
