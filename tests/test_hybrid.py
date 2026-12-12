import pytest
from conftest import AMEND, GOC, LAW, METADATA, VBHN
from llama_index.core.base.base_retriever import BaseRetriever
from llama_index.core.schema import MetadataMode, QueryBundle

from ingestion.metadata import load_metadata
from retrieval.hybrid import HybridRetriever, in_mode, rrf_fuse, superseded_slugs

# --- reciprocal rank fusion -------------------------------------------------------------------


def test_rrf_scores_and_order():
    fused = dict(rrf_fuse({"dense": ["x", "y"], "bm25": ["y", "z"]}, k=60))
    assert fused == pytest.approx({"y": 1 / 62 + 1 / 61, "x": 1 / 61, "z": 1 / 62})
    assert [c for c, _ in rrf_fuse({"dense": ["x", "y"], "bm25": ["y", "z"]})] == ["y", "x", "z"]


def test_rrf_ties_go_to_the_better_single_rank_then_the_id():
    assert [c for c, _ in rrf_fuse({"a": ["q", "p"], "b": ["p", "q"]})] == ["p", "q"]
    assert [c for c, _ in rrf_fuse({"a": ["c2", "z"], "b": ["b1"]})] == ["b1", "c2", "z"]


def test_rrf_with_one_list_keeps_its_order():
    assert [c for c, _ in rrf_fuse({"dense": ["c", "a", "b"]})] == ["c", "a", "b"]


# --- modes ------------------------------------------------------------------------------------


def test_superseded_slugs_from_metadata():
    corpus = [VBHN, GOC, AMEND, LAW]
    assert superseded_slugs(METADATA, corpus) == {GOC, AMEND}
    assert superseded_slugs(METADATA, [GOC, AMEND, LAW]) == set()  # no VBHN in the corpus


def test_superseded_slugs_on_the_real_metadata():
    corpus = [
        "40-2024-tt-nhnn-vbhn",
        "41-2025-tt-nhnn",
        "52-2024-nd-cp",
        "50-2024-tt-nhnn-vbhn",
        "91-2025-qh15",
        "40-2024-tt-nhnn-goc",
    ]
    assert superseded_slugs(load_metadata(), corpus) == {"40-2024-tt-nhnn-goc", "41-2025-tt-nhnn"}


def test_notes_stay_in_both_modes():
    superseded = {GOC}
    assert in_mode({"slug": GOC, "kind": "note"}, "current", superseded)
    assert in_mode({"slug": GOC, "kind": "fixed", "source": "note"}, "current", superseded)
    assert not in_mode({"slug": GOC, "kind": "article"}, "current", superseded)
    assert not in_mode({"slug": GOC, "kind": "fixed", "source": "body"}, "current", superseded)
    assert in_mode({"slug": GOC, "kind": "article"}, "all", superseded)
    with pytest.raises(ValueError):
        in_mode({"slug": GOC}, "latest", superseded)


# --- the retriever on a tiny index ------------------------------------------------------------


def retriever(index, embedder, reranker, **kwargs):
    defaults = {"k": 10, "use_reranker": False, "accent_insensitive": False}
    return HybridRetriever(index, embedder, reranker, **{**defaults, **kwargs})


def test_current_mode_leaves_out_superseded_documents_but_keeps_notes(tiny_index):
    index, embedder, reranker = tiny_index
    query = "hạn mức giao dịch qua ví điện tử học phí ngày hiệu lực"
    current = [n.node.node_id for n in retriever(index, embedder, reranker).retrieve(query)]
    assert not [c for c in current if c.startswith((GOC, AMEND))]
    assert f"{VBHN}#fn50" in current
    everything = retriever(index, embedder, reranker, mode="all").retrieve(query)
    assert f"{GOC}#d26-k2" in [n.node.node_id for n in everything]


def test_stage_switches(tiny_index):
    index, embedder, reranker = tiny_index
    dense = retriever(index, embedder, reranker, use_bm25=False)
    dense.retrieve("hạn mức ví điện tử")
    assert dense.last_trace.fused_by == "dense"
    assert not dense.last_trace.bm25
    assert set(dense.last_trace.timings_ms) == {"embed", "dense", "fusion"}

    bm25 = retriever(index, embedder, reranker, use_dense=False)
    bm25.retrieve("hạn mức ví điện tử")
    assert bm25.last_trace.fused_by == "bm25"
    assert set(bm25.last_trace.timings_ms) == {"bm25", "fusion"}

    both = retriever(index, embedder, reranker)
    both.retrieve("hạn mức ví điện tử")
    assert both.last_trace.fused_by == "rrf"

    with pytest.raises(ValueError):
        retriever(index, embedder, reranker, use_dense=False, use_bm25=False)
    with pytest.raises(ValueError):
        retriever(index, embedder, None, use_reranker=True)
    with pytest.raises(ValueError):
        retriever(index, embedder, reranker, bm25_tokenizer="unknown")  # not built in this index


def test_queries_without_diacritics_use_the_accent_free_bm25(tiny_index):
    index, embedder, reranker = tiny_index
    on = retriever(index, embedder, reranker, use_dense=False, accent_insensitive=True)
    on.retrieve("han muc giao dich vi dien tu")
    assert on.last_trace.bm25_index == "noaccent"
    assert on.last_trace.bm25[0][0] == f"{VBHN}#d26"

    off = retriever(index, embedder, reranker, use_dense=False, accent_insensitive=False)
    off.retrieve("han muc giao dich vi dien tu")
    assert off.last_trace.bm25_index == "syllable"
    # only the syllables without diacritics ("giao", "vi") match the accented index
    target = f"{VBHN}#d26"
    assert dict(on.last_trace.bm25)[target] > dict(off.last_trace.bm25).get(target, 0.0)

    on.retrieve("hạn mức giao dịch")  # with diacritics: the normal index
    assert on.last_trace.bm25_index == "syllable"


def test_reranker_orders_the_fused_candidates(tiny_index):
    index, embedder, reranker = tiny_index
    r = retriever(index, embedder, reranker, use_reranker=True, k=3)
    nodes = r.retrieve("dữ liệu sinh trắc học là gì")
    trace = r.last_trace
    assert trace.rerank_pairs == len(trace.fused)
    assert len(nodes) == 3
    scores = [n.score for n in nodes]
    assert scores == sorted(scores, reverse=True)
    assert nodes[0].node.node_id == f"{LAW}#d31"
    assert "rerank" in trace.timings_ms


def test_nodes_carry_stage_ranks_kept_out_of_llm_text(tiny_index):
    index, embedder, reranker = tiny_index
    r = retriever(index, embedder, reranker, use_reranker=True, k=2)
    nodes = r.retrieve("liên kết ví điện tử với tài khoản ngân hàng")
    assert isinstance(r, BaseRetriever)
    info = nodes[0].node.metadata["retrieval"]
    assert info["final_rank"] == 1
    assert {"dense_rank", "bm25_rank", "rrf_rank", "rerank_rank", "bm25_index"} <= set(info)
    assert "retrieval" in nodes[0].node.excluded_llm_metadata_keys
    assert nodes[0].node.get_content(metadata_mode=MetadataMode.LLM) == nodes[0].node.text
    # the stored node is not changed
    assert "retrieval" not in index.nodes[nodes[0].node.node_id].metadata


def test_a_given_query_embedding_skips_the_embedder(tiny_index):
    index, embedder, reranker = tiny_index
    vector = embedder.encode(["hạn mức ví điện tử"], use_cache=False)[0].tolist()
    calls = embedder._model.calls
    r = retriever(index, embedder, reranker, use_bm25=False)
    r.retrieve(QueryBundle(query_str="hạn mức ví điện tử", embedding=vector))
    assert embedder._model.calls == calls
    assert "embed" not in r.last_trace.timings_ms


def test_k_limits_the_results(tiny_index):
    index, embedder, reranker = tiny_index
    assert len(retriever(index, embedder, reranker, k=2).retrieve("ví điện tử")) == 2


def test_rerank_top_reranks_only_the_first_n_and_keeps_the_rest_in_fused_order(tiny_index):
    index, embedder, reranker = tiny_index
    query = "dữ liệu sinh trắc học là gì"
    full = retriever(index, embedder, reranker, use_reranker=True, k=10)
    full.retrieve(query)
    fused = [c for c, _ in full.last_trace.fused]
    assert len(fused) > 3

    top = retriever(index, embedder, reranker, use_reranker=True, k=10, rerank_top=2)
    nodes = top.retrieve(query)
    trace = top.last_trace
    assert trace.rerank_pairs == 2
    assert {c for c, _ in trace.reranked} == set(fused[:2])
    ids = [n.node.node_id for n in nodes]
    assert sorted(ids[:2]) == sorted(fused[:2]) and ids[2:] == fused[2 : len(ids)]
    assert [c for c, _ in trace.ordered] == ids  # k covers every candidate here
    assert top.settings()["rerank_top"] == 2
    with pytest.raises(ValueError):
        retriever(index, embedder, reranker, use_reranker=True, rerank_top=0)


def test_rerank_max_length_reaches_the_model(tiny_index):
    index, embedder, reranker = tiny_index
    r = retriever(index, embedder, reranker, use_reranker=True, rerank_max_length=3)
    r.retrieve("hạn mức giao dịch")
    assert reranker._model.max_lengths[-1] == 3
    assert r.settings()["rerank_max_length"] == 3
