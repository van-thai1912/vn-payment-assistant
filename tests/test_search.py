from retrieval.hybrid import HybridRetriever
from retrieval.search import Steps, run_live, run_staged, stage_line

QUERIES = ["hạn mức giao dịch qua ví điện tử", "du lieu sinh trac hoc la gi"]


def ranking(results):
    return [[(n.node.node_id, round(n.score, 6)) for n in nodes] for _, nodes, _ in results]


def test_staged_measurement_gives_the_live_ranking(tiny_index):
    index, embedder, reranker = tiny_index
    retriever = HybridRetriever(index, embedder, reranker, k=3)
    live = run_live(retriever, QUERIES, Steps())
    staged = run_staged(retriever, QUERIES, Steps())
    assert ranking(staged) == ranking(live)
    assert not embedder.loaded  # the staged run unloaded bge-m3 before reranking
    for _, _, trace in staged:
        assert trace.rerank_pairs == len(trace.fused) > 0
        assert set(trace.timings_ms) >= {"embed", "dense", "bm25", "fusion", "rerank"}


def test_stage_line_shows_reranked_pairs(tiny_index):
    index, embedder, reranker = tiny_index
    retriever = HybridRetriever(index, embedder, reranker, k=3)
    retriever.retrieve(QUERIES[0])
    line = stage_line(retriever.last_trace)
    assert f"({retriever.last_trace.rerank_pairs} pairs)" in line
    assert line.startswith("embed ")


def test_staged_equals_live_with_a_rerank_budget(tiny_index):
    index, embedder, reranker = tiny_index
    retriever = HybridRetriever(index, embedder, reranker, k=3, rerank_top=2, rerank_max_length=8)
    live = run_live(retriever, QUERIES, Steps())
    staged = run_staged(retriever, QUERIES, Steps())
    assert ranking(staged) == ranking(live)
    assert all(trace.rerank_pairs == 2 for _, _, trace in staged)
