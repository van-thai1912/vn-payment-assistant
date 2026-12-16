import json

from conftest import LAW, VBHN

from eval.retrieval import dump_report, format_tables, pick_best, run_eval

QUESTIONS = [
    {
        "id": "q1",
        "question": "Hạn mức giao dịch qua ví điện tử một tháng là bao nhiêu?",
        "type": "lookup",
        "mode": "current",
        "gold": [{"slug": VBHN, "article": "26", "clause": "1"}],
    },
    {
        "id": "q2",
        "question": "du lieu sinh trac hoc la gi",
        "question_accented": "dữ liệu sinh trắc học là gì",
        "type": "no_diacritics",
        "mode": "current",
        "gold": [{"slug": LAW, "article": "31", "clause": "2"}],
    },
    {
        "id": "q3",
        "question": "Ngày hiệu lực của thông tư sửa đổi là ngày nào?",
        "type": "temporal",
        "mode": "current",
        "gold": [{"slug": VBHN, "note": "fn50"}],
    },
    {
        "id": "q4",
        "question": "Giá vàng hôm nay bao nhiêu?",
        "type": "out_of_scope",
        "mode": "current",
        "gold": [],
    },
]


def report_for(tiny_index):
    index, embedder, reranker = tiny_index
    return run_eval(
        QUESTIONS,
        {"structured": index},
        embedder,
        reranker,
        configs=["dense", "bm25_syllable", "hybrid", "hybrid_rerank", "hybrid_rerank_noaccent"],
        git={"commit": "test", "dirty": False},
        warmup=False,
        log=lambda _: None,
    )


def test_report_keeps_top_lists_to_ids_and_scores(tiny_index):
    report = report_for(tiny_index)
    names = [c["name"] for c in report["configs"]]
    assert names == ["dense", "bm25_syllable", "hybrid", "hybrid_rerank", "hybrid_rerank_noaccent"]
    for config in report["configs"]:
        for record in config["questions"]:
            # BM25 alone may find nothing for an out-of-scope question
            assert record["top"] or record["type"] == "out_of_scope", record
            assert all(set(item) == {"chunk_id", "score"} for item in record["top"])
            assert len(record["top"]) <= 10
        assert config["questions_scored"] == 3
        by_type = config["by_type"]
        assert sum(row["questions"] for row in by_type.values()) == config["questions_scored"]
        assert "out_of_scope" not in by_type
        assert [o["id"] for o in config["out_of_scope"]] == ["q4"]
        assert config["latency_ms"]["total"]["p50"] is not None
    reranked = report["configs"][3]
    assert reranked["rerank_pairs"]["max"] > 0
    assert reranked["rerank_calibration"]["in_scope_top1"]["min"] is not None
    assert report["selection"]["best_config"] in names
    assert "hybrid_bm25_tokenizer" not in report["selection"]
    hybrid = next(c for c in report["configs"] if c["name"] == "hybrid")
    assert hybrid["params"]["bm25_tokenizer"] == "syllable"
    assert report["git"] == {"commit": "test", "dirty": False}


def test_dump_report_puts_each_question_on_one_line(tiny_index):
    report = report_for(tiny_index)
    text = dump_report(report)
    assert json.loads(text) == json.loads(json.dumps(report, ensure_ascii=False))
    question_lines = [line for line in text.splitlines() if '"gold_ranks"' in line]
    assert len(question_lines) == 4 * len(report["configs"])
    assert "Hạn mức" not in text.split('"configs"')[1].split('"out_of_scope"')[0]
    assert "recall@5 by question type" in format_tables(report)


def test_selection_rules():
    def result(r5, mrr, ndcg=0.0):
        return {"metrics": {"recall@5": r5, "mrr@10": mrr, "ndcg@10": ndcg}}

    tied = {"dense": result(0.8, 0.5, 0.6), "hybrid": result(0.8, 0.5, 0.6)}
    assert pick_best(tied) == "hybrid"  # ties go to the later, fuller config
    assert pick_best({"dense": result(0.9, 0.1), "hybrid": result(0.8, 0.9)}) == "dense"


def test_full_run_adds_budgets_oracle_by_doc_and_analysis(tiny_index):
    index, embedder, reranker = tiny_index
    report = run_eval(
        QUESTIONS,
        {"structured": index},
        embedder,
        reranker,
        git={"commit": "test", "dirty": False},
        warmup=False,
        log=lambda _: None,
    )
    names = [c["name"] for c in report["configs"]]
    best_rerank = report["selection"]["best_rerank_config"]
    assert best_rerank in ("hybrid_rerank", "hybrid_rerank_noaccent")
    for suffix in ("top20", "top10", "top10_len512", "accented_oracle"):
        assert f"{best_rerank}@{suffix}" in names
    assert any(
        s["config"].endswith("@fixed") and s["reason"] == "no fixed index"
        for s in report["skipped"]
    )
    by_name = {c["name"]: c for c in report["configs"]}
    budget = by_name[f"{best_rerank}@top10_len512"]
    assert budget["params"]["rerank_top"] == 10 and budget["params"]["rerank_max_length"] == 512
    oracle = {r["id"]: r for r in by_name[f"{best_rerank}@accented_oracle"]["questions"]}
    assert oracle["q2"]["query_form"] == "accented" and "query_form" not in oracle["q1"]
    assert set(by_name["dense"]["by_doc"]) == {VBHN, LAW}
    for record in by_name["hybrid_rerank"]["questions"]:
        assert len(record["gold_ranks_full"]) == len(record["gold_ranks"])
        assert record["candidates"] >= len(record["top"])
    analysis = report["analysis"]
    comparisons = {(b["comparison"], b["metric"]) for b in analysis["bootstrap"]}
    assert ("accent-aware vs accent-free BM25, reranked", "recall@5") in comparisons
    assert analysis["calibration"]["config"] == f"{best_rerank}@accented_oracle"
    assert [o["id"] for o in analysis["calibration"]["out_of_scope"]] == ["q4"]
    assert analysis["misses"]["config"] == report["selection"]["best_config"]
    tables = format_tables(report)
    assert "paired bootstrap" in tables and "refusal calibration" in tables


def test_tool_only_questions_stay_out_of_the_metrics(tiny_index):
    """A calculation no provision covers (no gold) is in scope but has nothing to rank: it is
    listed under no_gold, like the out-of-scope list, and scored nowhere."""
    index, embedder, reranker = tiny_index
    tool_only = {
        "id": "c1",
        "question": "Vay 10 triệu trả góp 12 tháng lãi 12%/năm thì mỗi tháng trả bao nhiêu?",
        "type": "calculation",
        "mode": "current",
        "gold": [],
    }
    report = run_eval(
        [*QUESTIONS, tool_only],
        {"structured": index},
        embedder,
        reranker,
        configs=["hybrid", "hybrid_rerank"],
        git={"commit": "test", "dirty": False},
        warmup=False,
        log=lambda _: None,
    )
    for config in report["configs"]:
        assert config["questions_scored"] == 3
        assert "calculation" not in config["by_type"]
        assert [r["id"] for r in config["no_gold"]] == ["c1"]
        assert [o["id"] for o in config["out_of_scope"]] == ["q4"]
    misses = report["analysis"]["misses"]["items"]
    assert all(m["id"] != "c1" for m in misses)
