import json

from conftest import LAW, VBHN

from eval.retrieval import dump_report, format_tables, pick_best, pick_tokenizer, run_eval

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
    assert report["selection"]["hybrid_bm25_tokenizer"] == "syllable"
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

    assert pick_tokenizer({"bm25_syllable": result(0.5, 0.5), "bm25_pyvi": result(0.5, 0.5)}) == (
        "syllable"
    )
    assert pick_tokenizer({"bm25_syllable": result(0.5, 0.4), "bm25_pyvi": result(0.5, 0.5)}) == (
        "pyvi"
    )
    assert pick_tokenizer({}) == "syllable"
    tied = {"dense": result(0.8, 0.5, 0.6), "hybrid": result(0.8, 0.5, 0.6)}
    assert pick_best(tied) == "hybrid"  # ties go to the later, fuller config
    assert pick_best({"dense": result(0.9, 0.1), "hybrid": result(0.8, 0.9)}) == "dense"
