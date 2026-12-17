"""Answer-eval metrics on hand-made records, the dry-run selection, estimates, rescoring and the
gate calibration rule. No network."""

import json

import pytest

from eval.answer_eval import (
    DRY_RUN_TYPES,
    all_metrics,
    char_score,
    citation_metrics,
    comparison,
    context_recall,
    estimate,
    expected_answerability,
    levenshtein,
    main,
    norm_question,
    preflight_estimate,
    query_metrics,
    refusal_metrics,
    rescore,
    typed_sample,
    with_ids,
    write_report,
)
from eval.gate_calibration import calibrate
from eval.retrieval import load_questions
from generation.answer import CHECKS_VERSION


def checks(passed=True, quotes=(1, 1), numbers=(2, 2)):
    issues = [] if passed else [{"rule": "number_not_found", "message": "x", "detail": {}}]
    return {
        "passed": passed,
        "citations": {
            "passed": True,
            "issues": [],
            "stats": {
                "markers": 2,
                "markers_in_range": 2,
                "citations": quotes[1],
                "quotes_found": quotes[0],
                "sentences_needing_marker": 2,
                "sentences_with_marker": 2,
                "references": 1,
                "references_consistent": 1,
            },
        },
        "numbers": {
            "passed": passed,
            "issues": issues,
            "stats": {"numbers": numbers[1], "numbers_supported": numbers[0]},
        },
    }


def record(qid, qtype, *, answerability="full", status="answered", query=None, question="câu",
           mode="current", label_mode="current", accented=None, would_refuse=False,
           first=None, final=None, ranks=(1,), cost=0.002, timings=None):  # fmt: skip
    first = first or checks()
    return {
        "id": qid,
        "type": qtype,
        "question": question,
        "question_accented": accented,
        "label_mode": label_mode,
        "mode_predicted": mode,
        "query": {"query": query or question, "mode": mode, "source": "llm"},
        "answerability": answerability,
        "status": status,
        "gate": {"would_refuse": would_refuse},
        "checks": {"first": first, "final": final or first},
        "context_gold_ranks": list(ranks) if qtype != "out_of_scope" else [],
        "gold": [{"slug": "x", "article": "1", "clause": None}] * len(ranks),
        "timings_ms": timings or {"query": 900.0, "answer": 8000.0, "total": 9500.0},
        "usage": {"cost_usd": cost, "calls": 2, "input_tokens": 9000, "output_tokens": 1500,
                  "by_stage": {"answer": {"cost_usd": cost}}},
    }  # fmt: skip


def test_typed_sample_takes_the_first_question_of_each_type():
    questions = load_questions()
    picked = typed_sample(questions)
    assert [q["id"] for q in picked] == ["seed-01", "seed-05", "seed-07", "seed-09", "q41"]
    assert sorted(q["type"] for q in picked) == sorted(DRY_RUN_TYPES)


def test_ids_add_questions_to_the_dry_run_in_test_set_order():
    questions = load_questions()
    picked, added = with_ids(questions, typed_sample(questions), "q45, seed-05,q23")
    assert added == ["q45", "q23"]  # seed-05 is already in the sample
    assert [q["id"] for q in picked] == ["seed-01", "seed-05", "seed-07", "seed-09", "q23", "q41",
                                         "q45"]  # fmt: skip
    with pytest.raises(SystemExit):
        with_ids(questions, [], "q45,p9-99")


def test_levenshtein_and_char_score():
    assert levenshtein("ví điện tử", "vi dien tu") == 4
    assert char_score("abc", "abc") == 1.0
    assert char_score("abcd", "abce") == 0.75
    assert norm_question("Mở ví  điện tử thì cần gì?") == "mở ví điện tử thì cần gì"
    assert norm_question("hoà") == norm_question("hòa")


def test_query_metrics():
    records = [
        record("a", "no_diacritics", question="mo vi", query="mở ví", accented="mở ví"),
        record("b", "no_diacritics", question="vdt", query="ví điện từ", accented="ví điện tử"),
        record("c", "lookup", question="Hạn mức?", query="Hạn mức?"),
        record("d", "temporal", question="Trước đây?", query="Trước đây thế nào?",
               mode="current", label_mode="all"),
    ]  # fmt: skip
    m = query_metrics(records)
    assert m["diacritics"]["exact_match"] == 0.5
    assert 0.8 < m["diacritics"]["char_score_mean"] < 1.0
    assert m["accented_unchanged"]["unchanged"] == 1
    assert m["accented_unchanged"]["changed_ids"] == ["d"]
    assert m["mode"]["accuracy"] == 0.75 and m["mode"]["wrong_ids"] == ["d"]
    assert m["mode"]["confusion"] == {"current": {"current": 3}, "all": {"current": 1}}


def test_refusal_metrics_count_both_levels():
    records = [
        record("o1", "out_of_scope", answerability="none", status="refused_by_model"),
        record("o2", "out_of_scope", would_refuse=True),
        record("o3", "out_of_scope", answerability="none", would_refuse=True),
        record("o4", "out_of_scope"),
        record("i1", "lookup"),
        record("i2", "lookup", answerability="none", status="refused_by_model"),
        record("p1", "partial", answerability="partial"),
        record("p2", "partial", answerability="full"),
    ]
    m = refusal_metrics(records)
    oos = m["out_of_scope"]
    assert (oos["refused_by_gate"], oos["refused_by_model"], oos["refused_by_either"]) == (2, 2, 3)
    assert oos["accepted_ids"] == ["o4"]
    assert m["in_scope"]["answered"] == 3 and m["in_scope"]["refused_ids"] == ["i2"]
    assert m["partial"]["labelled_partial"] == 1


def test_citation_metrics_first_pass_and_after_repair():
    records = [
        record("a", "lookup", first=checks(False, numbers=(1, 2)), final=checks(True)),
        record("b", "lookup", first=checks(True, quotes=(1, 2))),
    ]
    first, final = citation_metrics(records, "first"), citation_metrics(records, "final")
    assert first["pass_rate"]["both"] == 0.5 and final["pass_rate"]["both"] == 1.0
    assert first["numbers_supported"] == {"n": 3, "of": 4, "rate": 0.75}
    assert first["quotes_found"] == {"n": 2, "of": 3, "rate": 0.6667}
    assert first["issues_by_rule"] == {"number_not_found": 1}


def test_context_recall_ignores_out_of_scope():
    records = [
        record("a", "lookup", ranks=(1, None)),
        record("b", "multi_hop", ranks=(3,)),
        record("o", "out_of_scope"),
    ]
    m = context_recall(records)
    assert m["questions"] == 2 and m["recall"] == 0.75 and m["hit"] == 1.0
    assert m["by_type"] == {"lookup": 0.5, "multi_hop": 1.0}
    assert m["missed"][0]["id"] == "a"


def test_latency_cost_and_estimate():
    records = [
        record("a", "lookup", cost=0.002, timings={"answer": 8000.0, "repair": 4000.0,
                                                    "total": 13000.0}),
        record("b", "lookup", cost=0.004, timings={"answer": 6000.0, "total": 7000.0}),
    ]  # fmt: skip
    m = all_metrics(records)
    assert m["latency_ms"]["answer"]["p50"] == 7000.0
    assert m["latency_ms"]["answer_plus_repair"]["p50"] == 9000.0
    assert m["cost"]["total_usd"] == 0.006 and m["cost"]["mean_per_question_usd"] == 0.003
    e = estimate(records, 50)
    assert e["estimated_cost_usd"] == 0.15


def test_preflight_estimate_uses_the_latest_dry_run(tmp_path):
    assert preflight_estimate(50, tmp_path)["estimated_cost_usd"] == 0.5  # fallback $0.01
    dry = {"dry_run": True, "estimate_full_run": {"mean_cost_per_question_usd": 0.004}}
    (tmp_path / "answers_20261212-230000.json").write_text(json.dumps(dry), encoding="utf-8")
    pre = preflight_estimate(50, tmp_path)
    assert pre["estimated_cost_usd"] == 0.2 and "answers_20261212-230000.json" in pre["basis"]


def test_expected_answerability():
    assert expected_answerability("out_of_scope") == "none"
    assert expected_answerability("partial") == "partial"
    assert expected_answerability("lookup") == "full"


def _saved_record(first_answer, repair_answer=None):
    text = (
        "40/2024/TT-NHNN > Điều 26. Hạn mức\nTình trạng: đang có hiệu lực.\n"
        "1. Tối đa là 100 (một trăm) triệu đồng Việt Nam trong một tháng."
    )
    out = {"answer": first_answer, "citations": [{"id": 1, "quote": "tối đa là 100 (một trăm)"
           " triệu đồng"}], "answerability": "full"}  # fmt: skip
    rec = record("a", "lookup", status="repaired" if repair_answer else "answered")
    rec["context"] = [{"n": 1, "chunk_id": "x#d26", "article": "26", "clause": None,
                       "kind": "article", "text": text}]  # fmt: skip
    rec["outputs"] = {"first": out, "repair": None}
    if repair_answer:
        rec["outputs"]["repair"] = {**out, "answer": repair_answer}
    return rec


def test_rescore_reruns_the_checks_on_saved_outputs(tmp_path):
    report = {
        "timestamp": "2026-12-12T23:00:00+07:00",
        "questions": [
            _saved_record("Hạn mức 100 triệu đồng mỗi tháng [1]."),
            _saved_record("Hạn mức 200 triệu đồng [1].", "Hạn mức 100 triệu đồng [1]."),
        ],
    }
    path = tmp_path / "answers_20261212-230000.json"
    path.write_text(json.dumps(report, ensure_ascii=False), encoding="utf-8")
    out = rescore(path)
    first, second = out["questions"]
    assert first["status"] == "answered" and first["checks"]["first"]["passed"]
    assert second["status"] == "repaired"
    assert not second["checks"]["first"]["passed"] and second["checks"]["final"]["passed"]
    assert out["rescored_from"] == path.name
    assert out["metrics"]["citations_after_repair"]["pass_rate"]["both"] == 1.0


def test_comparison_of_two_runs():
    a = {
        "config": {"models": {"answer": {"effort": "medium"}}},
        "questions": [record("a", "lookup"), record("o", "out_of_scope", answerability="none")],
    }
    b = {"config": {"models": {"answer": {"effort": "low"}}},
         "questions": [record("a", "lookup", answerability="partial"),
                       record("o", "out_of_scope", answerability="none")]}  # fmt: skip
    c = comparison(a, b)
    assert c["a"]["effort"] == "medium" and c["b"]["effort"] == "low"
    assert c["a"]["answerability_as_expected"] == 2 and c["b"]["answerability_as_expected"] == 1
    assert c["a"]["answer_call_ms"]["p50"] == 8000.0


# --- gate calibration -------------------------------------------------------------------------


def test_calibration_threshold_is_lowest_in_scope_minus_the_margin():
    rows = [
        {"id": "a", "in_scope": True, "top1_cosine": 0.61},
        {"id": "b", "in_scope": True, "top1_cosine": 0.48},
        {"id": "o1", "in_scope": False, "top1_cosine": 0.40},
        {"id": "o2", "in_scope": False, "top1_cosine": 0.47},
        {"id": "o3", "in_scope": False, "top1_cosine": 0.55},
    ]
    result = calibrate(rows)
    assert result["threshold"] == 0.46
    assert result["in_scope"]["min_ids"] == ["b"] and result["in_scope"]["refused"] == 0
    assert result["out_of_scope"]["caught_ids"] == ["o1"]
    assert result["out_of_scope"]["passed_ids"] == ["o2", "o3"]
    with pytest.raises(ValueError):
        calibrate([{"id": "o", "in_scope": False, "top1_cosine": 0.1}])


def test_rescore_keeps_the_first_answer_when_the_saved_repair_is_broken(tmp_path):
    rec = _saved_record("Hạn mức 100 triệu đồng mỗi tháng [1]. Mức 100 triệu đồng tính theo tháng.")
    rec["outputs"]["repair"] = {"answer": "Câu hỏi nói quy định này ", "citations": [],
                                "answerability": "full"}  # fmt: skip
    rec["status"], rec["answer"] = "repaired", "Câu hỏi nói quy định này "
    path = tmp_path / "answers_20261212-230000.json"
    report = {"timestamp": "2026-12-12T23:00:00+07:00", "questions": [rec]}
    path.write_text(json.dumps(report, ensure_ascii=False), encoding="utf-8")
    [out] = rescore(path)["questions"]
    assert out["status"] == "failed_checks" and out["outputs"]["kept"] == "first"
    assert out["answer"].startswith("Hạn mức 100 triệu đồng")
    assert out["sources"][0]["provision"] == "Điều 26"
    assert out["citations"][0]["found"] is True


def test_rescore_keeps_the_live_source_labels_when_the_answer_is_unchanged(tmp_path):
    rec = _saved_record("Hạn mức 100 triệu đồng mỗi tháng [1].")
    rec["answer"] = rec["outputs"]["first"]["answer"]
    live = [{"n": 1, "chunk_id": "x#d26", "document": "Thông tư 40/2024/TT-NHNN (văn bản hợp"
             " nhất)", "provision": "Điều 26"}]  # fmt: skip
    rec["sources"] = live
    path = tmp_path / "answers_20261212-230000.json"
    report = {"timestamp": "2026-12-12T23:00:00+07:00", "questions": [rec]}
    path.write_text(json.dumps(report, ensure_ascii=False), encoding="utf-8")
    [out] = rescore(path)["questions"]
    assert out["sources"] == live


def test_rescore_applies_the_current_marker_rule(tmp_path):
    # the first answer failed only on today's date under c1; the saved repair goes unused
    rec = _saved_record("Hạn mức 100 triệu đồng mỗi tháng [1]. Hôm nay là 12/12/2026.",
                        "Hạn mức 100 triệu đồng mỗi tháng [1].")  # fmt: skip
    path = tmp_path / "answers_20261212-230000.json"
    report = {"timestamp": "2026-12-12T23:00:00+07:00", "questions": [rec]}
    path.write_text(json.dumps(report, ensure_ascii=False), encoding="utf-8")
    out = rescore(path, metadata=[])
    [q] = out["questions"]
    assert out["checks_version"] == CHECKS_VERSION == "c3"
    assert q["status"] == "answered" and q["outputs"]["kept"] == "first"
    assert "saved repair is unused" in q["note"]
    assert out["metrics"]["citations_first_pass"]["sentences_exempt"] == 1


def test_a_rescore_gets_a_versioned_file_and_never_overwrites(tmp_path, capsys):
    rec = _saved_record("Hạn mức 100 triệu đồng mỗi tháng [1].")
    path = tmp_path / "answers_20261212-230000.json"
    report = {"timestamp": "2026-12-12T23:00:00+07:00", "selection": "1", "questions": [rec]}
    path.write_text(json.dumps(report, ensure_ascii=False), encoding="utf-8")
    assert main(["--rescore", str(path), "--reports-dir", str(tmp_path)]) == 0
    written = tmp_path / f"answers_20261212-230000_rescored-{CHECKS_VERSION}.json"
    assert written.exists()
    before = written.read_bytes()
    assert main(["--rescore", str(path), "--reports-dir", str(tmp_path)]) == 4
    assert written.read_bytes() == before and "not written" in capsys.readouterr().out
    with pytest.raises(FileExistsError):
        write_report(rescore(path, metadata=[]), tmp_path, suffix=f"_rescored-{CHECKS_VERSION}")


def test_exempt_sentences_are_counted_only_where_the_checks_report_them():
    old = [record("a", "lookup")]
    assert citation_metrics(old, "first")["sentences_exempt"] is None
    new = record("b", "lookup")
    new["checks"]["first"]["citations"]["stats"]["sentences_exempt"] = 2
    assert citation_metrics([new], "first")["sentences_exempt"] == 2


def test_comparison_counts_over_hedging_and_flips():
    def run(prompt, answers):
        recs = [
            record("l1", "lookup", answerability=answers[0]),
            record("l2", "lookup", answerability=answers[1]),
            record("p", "partial", answerability="partial"),
            record("o", "out_of_scope", answerability="none", would_refuse=True),
        ]
        return {"config": {"models": {"answer": {"effort": "medium"}},
                           "prompt_versions": {"answer": prompt}}, "questions": recs}  # fmt: skip

    c = comparison(run("a2", ["partial", "partial"]), run("a3", ["full", "partial"]))
    assert c["a"]["prompt"] == "a2" and c["b"]["prompt"] == "a3"
    hedged = {"questions": 2, "partial": 2, "rate": 1.0, "ids": ["l1", "l2"]}
    assert c["a"]["over_hedging"] == hedged
    assert c["b"]["over_hedging"]["partial"] == 1
    assert c["b"]["partial_labelled_partial"] == {"n": 1, "of": 1}
    assert c["b"]["out_of_scope_refused"] == {"model": 1, "gate": 1, "either": 1, "of": 1}
    assert c["answerability_flips_a_to_b"] == {"partial->full": ["l1"]}


def test_preflight_estimate_from_a_named_report(tmp_path):
    source = tmp_path / "answers_x.json"
    source.write_text(json.dumps({"metrics": {"cost": {"mean_per_question_usd": 0.003}}}))
    pre = preflight_estimate(20, tmp_path, source)
    assert pre["estimated_cost_usd"] == 0.06 and pre["source"] == "answers_x.json"


def test_rescore_with_a_test_set_recomputes_gold_ranks(tmp_path):
    rec = _saved_record("Hạn mức 100 triệu đồng mỗi tháng [1].")
    rec["context"][0]["slug"] = "x"
    rec["context_gold_ranks"] = [None]
    report = {"timestamp": "2026-12-12T23:00:00+07:00", "questions": [rec]}
    path = tmp_path / "answers_20261212-230000.json"
    path.write_text(json.dumps(report, ensure_ascii=False), encoding="utf-8")
    question = {
        "id": rec["id"], "question": rec["question"], "type": "lookup", "mode": "current",
        "gold": [{"slug": "x", "article": "26", "clause": None,
                  "evidence": "100 triệu"}],
        "gold_answer": "x", "verified": True, "source": "drafted",
    }  # fmt: skip
    testset = tmp_path / "questions.jsonl"
    testset.write_text(json.dumps(question, ensure_ascii=False) + "\n", encoding="utf-8")
    out = rescore(path, metadata=[], testset=testset)
    assert out["questions"][0]["context_gold_ranks"] == [1]
    assert out["questions"][0]["gold"] == [{k: v for k, v in question["gold"][0].items()
                                            if k != "evidence"}]  # fmt: skip
    assert out["testset"]["regolded"] is True and out["testset"]["questions"] == 1
