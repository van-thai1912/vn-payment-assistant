"""RAGAS adapters, inputs and summaries, with fake models. No network, no model download."""

import asyncio
import hashlib
import json

import numpy as np
import pytest

from eval.ragas_eval import (
    METRICS,
    EmbedderRagasEmbedding,
    RagasChatLLM,
    build_metrics,
    in_scope_records,
    preflight_estimate,
    references_for,
    sample_inputs,
    score_one,
    score_records,
    summarize_scores,
    user_input,
)
from generation.fakes import FakeJSONChatModel
from generation.usage import UsageRecorder
from retrieval.embedder import Embedder
from retrieval.fakes import FakeSentenceModel


@pytest.fixture
def embeddings():
    return EmbedderRagasEmbedding(Embedder(model_name="fake", model=FakeSentenceModel()))


def test_adapters_pass_ragas_type_checks(embeddings):
    from ragas.embeddings.base import BaseRagasEmbedding
    from ragas.llms.base import InstructorBaseRagasLLM

    llm = RagasChatLLM(FakeJSONChatModel())
    assert isinstance(llm, InstructorBaseRagasLLM)
    assert isinstance(embeddings, BaseRagasEmbedding)
    metrics = build_metrics(FakeJSONChatModel(), embeddings)  # RAGAS validates both types
    assert list(metrics) == list(METRICS)


def test_chat_adapter_returns_the_parsed_model(tmp_path):
    from ragas.metrics.collections.answer_relevancy.util import AnswerRelevanceOutput

    recorder = UsageRecorder("t", ledger_path=tmp_path / "u.jsonl")
    reply = {"question": "Hạn mức là bao nhiêu?", "noncommittal": 0}
    llm = RagasChatLLM(
        FakeJSONChatModel(responses=[reply, reply]), recorder, stage="ragas:answer_relevancy"
    )
    assert llm.generate("prompt", AnswerRelevanceOutput).question == "Hạn mức là bao nhiêu?"
    parsed = asyncio.run(llm.agenerate("prompt", AnswerRelevanceOutput))
    assert parsed.noncommittal == 0
    assert [r.stage for r in recorder.records()] == ["ragas:answer_relevancy"] * 2
    assert {r.role for r in recorder.records()} == {"judge"}
    with pytest.raises(RuntimeError):
        RagasChatLLM(FakeJSONChatModel(responses=["not json"])).generate("p", AnswerRelevanceOutput)


def test_embedding_adapter_uses_the_loaded_embedder(embeddings):
    one = embeddings.embed_text("ví điện tử")
    many = asyncio.run(embeddings.aembed_texts(["ví điện tử", "hạn mức"]))
    assert len(one) == 64 and len(many) == 2
    assert np.allclose(one, many[0])
    assert np.allclose(asyncio.run(embeddings.aembed_text("ví điện tử")), one)


def test_a_real_ragas_metric_runs_through_the_adapter(embeddings):
    chat = FakeJSONChatModel(
        responses=[
            {"statements": ["Hạn mức là 100 triệu đồng.", "Hạn mức là 200 triệu đồng."]},
            {
                "statements": [
                    {"statement": "Hạn mức là 100 triệu đồng.", "reason": "có", "verdict": 1},
                    {"statement": "Hạn mức là 200 triệu đồng.", "reason": "không", "verdict": 0},
                ]
            },
        ]
    )
    metric = build_metrics(chat, embeddings)["faithfulness"]
    result = asyncio.run(
        metric.ascore(
            user_input="Hạn mức?",
            response="Hạn mức là 100 triệu đồng. Hạn mức là 200 triệu đồng.",
            retrieved_contexts=["Tối đa 100 triệu đồng một tháng."],
        )
    )
    assert result.value == pytest.approx(0.5)


def record(qid, qtype="lookup", status="answered"):
    return {
        "id": qid,
        "type": qtype,
        "status": status,
        "answerability": "full",
        "question": "Một tháng tối đa bao nhiêu?",
        "answer": "Tối đa 100 triệu đồng [1][2].",
        "context": [{"n": 1, "text": "đoạn một"}, {"n": 2, "text": "đoạn hai"}],
    }


def test_sample_inputs_strip_markers_and_keep_the_contexts():
    inputs = sample_inputs(record("a"), "Tối đa 100 triệu đồng.")
    assert inputs == {
        "user_input": "Một tháng tối đa bao nhiêu?",
        "response": "Tối đa 100 triệu đồng .",
        "retrieved_contexts": ["đoạn một", "đoạn hai"],
        "reference": "Tối đa 100 triệu đồng.",
    }


def test_in_scope_records_leave_out_out_of_scope_and_errors():
    answers = {"questions": [record("a"), record("o", "out_of_scope"), record("e", status="error")]}
    assert [r["id"] for r in in_scope_records(answers)] == ["a"]


def test_failed_metrics_are_recorded_not_raised():
    class Boom:
        async def ascore(self, **kwargs):
            raise ValueError("bad")

    class Nan:
        async def ascore(self, **kwargs):
            from ragas.metrics.result import MetricResult

            return MetricResult(value=float("nan"))

    inputs = sample_inputs(record("a"), "ref")
    scores = asyncio.run(score_one({"faithfulness": Boom(), "context_recall": Nan()}, inputs))
    assert scores["faithfulness"]["value"] is None
    assert "ValueError" in scores["faithfulness"]["error"]
    assert scores["context_recall"]["value"] is None


def test_score_records_and_summaries(tmp_path):
    class Fixed:
        def __init__(self, value):
            self.value = value

        async def ascore(self, **kwargs):
            from ragas.metrics.result import MetricResult

            return MetricResult(value=self.value)

    recorder = UsageRecorder("t", ledger_path=tmp_path / "u.jsonl")
    rows, stopped = asyncio.run(
        score_records(
            lambda child: {name: Fixed(0.5) for name in METRICS},
            [record("a"), record("b", "partial")],
            {"a": "ref a", "b": "ref b"},
            recorder,
            log=lambda _: None,
        )
    )
    assert not stopped and [r["id"] for r in rows] == ["a", "b"]
    summary = summarize_scores(rows)
    assert summary["overall"]["faithfulness"] == {"mean": 0.5, "n": 2}
    assert summary["by_type"]["partial"]["context_recall"] == 0.5
    assert summary["failures"]["factual_correctness"] == 0


def test_references_and_preflight(tmp_path):
    testset = tmp_path / "questions.jsonl"
    line = {"id": "seed-01", "question": "q", "type": "lookup", "mode": "current",
            "gold": [{"slug": "x", "article": "1", "clause": None}], "gold_answer": "đáp án",
            "verified": True, "source": "seed"}  # fmt: skip
    testset.write_text(json.dumps(line, ensure_ascii=False) + "\n", encoding="utf-8")
    sha = hashlib.sha256(testset.read_bytes()).hexdigest()
    refs, matches, held_out = references_for({"testset": {"sha256": sha}}, testset)
    assert refs == {"seed-01": "đáp án"} and matches and not held_out
    assert not references_for({"testset": {"sha256": "other"}}, testset)[1]
    assert preflight_estimate(42, tmp_path)["estimated_cost_usd"] == 0.84  # fallback $0.02
    dry = {"dry_run": True, "estimate_full_run": {"mean_cost_per_question_usd": 0.01}}
    (tmp_path / "ragas_20261212-230000.json").write_text(json.dumps(dry), encoding="utf-8")
    assert preflight_estimate(42, tmp_path)["estimated_cost_usd"] == 0.42


def test_user_input_is_the_restored_query_when_it_differs():
    typed = {**record("a"), "question": "mot thang toi da bao nhieu",
             "query": {"query": "Một tháng tối đa bao nhiêu?"}}  # fmt: skip
    assert user_input(typed) == ("Một tháng tối đa bao nhiêu?", "restored_query")
    assert sample_inputs(typed, "ref")["user_input"] == "Một tháng tối đa bao nhiêu?"
    same = {**record("b"), "query": {"query": record("b")["question"]}}
    assert user_input(same) == (same["question"], "question")
    assert user_input(record("c")) == (record("c")["question"], "question")  # no query step
