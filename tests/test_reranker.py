import numpy as np

from retrieval.reranker import Reranker


class RecordingModel:
    """Scores each pair by its text length and records the order and arguments it saw."""

    def __init__(self):
        self.seen = []
        self.kwargs = {}

    def predict(self, pairs, **kwargs):
        self.seen = [text for _, text in pairs]
        self.kwargs = kwargs
        return np.array([len(text) for _, text in pairs], dtype=np.float32)


def test_pairs_are_sorted_by_length_and_scores_come_back_in_input_order():
    model = RecordingModel()
    reranker = Reranker(model_name="fake", model=model)
    texts = ["dài nhất ở đây", "a", "trung bình"]
    scores = reranker.score("câu hỏi", texts)
    assert model.seen == sorted(texts, key=len)
    assert scores.tolist() == [float(len(t)) for t in texts]
    assert reranker.stats["pairs"] == 3
    assert reranker.stats["calls"] == 1


def test_no_texts_means_no_model_call():
    model = RecordingModel()
    reranker = Reranker(model_name="fake", model=model)
    assert reranker.score("câu hỏi", []).shape == (0,)
    assert model.seen == []


def test_max_length_is_passed_for_one_call_only():
    model = RecordingModel()
    reranker = Reranker(model_name="fake", model=model)
    reranker.score("câu hỏi", ["một", "hai"], max_length=512)
    assert model.kwargs["processing_kwargs"] == {
        "text": {"max_length": 512, "truncation": "longest_first"}
    }
    reranker.score("câu hỏi", ["một"])
    assert "processing_kwargs" not in model.kwargs  # the default path is unchanged


def test_fake_cross_encoder_truncates_to_max_length():
    from retrieval.fakes import FakeCrossEncoder

    fake = FakeCrossEncoder()
    reranker = Reranker(model_name="fake", model=fake)
    text = "đầu văn bản " + "chữ " * 20 + "hạn mức"
    full = reranker.score("hạn mức", [text])[0]
    short = reranker.score("hạn mức", [text], max_length=5)[0]
    assert full == 1.0 and short == 0.0  # the query words sit past the 5th word
    assert fake.max_lengths == [None, 5]
