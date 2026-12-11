import numpy as np

from retrieval.reranker import Reranker


class RecordingModel:
    """Scores each pair by its text length and records the order it saw."""

    def __init__(self):
        self.seen = []

    def predict(self, pairs, **_):
        self.seen = [text for _, text in pairs]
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
