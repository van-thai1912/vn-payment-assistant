import numpy as np
import pytest

from retrieval.embedder import Embedder, EmbeddingCache, LlamaIndexEmbedding, text_sha256
from retrieval.fakes import FakeSentenceModel


def embedder(tmp_path, name="fake", model=None, cache_file="cache.sqlite"):
    cache = EmbeddingCache(tmp_path / cache_file)
    return Embedder(model_name=name, model=model or FakeSentenceModel(), cache=cache)


def test_cache_round_trip(tmp_path):
    cache = EmbeddingCache(tmp_path / "c.sqlite")
    vector = np.arange(4, dtype=np.float32)
    cache.put_many("m@8", [("abc", vector)])
    found = cache.get_many("m@8", ["abc", "missing"])
    assert list(found) == ["abc"]
    assert np.array_equal(found["abc"], vector)
    assert cache.count() == cache.count("m@8") == 1
    cache.close()


def test_encode_returns_normalized_float32_rows(tmp_path):
    emb = embedder(tmp_path)
    vectors = emb.encode(["ví điện tử", "hạn mức"])
    assert vectors.dtype == np.float32
    assert vectors.shape == (2, 64)
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0)


def test_cached_texts_are_not_encoded_again(tmp_path):
    model = FakeSentenceModel()
    first = embedder(tmp_path, model=model)
    texts = ["ví điện tử", "hạn mức giao dịch", "ví điện tử"]
    vectors = first.encode(texts)
    assert model.texts_seen == 2  # duplicates are encoded once
    first.cache.close()

    again = FakeSentenceModel()
    second = embedder(tmp_path, model=again)
    assert np.array_equal(second.encode(texts), vectors)
    assert again.calls == 0
    assert second.stats["cache_hits"] == 3
    assert second.stats["encoded"] == 0


def test_use_cache_false_skips_the_cache(tmp_path):
    model = FakeSentenceModel()
    emb = embedder(tmp_path, model=model)
    emb.encode(["câu hỏi"], use_cache=False)
    emb.encode(["câu hỏi"], use_cache=False)
    assert model.texts_seen == 2
    assert emb.cache.count() == 0


def test_the_model_key_keeps_models_apart(tmp_path):
    a = embedder(tmp_path, name="model-a")
    a.encode(["ví điện tử"])
    a.cache.close()
    model = FakeSentenceModel()
    b = embedder(tmp_path, name="model-b", model=model)
    b.encode(["ví điện tử"])
    assert model.calls == 1
    assert b.cache.models() == {"model-a@1024": 1, "model-b@1024": 1}


def test_merge_from_adds_only_missing_rows(tmp_path):
    left, right = EmbeddingCache(tmp_path / "l.sqlite"), EmbeddingCache(tmp_path / "r.sqlite")
    left.put_many("m", [("a", np.ones(2, np.float32))])
    right.put_many("m", [("a", np.zeros(2, np.float32)), ("b", np.ones(2, np.float32))])
    right.close()
    assert left.merge_from(tmp_path / "r.sqlite") == 1
    assert np.array_equal(left.get_many("m", ["a"])["a"], np.ones(2, np.float32))
    left.close()


def test_encode_rejects_an_empty_list(tmp_path):
    with pytest.raises(ValueError):
        embedder(tmp_path).encode([])


def test_llamaindex_adapter_embeds_through_the_cache(tmp_path):
    emb = embedder(tmp_path)
    adapter = LlamaIndexEmbedding(emb)
    texts = ["ví điện tử", "hạn mức"]
    assert np.allclose(adapter.get_text_embedding_batch(texts), emb.encode(texts))
    assert emb.cache.count() == 2
    query = adapter.get_query_embedding("hạn mức ví")
    assert len(query) == 64
    assert emb.cache.get_many(emb.cache_key, [text_sha256("hạn mức ví")]) == {}
