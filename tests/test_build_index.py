import json

import numpy as np
from conftest import CHUNKS, METADATA, write_jsonl

from ingestion.build_index import build_index, chunk_nodes, file_sha256
from retrieval.embedder import Embedder, EmbeddingCache
from retrieval.fakes import FakeSentenceModel
from retrieval.hybrid import RetrievalIndex


def test_chunk_nodes_keep_metadata_out_of_embedded_and_llm_text():
    node = chunk_nodes(CHUNKS[:1])[0]
    assert node.node_id == CHUNKS[0]["chunk_id"]
    assert node.text == CHUNKS[0]["text"]
    assert "text" not in node.metadata
    assert node.metadata["slug"] == CHUNKS[0]["slug"]
    assert set(node.excluded_embed_metadata_keys) == set(node.metadata)
    assert set(node.excluded_llm_metadata_keys) == set(node.metadata)
    assert node.get_content(metadata_mode="embed") == node.text


def test_build_then_load_round_trip(tiny_index, tmp_path):
    index, _, _ = tiny_index
    assert index.size == len(CHUNKS)
    assert set(index.nodes) == {c["chunk_id"] for c in CHUNKS}
    assert set(index.bm25) == {"syllable", "noaccent"}
    manifest = json.loads((tmp_path / "index" / "structured" / "manifest.json").read_text("utf-8"))
    assert manifest["chunks"]["count"] == len(CHUNKS)
    assert manifest["chunks"]["sha256"] == file_sha256(tmp_path / "chunks.jsonl")
    assert manifest["embedding"]["dimension"] == 64
    assert manifest["embedding"]["encoded"] == len(CHUNKS)
    assert manifest["superseded_slugs_at_build"] == [
        "40-2024-tt-nhnn-goc",
        "41-2025-tt-nhnn",
    ]
    assert manifest["vector_store"]["faiss_index"] == "IndexFlatIP"
    assert "default__vector_store.json" in manifest["files"]
    # FAISS holds the same vectors as the cache
    faiss_index = index.vector_index.vector_store.client
    first = index.position_ids[0]
    cached = index.nodes[first].text
    assert np.allclose(faiss_index.reconstruct(0), FakeSentenceModel().encode([cached])[0])


def test_a_rebuild_with_a_warm_cache_never_loads_the_model(tmp_path):
    chunks = write_jsonl(tmp_path / "chunks.jsonl", CHUNKS)
    cache = EmbeddingCache(tmp_path / "cache.sqlite")
    first = Embedder(model_name="fake", model=FakeSentenceModel(), cache=cache)
    build_index(chunks, "s", embedder=first, index_root=tmp_path, tokenizers=["syllable"],
                metadata=METADATA, log=lambda _: None)  # fmt: skip

    second = Embedder(model_name="fake", cache=cache)  # no model: loading would download it
    manifest = build_index(
        chunks,
        "s",
        embedder=second,
        index_root=tmp_path,
        tokenizers=["syllable"],
        metadata=METADATA,
        log=lambda _: None,
    )
    assert manifest["embedding"]["encoded"] == 0
    assert manifest["embedding"]["cache_hits"] == len(CHUNKS)
    assert manifest["embedding"]["model_loaded"] is False
    assert not second.loaded
    assert RetrievalIndex.load("s", tmp_path, METADATA).size == len(CHUNKS)
    assert not (tmp_path / ".tmp-s").exists()
    cache.close()
