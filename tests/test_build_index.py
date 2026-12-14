import json
import re

import numpy as np
import pytest
from conftest import CHUNKS, METADATA, write_jsonl

from ingestion.build_index import (
    appendix_token_report,
    build_index,
    chunk_nodes,
    file_sha256,
    token_cut,
)
from ingestion.metadata import ROOT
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


# --- the appendix token check -----------------------------------------------------------------


class WordTokenizer:
    """One token per word, plus a start and an end token, with character offsets."""

    def __call__(self, text, add_special_tokens=True, return_offsets_mapping=True):
        offsets = [(m.start(), m.end()) for m in re.finditer(r"\S+", text)]
        spans = [(0, 0), *offsets, (0, 0)]
        return {"input_ids": list(range(len(spans))), "offset_mapping": spans}


APPENDIX = {
    "chunk_id": "s#pl01-nhom-i-3",
    "kind": "appendix",
    "text": "crumb\nrow one two\nGhi chú: dated\nGhi chú:\nG: a b c d",
    "legend_line": 3,
}


def test_token_cut_finds_the_line_where_the_vector_stops():
    tokenizer = WordTokenizer()
    fits = token_cut(APPENDIX, tokenizer, limit=20)
    assert fits["fits"] is True and fits["tokens"] == 16 and "cut_line" not in fits
    cut = token_cut(APPENDIX, tokenizer, limit=12)  # 10 of the 14 words, up to "G:"
    assert (cut["fits"], cut["cut_line"], cut["cut_in_legend"]) == (False, 4, True)
    assert APPENDIX["text"][cut["chars_embedded"] :] == "a b c d"
    early = token_cut(APPENDIX, tokenizer, limit=7)  # cut inside the dated note line
    assert (early["cut_line"], early["cut_in_legend"]) == (2, False)


def test_appendix_token_report(monkeypatch):
    embedder = Embedder(model_name="fake", model=FakeSentenceModel())
    assert appendix_token_report(CHUNKS, embedder) == {"limit": 1024, "chunks": []}
    monkeypatch.setattr(embedder, "tokenizer", lambda: WordTokenizer())
    embedder.max_seq_length = 11
    report = appendix_token_report([APPENDIX], embedder)
    assert report["over_limit"] == ["s#pl01-nhom-i-3"] and report["cut_outside_legend"] == []
    assert report["longest"] == {"chunk_id": "s#pl01-nhom-i-3", "tokens": 16}

    def missing():
        raise OSError("not in the local cache")

    monkeypatch.setattr(embedder, "tokenizer", missing)
    assert "OSError" in appendix_token_report([APPENDIX], embedder)["skipped"]


def test_real_index_cuts_appendix_chunks_only_inside_their_legend():
    path = ROOT / "data" / "index" / "structured" / "manifest.json"
    if not path.exists():
        pytest.skip("the structured index is not built")
    tokens = json.loads(path.read_text(encoding="utf-8")).get("appendix_tokens")
    if not tokens or tokens.get("skipped") or not tokens.get("chunks"):
        pytest.skip("the index has no appendix token check")
    assert tokens["cut_outside_legend"] == []
    assert all(r["fits"] or r["cut_in_legend"] for r in tokens["chunks"])
