"""Shared fixtures: a tiny corpus indexed with the fake models. No network, no model downloads."""

import json
import os

import pytest

# A test that tried to download a model would fail fast instead of fetching gigabytes.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

VBHN = "40-2024-tt-nhnn-vbhn"
GOC = "40-2024-tt-nhnn-goc"
AMEND = "41-2025-tt-nhnn"
LAW = "91-2025-qh15"

METADATA = [
    {
        "doc_id": "40/2024/TT-NHNN",
        "slug": VBHN,
        "consolidated": True,
        "consolidates": ["40/2024/TT-NHNN", "41/2025/TT-NHNN"],
    },
    {"doc_id": "41/2025/TT-NHNN", "slug": AMEND, "consolidated": False, "consolidates": []},
    {"doc_id": "91/2025/QH15", "slug": LAW, "consolidated": False, "consolidates": []},
    {"doc_id": "40/2024/TT-NHNN", "slug": GOC, "consolidated": False, "consolidates": []},
]


def make_chunk(chunk_id, text, kind="clause", article=None, clause=None, **extra):
    slug = chunk_id.split("#")[0]
    record = {
        "chunk_id": chunk_id,
        "slug": slug,
        "doc_id": next(d["doc_id"] for d in METADATA if d["slug"] == slug),
        "kind": kind,
        "article": article,
        "clause": clause,
        "appendix": None,
        "text": text,
    }
    record.update(extra)
    return record


CHUNKS = [
    make_chunk(
        f"{VBHN}#d26",
        "Thông tư ví điện tử > Điều 26. Hạn mức giao dịch qua ví điện tử\n"
        "1. Tổng hạn mức giao dịch qua ví điện tử cá nhân tối đa là 100 triệu đồng một tháng.",
        kind="article",
        article="26",
    ),
    make_chunk(
        f"{VBHN}#d24-k1",
        "Thông tư ví điện tử > Điều 24. Liên kết ví điện tử\n"
        "1. Khách hàng phải liên kết ví điện tử với tài khoản đồng Việt Nam tại ngân hàng.",
        article="24",
        clause="1",
    ),
    make_chunk(
        f"{VBHN}#fn50",
        "Thông tư ví điện tử > Ghi chú [50]\nThông tư sửa đổi có hiệu lực từ ngày 05/11/2025.",
        kind="note",
    ),
    make_chunk(
        f"{GOC}#d26-k2",
        "Thông tư ví điện tử (bản gốc) > Điều 26. Hạn mức giao dịch qua ví điện tử\n"
        "2. Hạn mức giao dịch qua ví điện tử không áp dụng đối với học phí, viện phí.",
        article="26",
        clause="2",
    ),
    make_chunk(
        f"{AMEND}#d10",
        "Thông tư sửa đổi > Điều 10. Sửa đổi Điều 26\n"
        "Sửa đổi khoản 1 Điều 26 về hạn mức giao dịch qua ví điện tử.",
        kind="article",
        article="10",
    ),
    make_chunk(
        f"{LAW}#d31",
        "Luật Bảo vệ dữ liệu cá nhân > Điều 31. Dữ liệu sinh trắc học\n"
        "2. Dữ liệu sinh trắc học là dữ liệu về thuộc tính vật lý của một người.",
        kind="article",
        article="31",
    ),
    make_chunk(
        f"{LAW}#d7",
        "Luật Bảo vệ dữ liệu cá nhân > Điều 7. Hành vi bị nghiêm cấm\n"
        "Nghiêm cấm mua bán dữ liệu cá nhân.",
        kind="article",
        article="7",
    ),
]


def write_jsonl(path, rows):
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return path


@pytest.fixture
def fake_models():
    from retrieval.embedder import Embedder
    from retrieval.fakes import FakeCrossEncoder, FakeSentenceModel
    from retrieval.reranker import Reranker

    embedder = Embedder(model_name="fake-embedder", model=FakeSentenceModel())
    reranker = Reranker(model_name="fake-reranker", model=FakeCrossEncoder())
    return embedder, reranker


@pytest.fixture
def tiny_index(tmp_path, fake_models):
    """The tiny corpus built into tmp_path/index/structured with the fake models."""
    from ingestion.build_index import build_index
    from retrieval.embedder import EmbeddingCache
    from retrieval.hybrid import RetrievalIndex

    embedder, reranker = fake_models
    embedder.cache = EmbeddingCache(tmp_path / "cache.sqlite")
    chunks = write_jsonl(tmp_path / "chunks.jsonl", CHUNKS)
    build_index(
        chunks,
        "structured",
        embedder=embedder,
        index_root=tmp_path / "index",
        tokenizers=["syllable", "noaccent"],
        metadata=METADATA,
        log=lambda _: None,
    )
    index = RetrievalIndex.load("structured", tmp_path / "index", METADATA, embedder)
    yield index, embedder, reranker
    embedder.cache.close()
