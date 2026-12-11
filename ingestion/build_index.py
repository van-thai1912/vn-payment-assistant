"""Build the retrieval index for one chunks file: data/index/{name}/.

Usage:
    uv run python -m ingestion.build_index                       # structured chunks
    uv run python -m ingestion.build_index --chunks data/processed/chunks_fixed.jsonl --name fixed

Each chunk becomes a LlamaIndex TextNode: id_ = chunk_id, text = the chunk text, metadata = the
other chunk fields, all kept out of the embedding and LLM text. The nodes go into a
VectorStoreIndex on a FAISS inner-product index of normalized bge-m3 vectors.
- Embeddings go through the on-disk cache (data/index/embedding_cache.sqlite): a rebuild
  re-embeds only changed chunks, and does not even load the model when nothing changed.
- One BM25 index per tokenizer is written as token lists: syllable, pyvi (when it works) and
  noaccent.
- manifest.json records the models, the chunk file checksum, counts, timings, the device, memory
  and library versions.

The index is written to a temporary folder first and replaces data/index/{name}/ at the end.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import time
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

from llama_index.core.schema import TextNode

from ingestion.metadata import METADATA_PATH, ROOT, load_metadata
from retrieval.bm25 import BM25Index
from retrieval.embedder import CACHE_PATH, Embedder, EmbeddingCache, LlamaIndexEmbedding
from retrieval.hybrid import INDEX_ROOT, superseded_slugs
from retrieval.runtime import device_report, git_info, memory_mb, now_vn, package_versions
from retrieval.stores.faiss_store import build_vector_index
from retrieval.text_norm import available_tokenizers, pyvi_available

CHUNKS_PATH = ROOT / "data" / "processed" / "chunks.jsonl"


def read_chunks(path: Path) -> list[dict[str, Any]]:
    with Path(path).open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def display_path(path: Path) -> str:
    path = Path(path).resolve()
    return path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else path.as_posix()


def chunk_nodes(chunks: list[dict[str, Any]]) -> list[TextNode]:
    """One TextNode per chunk; every metadata key is excluded from embedding and LLM text."""
    nodes = []
    for chunk in chunks:
        metadata = {key: value for key, value in chunk.items() if key != "text"}
        keys = sorted(metadata)
        nodes.append(
            TextNode(
                id_=chunk["chunk_id"],
                text=chunk["text"],
                metadata=metadata,
                excluded_embed_metadata_keys=list(keys),
                excluded_llm_metadata_keys=list(keys),
            )
        )
    return nodes


def build_index(
    chunks_path: Path,
    name: str = "structured",
    *,
    embedder: Embedder,
    index_root: Path = INDEX_ROOT,
    tokenizers: list[str] | None = None,
    limit: int | None = None,
    metadata: list[dict[str, Any]] | None = None,
    git: dict[str, Any] | None = None,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Build data/index/{name}/ from a chunks file and return its manifest."""
    started = time.perf_counter()
    chunks = read_chunks(chunks_path)[:limit]
    if not chunks:
        raise ValueError(f"{chunks_path} has no chunks")
    ids = [c["chunk_id"] for c in chunks]
    duplicates = sorted(cid for cid, n in Counter(ids).items() if n > 1)
    if duplicates:
        raise ValueError(f"duplicate chunk ids: {duplicates[:5]}")
    nodes = chunk_nodes(chunks)
    texts = [node.text for node in nodes]

    before = dict(embedder.stats)
    log(f"[{name}] embedding {len(texts)} chunks ({embedder.model_name}, {embedder.device})")
    vectors = embedder.encode(texts)
    for node, vector in zip(nodes, vectors, strict=True):
        node.embedding = vector.tolist()
    dim = int(vectors.shape[1])
    embed_stats = {key: embedder.stats[key] - before[key] for key in before}
    log(
        f"[{name}] embedded {embed_stats['encoded']}, from cache {embed_stats['cache_hits']},"
        f" encode {embed_stats['encode_seconds']:.1f} s"
    )

    index_root = Path(index_root)
    tmp = index_root / f".tmp-{name}"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    start = time.perf_counter()
    build_vector_index(nodes, dim, LlamaIndexEmbedding(embedder), tmp)
    vector_seconds = time.perf_counter() - start

    tokenizers = tokenizers or available_tokenizers()
    bm25_info: dict[str, Any] = {}
    for tokenizer in tokenizers:
        start = time.perf_counter()
        bm25 = BM25Index.build(tokenizer, ids, texts)
        bm25.save(tmp / f"bm25_{tokenizer}.json")
        bm25_info[tokenizer] = {
            "seconds": round(time.perf_counter() - start, 2),
            "average_tokens": round(bm25.average_tokens(), 1),
        }
        log(f"[{name}] BM25 {tokenizer}: {bm25_info[tokenizer]}")
    pyvi_ok, pyvi_reason = pyvi_available()

    slugs = Counter(c["slug"] for c in chunks)
    manifest: dict[str, Any] = {
        "name": name,
        "built_at": now_vn().isoformat(timespec="seconds"),
        "git": git or git_info(),
        "chunks": {
            "path": display_path(chunks_path),
            "file": Path(chunks_path).name,
            "sha256": file_sha256(chunks_path),
            "count": len(chunks),
            "limit": limit,
            "kinds": dict(Counter(c["kind"] for c in chunks)),
            "slugs": dict(slugs),
        },
        "embedding": {
            "model": embedder.model_name,
            "revision": embedder.revision(),
            "cache_key": embedder.cache_key,
            "max_seq_length": embedder.max_seq_length,
            "dimension": dim,
            "normalized": True,
            "device": embedder.device,
            "batch_size": embedder.batch_size,
            "texts": len(texts),
            "encoded": embed_stats["encoded"],
            "cache_hits": embed_stats["cache_hits"],
            "encode_seconds": round(embed_stats["encode_seconds"], 2),
            "model_loaded": embedder.loaded,
            "load_seconds": round(embedder.load_seconds, 2) if embedder.load_seconds else None,
        },
        "vector_store": {
            "type": "FaissVectorStore",
            "faiss_index": "IndexFlatIP",
            "ntotal": len(nodes),
            "seconds": round(vector_seconds, 2),
        },
        "bm25": {
            "params": {"k1": 1.5, "b": 0.75, "epsilon": 0.25},
            "tokenizers": bm25_info,
            "pyvi": {"available": pyvi_ok, "reason": pyvi_reason or None},
        },
        "superseded_slugs_at_build": (
            sorted(superseded_slugs(metadata, slugs)) if metadata is not None else None
        ),
        "device": device_report(embedder.device),
        "memory": memory_mb(),
        "versions": package_versions(),
        "files": {p.name: p.stat().st_size for p in sorted(tmp.iterdir()) if p.is_file()},
        "seconds_total": round(time.perf_counter() - started, 2),
    }
    with (tmp / "manifest.json").open("w", encoding="utf-8", newline="\n") as fh:
        json.dump(manifest, fh, ensure_ascii=False, indent=2)

    final = index_root / name
    if final.exists():
        shutil.rmtree(final)
    tmp.rename(final)
    log(f"[{name}] wrote {display_path(final)} ({sum(manifest['files'].values()) / 2**20:.1f} MB)")
    return manifest


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--chunks", type=Path, default=CHUNKS_PATH)
    parser.add_argument("--name", default="structured")
    parser.add_argument("--index-root", type=Path, default=INDEX_ROOT)
    parser.add_argument("--cache", type=Path, default=CACHE_PATH)
    parser.add_argument("--metadata", type=Path, default=METADATA_PATH)
    parser.add_argument("--device", default="auto", help="auto (cuda if available), cpu or cuda")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--limit", type=int, default=None, help="only the first N chunks")
    parser.add_argument(
        "--tokenizers", default=None, help="comma list (default: syllable, pyvi, noaccent)"
    )
    args = parser.parse_args(argv)

    cache = EmbeddingCache(args.cache)
    embedder = Embedder(device=args.device, batch_size=args.batch_size, cache=cache)
    tokenizers = args.tokenizers.split(",") if args.tokenizers else None
    manifest = build_index(
        args.chunks,
        args.name,
        embedder=embedder,
        index_root=args.index_root,
        tokenizers=tokenizers,
        limit=args.limit,
        metadata=load_metadata(args.metadata),
    )
    emb = manifest["embedding"]
    print(
        f"\n{manifest['chunks']['count']} chunks -> {display_path(args.index_root / args.name)}"
        f"\nembedding: {emb['encoded']} encoded, {emb['cache_hits']} from cache,"
        f" {emb['encode_seconds']} s on {emb['device']}, model loaded: {emb['model_loaded']}"
        f"\nBM25: {', '.join(manifest['bm25']['tokenizers'])}"
        f"\nmemory: {manifest['memory']}"
    )
    cache.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
