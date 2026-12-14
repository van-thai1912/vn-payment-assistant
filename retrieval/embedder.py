"""Dense embeddings with BAAI/bge-m3 through sentence-transformers, plus an on-disk cache.

- EmbeddingCache: sqlite, one row per (model key, sha256 of the text), the vector as float32 bytes.
  The model key is "<model name>@<max_seq_length>". A rebuild re-embeds only changed chunks.
- Embedder: loads the model on first use (cuda when torch sees a GPU, else cpu), always returns
  normalized float32 vectors, and counts cache hits, encoded texts and encode time.
- LlamaIndexEmbedding: lets LlamaIndex embed through the Embedder, so it never falls back to its
  default (OpenAI) embedding model.

Queries are encoded with use_cache=False: the cache is for chunk texts.
"""

from __future__ import annotations

import hashlib
import sqlite3
import time
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np
from llama_index.core.base.embeddings.base import BaseEmbedding
from llama_index.core.bridge.pydantic import PrivateAttr

from retrieval.runtime import ROOT, hf_revision, pick_device, release_memory

DEFAULT_EMBED_MODEL = "BAAI/bge-m3"
DEFAULT_MAX_SEQ_LENGTH = 1024
CACHE_PATH = ROOT / "data" / "index" / "embedding_cache.sqlite"
_SQL_BATCH = 500  # stay under sqlite's limit on query parameters


def text_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class EmbeddingCache:
    """Vectors by (model key, sha256 of the text) in a sqlite file."""

    def __init__(self, path: Path = CACHE_PATH) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.path))
        self._conn.execute(
            "CREATE TABLE IF NOT EXISTS embeddings ("
            " model TEXT NOT NULL, sha256 TEXT NOT NULL, dim INTEGER NOT NULL,"
            " vector BLOB NOT NULL, PRIMARY KEY (model, sha256))"
        )
        self._conn.commit()

    def get_many(self, model: str, hashes: Iterable[str]) -> dict[str, np.ndarray]:
        wanted = list(dict.fromkeys(hashes))
        found: dict[str, np.ndarray] = {}
        for i in range(0, len(wanted), _SQL_BATCH):
            batch = wanted[i : i + _SQL_BATCH]
            marks = ",".join("?" * len(batch))
            query = (
                "SELECT sha256, dim, vector FROM embeddings"
                f" WHERE model = ? AND sha256 IN ({marks})"
            )
            rows = self._conn.execute(query, [model, *batch])
            for sha, dim, blob in rows:
                vector = np.frombuffer(blob, dtype=np.float32)
                if vector.shape[0] == dim:
                    found[sha] = vector.copy()
        return found

    def put_many(self, model: str, items: Iterable[tuple[str, np.ndarray]]) -> None:
        rows = [
            (model, sha, int(vec.shape[0]), np.asarray(vec, dtype=np.float32).tobytes())
            for sha, vec in items
        ]
        self._conn.executemany("INSERT OR REPLACE INTO embeddings VALUES (?, ?, ?, ?)", rows)
        self._conn.commit()

    def count(self, model: str | None = None) -> int:
        if model is None:
            return self._conn.execute("SELECT COUNT(*) FROM embeddings").fetchone()[0]
        query = "SELECT COUNT(*) FROM embeddings WHERE model = ?"
        return self._conn.execute(query, [model]).fetchone()[0]

    def models(self) -> dict[str, int]:
        rows = self._conn.execute("SELECT model, COUNT(*) FROM embeddings GROUP BY model")
        return dict(rows.fetchall())

    def merge_from(self, other: Path) -> int:
        """Copy the rows of another cache file that this one lacks; returns how many were added."""
        before = self.count()
        self._conn.execute("ATTACH DATABASE ? AS other", [str(other)])
        try:
            self._conn.execute("INSERT OR IGNORE INTO embeddings SELECT * FROM other.embeddings")
            self._conn.commit()
        finally:
            self._conn.execute("DETACH DATABASE other")
        return self.count() - before

    def close(self) -> None:
        self._conn.close()


class Embedder:
    """bge-m3 through sentence-transformers, loaded on first use. `model` injects a stand-in
    with the same encode() signature (tests, smoke runs)."""

    def __init__(
        self,
        model_name: str = DEFAULT_EMBED_MODEL,
        max_seq_length: int = DEFAULT_MAX_SEQ_LENGTH,
        device: str | None = None,
        batch_size: int | None = None,
        cache: EmbeddingCache | None = None,
        model: Any = None,
    ) -> None:
        self.model_name = model_name
        self.max_seq_length = max_seq_length
        self.device = pick_device(device) if model is None else (device or "cpu")
        self.batch_size = batch_size or (32 if self.device == "cuda" else 8)
        self.cache = cache
        self._model = model
        self._tokenizer: Any = None
        self.load_seconds: float | None = None
        self.stats = {"cache_hits": 0, "encoded": 0, "encode_seconds": 0.0}

    @property
    def cache_key(self) -> str:
        return f"{self.model_name}@{self.max_seq_length}"

    @property
    def loaded(self) -> bool:
        return self._model is not None

    def load(self) -> Any:
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            start = time.perf_counter()
            model = SentenceTransformer(self.model_name, device=self.device)
            model.max_seq_length = self.max_seq_length
            self._model = model
            self.load_seconds = time.perf_counter() - start
        return self._model

    def unload(self) -> None:
        self._model = None
        release_memory()

    def revision(self) -> str | None:
        """The Hugging Face commit of the model in the local cache, when known."""
        return hf_revision(self.model_name)

    def tokenizer(self) -> Any:
        """The model's tokenizer: the loaded model's, or the tokenizer alone (no weights) from the
        local Hugging Face cache, without going to the network."""
        loaded = getattr(self._model, "tokenizer", None) if self._model is not None else None
        if loaded is not None:
            return loaded
        if self._tokenizer is None:
            from transformers import AutoTokenizer

            self._tokenizer = AutoTokenizer.from_pretrained(
                self.model_name, revision=self.revision(), local_files_only=True
            )
        return self._tokenizer

    def dimension(self) -> int:
        model = self.load()
        getter = getattr(model, "get_sentence_embedding_dimension", None)
        if getter is None:
            getter = model.get_embedding_dimension
        return int(getter())

    def _encode(self, texts: list[str]) -> np.ndarray:
        model = self.load()
        start = time.perf_counter()
        vectors = model.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=len(texts) > 64,
        )
        self.stats["encode_seconds"] += time.perf_counter() - start
        self.stats["encoded"] += len(texts)
        return np.asarray(vectors, dtype=np.float32)

    def encode(self, texts: Iterable[str], use_cache: bool = True) -> np.ndarray:
        """Normalized float32 vectors, one row per text; cached rows are not re-encoded."""
        texts = list(texts)
        if not texts:
            raise ValueError("no texts to encode")
        rows: list[np.ndarray | None] = [None] * len(texts)
        hashes = [text_sha256(t) for t in texts]
        missing = list(range(len(texts)))
        if use_cache and self.cache is not None:
            found = self.cache.get_many(self.cache_key, hashes)
            missing = [i for i, sha in enumerate(hashes) if sha not in found]
            for i, sha in enumerate(hashes):
                if sha in found:
                    rows[i] = found[sha]
            self.stats["cache_hits"] += len(texts) - len(missing)
        if missing:
            unique: dict[str, list[int]] = {}
            for i in missing:
                unique.setdefault(texts[i], []).append(i)
            vectors = self._encode(list(unique))
            for positions, vector in zip(unique.values(), vectors, strict=True):
                for i in positions:
                    rows[i] = vector
            if use_cache and self.cache is not None:
                items = zip((text_sha256(t) for t in unique), vectors, strict=True)
                self.cache.put_many(self.cache_key, items)
        return np.vstack(rows).astype(np.float32)


class LlamaIndexEmbedding(BaseEmbedding):
    """LlamaIndex embedding model backed by an Embedder (and its cache)."""

    _embedder: Embedder = PrivateAttr()

    def __init__(self, embedder: Embedder, **kwargs: Any) -> None:
        super().__init__(
            model_name=embedder.model_name, embed_batch_size=embedder.batch_size, **kwargs
        )
        self._embedder = embedder

    @classmethod
    def class_name(cls) -> str:
        return "CachedSentenceTransformerEmbedding"

    def _get_query_embedding(self, query: str) -> list[float]:
        return self._embedder.encode([query], use_cache=False)[0].tolist()

    async def _aget_query_embedding(self, query: str) -> list[float]:
        return self._get_query_embedding(query)

    def _get_text_embedding(self, text: str) -> list[float]:
        return self._embedder.encode([text])[0].tolist()

    def _get_text_embeddings(self, texts: list[str]) -> list[list[float]]:
        return self._embedder.encode(texts).tolist()
