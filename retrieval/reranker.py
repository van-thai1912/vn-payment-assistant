"""Cross-encoder reranking with BAAI/bge-reranker-v2-m3 through sentence-transformers.

The model loads on first use. Pairs are sorted by length before batching (less padding) and the
scores are put back in input order. Scores are the model's sigmoid outputs, in [0, 1].

score(..., max_length=L) truncates each pair to L tokens for that call only (sentence-transformers
`processing_kwargs`), so one loaded model serves several token budgets.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from retrieval.runtime import hf_revision, pick_device, release_memory

DEFAULT_RERANK_MODEL = "BAAI/bge-reranker-v2-m3"
DEFAULT_MAX_LENGTH = 1024  # the longest chunk is about 750 tokens


class Reranker:
    """`model` injects a stand-in with the CrossEncoder predict() signature (tests, smoke runs)."""

    def __init__(
        self,
        model_name: str = DEFAULT_RERANK_MODEL,
        max_length: int = DEFAULT_MAX_LENGTH,
        device: str | None = None,
        batch_size: int | None = None,
        model: Any = None,
    ) -> None:
        self.model_name = model_name
        self.max_length = max_length
        self.device = pick_device(device) if model is None else (device or "cpu")
        self.batch_size = batch_size or (32 if self.device == "cuda" else 8)
        self._model = model
        self.load_seconds: float | None = None
        self.stats = {"calls": 0, "pairs": 0, "seconds": 0.0}

    @property
    def loaded(self) -> bool:
        return self._model is not None

    def load(self) -> Any:
        if self._model is None:
            from sentence_transformers import CrossEncoder

            start = time.perf_counter()
            self._model = CrossEncoder(
                self.model_name, max_length=self.max_length, device=self.device
            )
            self.load_seconds = time.perf_counter() - start
        return self._model

    def unload(self) -> None:
        self._model = None
        release_memory()

    def revision(self) -> str | None:
        """The Hugging Face commit of the model in the local cache, when known."""
        return hf_revision(self.model_name)

    def score(self, query: str, texts: list[str], max_length: int | None = None) -> np.ndarray:
        """One score per text, in the order given. `max_length` (tokens per pair) overrides the
        model's own limit for this call only."""
        if not texts:
            return np.zeros(0, dtype=np.float32)
        model = self.load()
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        pairs = [(query, texts[i]) for i in order]
        extra = {}
        if max_length is not None:
            text_kwargs = {"max_length": max_length, "truncation": "longest_first"}
            extra["processing_kwargs"] = {"text": text_kwargs}
        start = time.perf_counter()
        sorted_scores = model.predict(
            pairs, batch_size=self.batch_size, show_progress_bar=False, **extra
        )
        self.stats["seconds"] += time.perf_counter() - start
        self.stats["calls"] += 1
        self.stats["pairs"] += len(pairs)
        scores = np.empty(len(texts), dtype=np.float32)
        scores[np.array(order)] = np.asarray(sorted_scores, dtype=np.float32).reshape(-1)
        return scores
