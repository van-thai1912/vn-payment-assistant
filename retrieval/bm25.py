"""BM25 (rank-bm25 BM25Okapi) over tokenized chunk texts.

The index is stored as its token lists (bm25_{tokenizer}.json, readable, no pickle) and BM25Okapi
is rebuilt on load, which takes well under a second for this corpus.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

from retrieval.text_norm import tokenize

K1 = 1.5
B = 0.75
EPSILON = 0.25


class BM25Index:
    def __init__(
        self,
        tokenizer: str,
        chunk_ids: list[str],
        tokens: list[list[str]],
        k1: float = K1,
        b: float = B,
        epsilon: float = EPSILON,
    ) -> None:
        if len(chunk_ids) != len(tokens):
            raise ValueError("chunk_ids and tokens differ in length")
        self.tokenizer = tokenizer
        self.chunk_ids = chunk_ids
        self.tokens = tokens
        self.params = {"k1": k1, "b": b, "epsilon": epsilon}
        self._bm25 = BM25Okapi(tokens, k1=k1, b=b, epsilon=epsilon)

    @classmethod
    def build(cls, tokenizer: str, chunk_ids: list[str], texts: Sequence[str]) -> BM25Index:
        return cls(tokenizer, list(chunk_ids), [tokenize(tokenizer, t) for t in texts])

    def save(self, path: Path) -> None:
        payload = {"tokenizer": self.tokenizer, **self.params, "chunk_ids": self.chunk_ids}
        payload["tokens"] = self.tokens
        with Path(path).open("w", encoding="utf-8", newline="\n") as fh:
            json.dump(payload, fh, ensure_ascii=False)

    @classmethod
    def load(cls, path: Path) -> BM25Index:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            data["tokenizer"],
            data["chunk_ids"],
            data["tokens"],
            k1=data["k1"],
            b=data["b"],
            epsilon=data["epsilon"],
        )

    def average_tokens(self) -> float:
        return float(np.mean([len(t) for t in self.tokens])) if self.tokens else 0.0

    def scores(self, query_tokens: list[str]) -> np.ndarray:
        return np.asarray(self._bm25.get_scores(query_tokens), dtype=np.float64)

    def search(
        self, query_tokens: list[str], allowed: np.ndarray | None, n: int
    ) -> list[tuple[str, float]]:
        """The n best (chunk_id, score) pairs with a score above 0, among the allowed rows."""
        scores = self.scores(query_tokens)
        if allowed is not None:
            scores = np.where(allowed, scores, 0.0)
        order = np.argsort(-scores, kind="stable")[:n]
        return [(self.chunk_ids[i], float(scores[i])) for i in order if scores[i] > 0]
