"""Deterministic stand-ins for the two models, for tests and the Kaggle job's --smoke run.

They need no download and no torch: FakeSentenceModel hashes accent-free syllables into a small
normalized vector; FakeCrossEncoder scores the share of query syllables found in the text.
"""

from __future__ import annotations

import hashlib
from typing import Any

import numpy as np

from retrieval.text_norm import noaccent_tokens, syllable_tokens


def _bucket(token: str, dim: int) -> int:
    return int(hashlib.md5(token.encode("utf-8")).hexdigest()[:8], 16) % dim


class FakeSentenceModel:
    """encode() like SentenceTransformer.encode: one normalized float32 row per text."""

    def __init__(self, dim: int = 64) -> None:
        self.dim = dim
        self.calls = 0
        self.texts_seen = 0
        self.max_seq_length = 512

    def get_sentence_embedding_dimension(self) -> int:
        return self.dim

    def encode(self, texts: list[str], **_: Any) -> np.ndarray:
        self.calls += 1
        self.texts_seen += len(texts)
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for token in noaccent_tokens(text):
                out[row, _bucket(token, self.dim)] += 1.0
            norm = float(np.linalg.norm(out[row]))
            if norm:
                out[row] /= norm
        return out


class FakeCrossEncoder:
    """predict() like CrossEncoder.predict: one score in [0, 1] per (query, text) pair. A
    processing_kwargs max_length keeps only that many words of the text, as truncation would."""

    def __init__(self) -> None:
        self.calls = 0
        self.pairs_seen = 0
        self.max_lengths: list[int | None] = []

    def predict(self, pairs: list[tuple[str, str]], **kwargs: Any) -> np.ndarray:
        self.calls += 1
        self.pairs_seen += len(pairs)
        max_length = ((kwargs.get("processing_kwargs") or {}).get("text") or {}).get("max_length")
        self.max_lengths.append(max_length)
        scores = []
        for query, text in pairs:
            if max_length is not None:
                text = " ".join(text.split()[:max_length])
            wanted = set(syllable_tokens(query))
            found = set(syllable_tokens(text))
            scores.append(len(wanted & found) / len(wanted) if wanted else 0.0)
        return np.asarray(scores, dtype=np.float32)
