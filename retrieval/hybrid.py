"""Hybrid retrieval over one index: dense + BM25, reciprocal rank fusion, cross-encoder rerank.

Stages (each can be switched off for ablations):
1. dense: the bge-m3 query vector against every FAISS vector, then the mode filter, then the top
   `candidates` (with ~600 chunks, scoring everything and filtering afterwards is cheap);
2. BM25: the chosen tokenizer's index, or the accent-free index when `accent_insensitive` is on
   and the query has no Vietnamese diacritics; mode filter; top `candidates` with a score above 0;
3. fusion: reciprocal rank fusion of the two lists (k = 60) when both stages ran;
4. rerank: the cross-encoder scores the fused candidates (all of them, or only the first
   `rerank_top`, at the reranker's own max_length or `rerank_max_length` tokens); the rest keep
   their fused order below the reranked ones; the top k are returned.

Modes: "all" searches everything. "current" leaves out documents that are superseded inside the
corpus (superseded_slugs), derived from data/metadata.yaml. Note chunks stay in both modes.

HybridRetriever is a LlamaIndex BaseRetriever: retrieve() returns NodeWithScore, so a query
engine can use it. Each returned node carries its per-stage ranks and scores in
metadata["retrieval"] (kept out of the embedding and LLM text), and retriever.last_trace keeps the
time spent in each stage.
"""

from __future__ import annotations

import json
import time
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from llama_index.core.base.base_retriever import BaseRetriever
from llama_index.core.callbacks import CallbackManager
from llama_index.core.embeddings import MockEmbedding
from llama_index.core.schema import MetadataMode, NodeWithScore, QueryBundle, TextNode
from llama_index.core.vector_stores.types import VectorStoreQuery

from ingestion.metadata import corpus_holds_text, load_metadata
from retrieval.bm25 import BM25Index
from retrieval.embedder import Embedder, LlamaIndexEmbedding
from retrieval.reranker import Reranker
from retrieval.runtime import ROOT
from retrieval.stores.faiss_store import load_vector_index
from retrieval.text_norm import has_diacritics, nfc, tokenize

INDEX_ROOT = ROOT / "data" / "index"
MODES = ("current", "all")
BM25_TOKENIZERS = ("syllable", "pyvi")
NOACCENT = "noaccent"
RRF_K = 60
CANDIDATES = 30
DEBUG_KEY = "retrieval"


# --- modes ------------------------------------------------------------------------------------


def superseded_slugs(metadata: list[dict[str, Any]], corpus_slugs: Iterable[str]) -> set[str]:
    """Corpus documents whose text the corpus already holds through a consolidated text (VBHN):
    the original it consolidates, and the amending documents it lists in `consolidates`."""
    corpus = set(corpus_slugs)
    return {
        d["slug"]
        for d in metadata
        if d["slug"] in corpus and corpus_holds_text(d, metadata, corpus)
    }


def is_note(meta: dict[str, Any]) -> bool:
    return meta.get("kind") == "note" or meta.get("source") == "note"


def in_mode(meta: dict[str, Any], mode: str, superseded: set[str]) -> bool:
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, not {mode!r}")
    if mode == "all" or is_note(meta):
        return True
    return meta.get("slug") not in superseded


# --- fusion -----------------------------------------------------------------------------------


def rrf_fuse(rankings: dict[str, list[str]], k: int = RRF_K) -> list[tuple[str, float]]:
    """Reciprocal rank fusion: score(d) = sum over lists of 1 / (k + rank of d), ranks from 1.
    Best first; ties go to the better single-list rank, then to the chunk id."""
    scores: dict[str, float] = {}
    best: dict[str, int] = {}
    for ids in rankings.values():
        for rank, chunk_id in enumerate(ids, start=1):
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (k + rank)
            best[chunk_id] = min(best.get(chunk_id, rank), rank)
    return sorted(scores.items(), key=lambda item: (-item[1], best[item[0]], item[0]))


# --- index ------------------------------------------------------------------------------------


class RetrievalIndex:
    """One persisted index (data/index/{name}/): the LlamaIndex vector index on FAISS, its nodes,
    the BM25 indexes, and the chunk ids allowed in each mode."""

    def __init__(
        self,
        name: str,
        path: Path,
        manifest: dict[str, Any],
        vector_index: Any,
        bm25: dict[str, BM25Index],
        metadata: list[dict[str, Any]],
    ) -> None:
        self.name = name
        self.path = path
        self.manifest = manifest
        self.vector_index = vector_index
        nodes_dict = vector_index.index_struct.nodes_dict
        self.position_ids: list[str] = [""] * len(nodes_dict)
        for position, node_id in nodes_dict.items():
            self.position_ids[int(position)] = node_id
        docs = vector_index.docstore.docs
        self.nodes: dict[str, TextNode] = {node_id: docs[node_id] for node_id in self.position_ids}
        self.bm25 = bm25
        slugs = {node.metadata.get("slug") for node in self.nodes.values()}
        self.superseded = superseded_slugs(metadata, slugs)
        self.allowed = {
            mode: {
                node_id
                for node_id, node in self.nodes.items()
                if in_mode(node.metadata, mode, self.superseded)
            }
            for mode in MODES
        }
        self._masks: dict[tuple[str, str], np.ndarray] = {}

    @classmethod
    def load(
        cls,
        name: str = "structured",
        index_root: Path = INDEX_ROOT,
        metadata: list[dict[str, Any]] | None = None,
        embedder: Embedder | None = None,
    ) -> RetrievalIndex:
        path = Path(index_root) / name
        manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
        if embedder is not None:
            embed_model: Any = LlamaIndexEmbedding(embedder)
        else:  # LlamaIndex wants an embedding model; queries bring their own vectors
            embed_model = MockEmbedding(embed_dim=manifest["embedding"]["dimension"])
        vector_index = load_vector_index(path, embed_model)
        bm25 = {
            p.stem.removeprefix("bm25_"): BM25Index.load(p)
            for p in sorted(path.glob("bm25_*.json"))
        }
        return cls(
            name,
            path,
            manifest,
            vector_index,
            bm25,
            metadata if metadata is not None else load_metadata(),
        )

    @property
    def size(self) -> int:
        return len(self.position_ids)

    def mask(self, bm25_name: str, mode: str) -> np.ndarray:
        """Allowed rows of a BM25 index in a mode, aligned with its chunk ids."""
        key = (bm25_name, mode)
        if key not in self._masks:
            allowed = self.allowed[mode]
            ids = self.bm25[bm25_name].chunk_ids
            self._masks[key] = np.fromiter((cid in allowed for cid in ids), dtype=bool)
        return self._masks[key]


# --- retriever --------------------------------------------------------------------------------


@dataclass
class RetrievalTrace:
    """What each stage produced for one query, and the time it took (ms)."""

    query: str
    mode: str
    has_diacritics: bool
    bm25_index: str | None = None
    timings_ms: dict[str, float] = field(default_factory=dict)
    dense: list[tuple[str, float]] = field(default_factory=list)
    bm25: list[tuple[str, float]] = field(default_factory=list)
    fused: list[tuple[str, float]] = field(default_factory=list)
    fused_by: str = "rrf"
    reranked: list[tuple[str, float]] = field(default_factory=list)
    rerank_pairs: int = 0
    ordered: list[tuple[str, float]] = field(default_factory=list)  # every candidate, final order
    results: list[tuple[str, float]] = field(default_factory=list)

    @property
    def total_ms(self) -> float:
        return sum(self.timings_ms.values())


def _ms(start: float) -> float:
    return (time.perf_counter() - start) * 1000.0


def _ranks(hits: list[tuple[str, float]]) -> dict[str, tuple[int, float]]:
    return {chunk_id: (rank, score) for rank, (chunk_id, score) in enumerate(hits, start=1)}


class HybridRetriever(BaseRetriever):
    def __init__(
        self,
        index: RetrievalIndex,
        embedder: Embedder | None = None,
        reranker: Reranker | None = None,
        *,
        mode: str = "current",
        k: int = 5,
        use_dense: bool = True,
        use_bm25: bool = True,
        bm25_tokenizer: str = "syllable",
        accent_insensitive: bool = True,
        use_reranker: bool = True,
        candidates: int = CANDIDATES,
        rrf_k: int = RRF_K,
        rerank_top: int | None = None,
        rerank_max_length: int | None = None,
        callback_manager: CallbackManager | None = None,
    ) -> None:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, not {mode!r}")
        if not (use_dense or use_bm25):
            raise ValueError("switch on the dense stage, the BM25 stage or both")
        if use_bm25 and bm25_tokenizer not in index.bm25:
            raise ValueError(f"index {index.name!r} has no {bm25_tokenizer!r} BM25 index")
        if use_bm25 and accent_insensitive and NOACCENT not in index.bm25:
            raise ValueError(f"index {index.name!r} has no {NOACCENT!r} BM25 index")
        if use_reranker and reranker is None:
            raise ValueError("use_reranker needs a reranker")
        if rerank_top is not None and rerank_top < 1:
            raise ValueError("rerank_top must be at least 1")
        super().__init__(callback_manager=callback_manager)
        self.index = index
        self.embedder = embedder
        self.reranker = reranker
        self.mode = mode
        self.k = k
        self.use_dense = use_dense
        self.use_bm25 = use_bm25
        self.bm25_tokenizer = bm25_tokenizer
        self.accent_insensitive = accent_insensitive
        self.use_reranker = use_reranker
        self.candidates = candidates
        self.rrf_k = rrf_k
        self.rerank_top = rerank_top
        self.rerank_max_length = rerank_max_length
        self.last_trace: RetrievalTrace | None = None

    def settings(self) -> dict[str, Any]:
        return {
            "index": self.index.name,
            "mode": self.mode,
            "k": self.k,
            "use_dense": self.use_dense,
            "use_bm25": self.use_bm25,
            "bm25_tokenizer": self.bm25_tokenizer,
            "accent_insensitive": self.accent_insensitive,
            "use_reranker": self.use_reranker,
            "candidates": self.candidates,
            "rrf_k": self.rrf_k,
            "rerank_top": self.rerank_top,
            "rerank_max_length": self.rerank_max_length,
        }

    def _bm25_name(self, query: str) -> str:
        if self.accent_insensitive and not has_diacritics(query):
            return NOACCENT
        return self.bm25_tokenizer

    def _dense(self, vector: np.ndarray) -> list[tuple[str, float]]:
        query = VectorStoreQuery(
            query_embedding=[float(x) for x in vector], similarity_top_k=self.index.size
        )
        result = self.index.vector_index.vector_store.query(query)
        allowed = self.index.allowed[self.mode]
        hits: list[tuple[str, float]] = []
        for position, score in zip(result.ids or [], result.similarities or [], strict=True):
            node_id = self.index.position_ids[int(position)]
            if node_id in allowed:
                hits.append((node_id, float(score)))
                if len(hits) == self.candidates:
                    break
        return hits

    def candidates_for(self, query_bundle: QueryBundle) -> RetrievalTrace:
        """Dense, BM25 and fusion: everything before the reranker."""
        query = nfc(query_bundle.query_str)
        trace = RetrievalTrace(query=query, mode=self.mode, has_diacritics=has_diacritics(query))
        if self.use_dense:
            vector = query_bundle.embedding
            if vector is None:
                if self.embedder is None:
                    raise ValueError("the dense stage needs an embedder or a query embedding")
                start = time.perf_counter()
                vector = self.embedder.encode([query], use_cache=False)[0]
                trace.timings_ms["embed"] = _ms(start)
            start = time.perf_counter()
            trace.dense = self._dense(np.asarray(vector, dtype=np.float32))
            trace.timings_ms["dense"] = _ms(start)
        if self.use_bm25:
            start = time.perf_counter()
            name = self._bm25_name(query)
            bm25 = self.index.bm25[name]
            allowed = self.index.mask(name, self.mode)
            trace.bm25 = bm25.search(tokenize(name, query), allowed, self.candidates)
            trace.bm25_index = name
            trace.timings_ms["bm25"] = _ms(start)
        start = time.perf_counter()
        if self.use_dense and self.use_bm25:
            lists = {"dense": [c for c, _ in trace.dense], "bm25": [c for c, _ in trace.bm25]}
            trace.fused = rrf_fuse(lists, k=self.rrf_k)
            trace.fused_by = "rrf"
        else:
            trace.fused = list(trace.dense if self.use_dense else trace.bm25)
            trace.fused_by = "dense" if self.use_dense else "bm25"
        trace.timings_ms["fusion"] = _ms(start)
        return trace

    def finish(self, trace: RetrievalTrace) -> list[NodeWithScore]:
        """Rerank the fused candidates (when switched on) and return the top k. With rerank_top,
        only the first N fused candidates are reranked; the others follow in fused order, with
        their fusion scores."""
        ordered = trace.fused
        if self.use_reranker and trace.fused:
            assert self.reranker is not None
            head = trace.fused[: self.rerank_top] if self.rerank_top else trace.fused
            ids = [chunk_id for chunk_id, _ in head]
            texts = [self.index.nodes[c].get_content(metadata_mode=MetadataMode.NONE) for c in ids]
            start = time.perf_counter()
            scores = self.reranker.score(trace.query, texts, max_length=self.rerank_max_length)
            trace.timings_ms["rerank"] = _ms(start)
            trace.rerank_pairs = len(ids)
            fused_rank = {chunk_id: rank for rank, chunk_id in enumerate(ids)}
            pairs = zip(ids, (float(s) for s in scores), strict=True)
            trace.reranked = sorted(pairs, key=lambda item: (-item[1], fused_rank[item[0]]))
            ordered = [*trace.reranked, *trace.fused[len(ids) :]]
        trace.ordered = ordered
        trace.results = ordered[: self.k]
        self.last_trace = trace
        stage_ranks = {
            "dense": _ranks(trace.dense),
            "bm25": _ranks(trace.bm25),
            "rrf": _ranks(trace.fused) if trace.fused_by == "rrf" else {},
            "rerank": _ranks(trace.reranked),
        }
        return [
            self._node(chunk_id, score, rank, trace, stage_ranks)
            for rank, (chunk_id, score) in enumerate(trace.results, start=1)
        ]

    def _node(
        self,
        chunk_id: str,
        score: float,
        rank: int,
        trace: RetrievalTrace,
        stage_ranks: dict[str, dict[str, tuple[int, float]]],
    ) -> NodeWithScore:
        node = self.index.nodes[chunk_id].model_copy(deep=True)
        info: dict[str, Any] = {"final_rank": rank, "final_score": score}
        for stage, ranks in stage_ranks.items():
            stage_rank, stage_score = ranks.get(chunk_id, (None, None))
            info[f"{stage}_rank"] = stage_rank
            info[f"{stage}_score"] = stage_score
        info["bm25_index"] = trace.bm25_index
        node.metadata[DEBUG_KEY] = info
        for keys in (node.excluded_embed_metadata_keys, node.excluded_llm_metadata_keys):
            if DEBUG_KEY not in keys:
                keys.append(DEBUG_KEY)
        return NodeWithScore(node=node, score=score)

    def _retrieve(self, query_bundle: QueryBundle) -> list[NodeWithScore]:
        return self.finish(self.candidates_for(query_bundle))
