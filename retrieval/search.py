"""Search an index from the command line and time each stage.

Usage:
    uv run python -m retrieval.search "câu hỏi" --mode current --k 5
    uv run python -m retrieval.search "q1" "q2" "q3" --report       # eval/reports/search_*.json
    uv run python -m retrieval.search "q1" --no-rerank --bm25-tokenizer pyvi --index fixed
    uv run python -m retrieval.search --download-only               # fetch both models only
    uv run python -m retrieval.search "q1" "q2" --staged --report   # one model at a time
    uv run python -m retrieval.search "q1" --rerank-top 10 --rerank-max-length 512

Live mode, the default, loads bge-m3 and the reranker up front and keeps both in memory, as a
server would.

--staged only exists for measuring, on machines that cannot hold both models:
1. bge-m3 alone runs embed, dense, BM25 and fusion for every query;
2. bge-m3 is unloaded;
3. the reranker alone reranks the same candidates.

Its timings are labelled "staged measurement". Model load times are reported apart from query
latency. Memory is read after each step.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

from llama_index.core.schema import NodeWithScore, QueryBundle

from ingestion.metadata import METADATA_PATH, load_metadata
from retrieval.embedder import Embedder
from retrieval.hybrid import (
    BM25_TOKENIZERS,
    CANDIDATES,
    DEBUG_KEY,
    INDEX_ROOT,
    MODES,
    HybridRetriever,
    RetrievalIndex,
    RetrievalTrace,
)
from retrieval.reranker import Reranker
from retrieval.runtime import ROOT, device_report, git_info, memory_mb, now_vn, package_versions

REPORTS_DIR = ROOT / "eval" / "reports"
STAGE_ORDER = ("embed", "dense", "bm25", "fusion", "rerank")


class Steps:
    """Memory readings after each named step."""

    def __init__(self) -> None:
        self.rows: list[dict[str, Any]] = []

    def mark(self, step: str) -> None:
        row = {"step": step, **memory_mb()}
        self.rows.append(row)
        print(f"  [memory] {step}: rss {row['rss_mb']} MB, peak {row['peak_mb']} MB", flush=True)


def _fmt(value: float | None, digits: int = 4) -> str:
    return "-" if value is None else f"{value:.{digits}f}"


def stage_line(trace: RetrievalTrace) -> str:
    parts = []
    for stage in STAGE_ORDER:
        if stage in trace.timings_ms:
            text = f"{stage} {trace.timings_ms[stage]:,.0f} ms"
            if stage == "rerank":
                text += f" ({trace.rerank_pairs} pairs)"
            parts.append(text)
    return " | ".join(parts) + f" | total {trace.total_ms:,.0f} ms"


def print_results(query: str, nodes: list[NodeWithScore], trace: RetrievalTrace) -> None:
    print(f"\n=== {query}")
    print(
        f"mode {trace.mode} | diacritics {'yes' if trace.has_diacritics else 'no'} |"
        f" BM25 index {trace.bm25_index or '-'} | candidates {len(trace.fused)}"
    )
    for n in nodes:
        info = n.node.metadata[DEBUG_KEY]
        print(
            f"{info['final_rank']:>2}. {n.node.node_id:<44} score {_fmt(n.score)}"
            f" | rerank {_fmt(info['rerank_score'])} | rrf {_fmt(info['rrf_score'])}"
            f" | dense #{info['dense_rank'] or '-'} {_fmt(info['dense_score'])}"
            f" | bm25 #{info['bm25_rank'] or '-'} {_fmt(info['bm25_score'], 2)}"
        )
        lines = n.node.text.split("\n")
        if n.node.metadata.get("kind") == "fixed":
            crumb, body = f"{n.node.metadata['doc_id']} (fixed window)", n.node.text
        else:
            crumb, body = lines[0], " ".join(lines[1:])
        print(f"    {crumb}")
        print(f"    {body.replace(chr(10), ' ')[:200]}")
    print(f"    time: {stage_line(trace)}")


def run_live(
    retriever: HybridRetriever, queries: list[str], steps: Steps
) -> list[tuple[str, list[NodeWithScore], RetrievalTrace]]:
    if retriever.use_dense and retriever.embedder is not None:
        retriever.embedder.load()
        steps.mark("bge-m3 loaded")
    if retriever.use_reranker and retriever.reranker is not None:
        retriever.reranker.load()
        steps.mark("reranker loaded (both models in memory)")
    out = []
    for i, query in enumerate(queries, start=1):
        nodes = retriever.retrieve(query)
        assert retriever.last_trace is not None
        out.append((query, nodes, retriever.last_trace))
        steps.mark(f"after query {i}")
    return out


def run_staged(
    retriever: HybridRetriever, queries: list[str], steps: Steps
) -> list[tuple[str, list[NodeWithScore], RetrievalTrace]]:
    if retriever.use_dense and retriever.embedder is not None:
        retriever.embedder.load()
        steps.mark("bge-m3 loaded (alone)")
    traces = [retriever.candidates_for(QueryBundle(query_str=q)) for q in queries]
    steps.mark("embed, dense, BM25 and fusion done for every query")
    if retriever.embedder is not None and retriever.embedder.loaded:
        retriever.embedder.unload()
        steps.mark("bge-m3 unloaded")
    if retriever.use_reranker and retriever.reranker is not None:
        retriever.reranker.load()
        steps.mark("reranker loaded (alone)")
    out = []
    for i, (query, trace) in enumerate(zip(queries, traces, strict=True), start=1):
        out.append((query, retriever.finish(trace), trace))
        steps.mark(f"after rerank {i}")
    return out


def system_memory_mb() -> dict[str, float | None]:
    """Total and available physical memory of the machine, in MB."""
    try:
        import psutil
    except ImportError:
        return {"total": None, "available": None}
    memory = psutil.virtual_memory()
    return {"total": round(memory.total / 2**20), "available": round(memory.available / 2**20)}


def download_models(device: str) -> None:
    """Fetch and load each model once, one at a time, then let it go."""
    for model in (Embedder(device=device), Reranker(device=device)):
        model.load()
        print(
            f"{model.model_name}: loaded in {model.load_seconds:.1f} s on {model.device},"
            f" revision {model.revision()}, memory {memory_mb()}"
        )
        model.unload()


def write_search_report(payload: dict[str, Any], reports_dir: Path) -> Path:
    reports_dir.mkdir(parents=True, exist_ok=True)
    moment = now_vn().strftime("%Y%m%d-%H%M%S")
    path = reports_dir / f"search_{payload['measurement']}_{moment}.json"
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("queries", nargs="*")
    parser.add_argument("--mode", choices=MODES, default="current")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--index", default="structured")
    parser.add_argument("--index-root", type=Path, default=INDEX_ROOT)
    parser.add_argument("--metadata", type=Path, default=METADATA_PATH)
    parser.add_argument("--no-dense", action="store_true")
    parser.add_argument("--no-bm25", action="store_true")
    parser.add_argument("--no-rerank", action="store_true")
    parser.add_argument("--no-accent-insensitive", action="store_true")
    parser.add_argument("--bm25-tokenizer", choices=BM25_TOKENIZERS, default="syllable")
    parser.add_argument("--candidates", type=int, default=CANDIDATES)
    parser.add_argument("--rerank-top", type=int, default=None, help="rerank only the first N")
    parser.add_argument(
        "--rerank-max-length", type=int, default=None, help="reranker tokens per pair"
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument("--staged", action="store_true", help="one model at a time (measuring)")
    parser.add_argument("--report", action="store_true", help="write eval/reports/search_*.json")
    parser.add_argument("--reports-dir", type=Path, default=REPORTS_DIR)
    parser.add_argument("--download-only", action="store_true")
    args = parser.parse_args(argv)

    if args.download_only:
        download_models(args.device)
        return 0
    if not args.queries:
        parser.error("give at least one query")

    measurement = "staged" if args.staged else "live"
    steps = Steps()
    system_memory = system_memory_mb()
    print(f"system memory at start (MB): {system_memory}")
    steps.mark("start")
    start = time.perf_counter()
    embedder = None if args.no_dense else Embedder(device=args.device)
    reranker = None if args.no_rerank else Reranker(device=args.device)
    index = RetrievalIndex.load(args.index, args.index_root, load_metadata(args.metadata), embedder)
    index_seconds = time.perf_counter() - start
    steps.mark("index loaded")
    built_with = index.manifest["embedding"].get("revision")
    if embedder is not None and built_with and embedder.revision() not in (None, built_with):
        print(
            f"WARNING: index built with bge-m3 {built_with}, local cache has {embedder.revision()}"
        )
    retriever = HybridRetriever(
        index,
        embedder,
        reranker,
        mode=args.mode,
        k=args.k,
        use_dense=not args.no_dense,
        use_bm25=not args.no_bm25,
        bm25_tokenizer=args.bm25_tokenizer,
        accent_insensitive=not args.no_accent_insensitive,
        use_reranker=not args.no_rerank,
        candidates=args.candidates,
        rerank_top=args.rerank_top,
        rerank_max_length=args.rerank_max_length,
    )
    print(f"{measurement} measurement on {embedder.device if embedder else 'cpu'}")

    status, results = "ok", []
    try:
        runner = run_staged if args.staged else run_live
        results = runner(retriever, args.queries, steps)
    except (MemoryError, RuntimeError, OSError) as exc:
        status = f"failed: {type(exc).__name__}: {exc}"
        print(f"\n{status}")
        if not args.staged:
            print("Both models could not be used together here; --staged measures them apart.")
    for query, nodes, trace in results:
        print_results(query, nodes, trace)

    load_seconds = {
        "index": round(index_seconds, 2),
        "embedder": round(embedder.load_seconds, 2) if embedder and embedder.load_seconds else None,
        "reranker": round(reranker.load_seconds, 2) if reranker and reranker.load_seconds else None,
    }
    print(f"\nload times (s): {load_seconds}")
    print(f"peak memory: {max((r['peak_mb'] or 0) for r in steps.rows)} MB")
    if args.report:
        payload = {
            "experiment": "search_latency",
            "measurement": measurement,
            "status": status,
            "timestamp": now_vn().isoformat(timespec="seconds"),
            "git": git_info(),
            "device": device_report(embedder.device if embedder else "cpu"),
            "versions": package_versions(),
            "settings": {
                **retriever.settings(),
                "embedding_model": embedder.model_name if embedder else None,
                "reranker_model": reranker.model_name if reranker else None,
                "reranker_max_length": (
                    (args.rerank_max_length or reranker.max_length) if reranker else None
                ),
                "batch_sizes": {
                    "embedder": embedder.batch_size if embedder else None,
                    "reranker": reranker.batch_size if reranker else None,
                },
            },
            "index": {
                "name": index.name,
                "built_at": index.manifest.get("built_at"),
                "chunks": index.manifest["chunks"]["count"],
            },
            "load_seconds": load_seconds,
            "system_memory_mb_at_start": system_memory,
            "memory": steps.rows,
            "queries": [
                {
                    "query": query,
                    "timings_ms": {k: round(v, 1) for k, v in trace.timings_ms.items()},
                    "total_ms": round(trace.total_ms, 1),
                    "rerank_pairs": trace.rerank_pairs,
                    "bm25_index": trace.bm25_index,
                    "top": [
                        {"chunk_id": n.node.node_id, "score": round(float(n.score or 0.0), 4)}
                        for n in nodes
                    ],
                }
                for query, nodes, trace in results
            ],
        }
        print(f"report: {write_search_report(payload, args.reports_dir)}")
    return 0 if status == "ok" else 3


if __name__ == "__main__":
    raise SystemExit(main())
