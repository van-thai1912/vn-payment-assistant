"""Kaggle job: build both indexes and run the retrieval evaluation.

kaggle_run.py (from the kaggle-gpu skill) unpacks the project into /kaggle/working and runs:
    python -u eval/kaggle_job.py --git-commit <sha> [--testset ...] [--configs ...] [--limit N]

- Inputs: chunks.jsonl, chunks_fixed.jsonl and metadata.yaml, from the private dataset under
  /kaggle/input.
- Outputs, in $OUTPUT_DIR: index/{structured,fixed}/, index/embedding_cache.sqlite,
  eval/reports/retrieval_*.json and metrics.json. kaggle_run.py downloads them to
  runs/<slug>/<run>/.
- Then `uv run python -m eval.kaggle install runs/<slug>/<run>` puts them in place on the laptop.

The job only imports modules that need no PyMuPDF.

Locally, `uv run python eval/kaggle_job.py --smoke` checks the whole path in seconds, with no
downloads: fake embedder and reranker, the first 24 chunks of each file, the first 3 questions,
output in ./outputs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:  # run as a script: make the project packages importable
    sys.path.insert(0, str(ROOT))

INPUT_ROOT = Path("/kaggle/input")
LOCAL_INPUTS = {
    "chunks.jsonl": ROOT / "data" / "processed" / "chunks.jsonl",
    "chunks_fixed.jsonl": ROOT / "data" / "processed" / "chunks_fixed.jsonl",
    "metadata.yaml": ROOT / "data" / "metadata.yaml",
}
INDEX_FILES = {"structured": "chunks.jsonl", "fixed": "chunks_fixed.jsonl"}
SMOKE_CHUNKS = 24
SMOKE_QUESTIONS = 3


def find_inputs(data_dir: Path | None) -> dict[str, Path]:
    """The dataset files: from --data-dir, else under /kaggle/input, else the local defaults."""
    found = {}
    for name, local in LOCAL_INPUTS.items():
        if data_dir is not None:
            path = data_dir / name
        else:
            hits = sorted(INPUT_ROOT.rglob(name)) if INPUT_ROOT.is_dir() else []
            path = hits[0] if hits else local
        if not path.exists():
            raise SystemExit(f"missing input {name} (looked at {path})")
        found[name] = path
    return found


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--testset", type=Path, default=ROOT / "eval/testset/questions.jsonl")
    parser.add_argument("--configs", default=None, help="comma list of config names")
    parser.add_argument("--limit", type=int, default=None, help="only the first N questions")
    parser.add_argument("--out", type=Path, default=None, help="default $OUTPUT_DIR or ./outputs")
    parser.add_argument("--git-commit", default=None, help="the commit the bundle was made from")
    parser.add_argument("--git-dirty", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="fake models, few chunks (local)")
    parser.add_argument(
        "--end-of-phase",
        action="store_true",
        help="the end-of-phase evaluation: allow the held-out test set v3 (full runs only)",
    )
    args = parser.parse_args(argv)

    from eval.retrieval import (
        format_tables,
        load_for_run,
        metrics_summary,
        run_eval,
        write_report,
    )
    from ingestion.build_index import build_index
    from ingestion.metadata import load_metadata
    from retrieval.embedder import Embedder, EmbeddingCache
    from retrieval.fakes import FakeCrossEncoder, FakeSentenceModel
    from retrieval.hybrid import RetrievalIndex
    from retrieval.reranker import Reranker
    from retrieval.runtime import device_report, git_info

    out = args.out or Path(os.environ.get("OUTPUT_DIR") or ROOT / "outputs")
    inputs = find_inputs(args.data_dir)
    for name, path in inputs.items():
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        print(f"input {name}: {path} sha256 {digest}")

    questions, held_out = load_for_run(
        args.testset,
        end_of_phase=args.end_of_phase,
        full_run=args.limit is None and not args.smoke,
    )
    questions = questions[: args.limit]
    index_root = out / "index"
    index_root.mkdir(parents=True, exist_ok=True)
    cache = EmbeddingCache(index_root / "embedding_cache.sqlite")
    chunk_limit = None
    if args.smoke:
        embedder = Embedder(model_name="fake-bge-m3", model=FakeSentenceModel(), cache=cache)
        reranker = Reranker(model_name="fake-reranker", model=FakeCrossEncoder())
        chunk_limit, questions = SMOKE_CHUNKS, questions[:SMOKE_QUESTIONS]
    else:
        embedder = Embedder(cache=cache)
        reranker = Reranker()
    print(f"device: {device_report(embedder.device)}", flush=True)

    if args.git_commit:
        git = {"commit": args.git_commit, "dirty": args.git_dirty, "source": "--git-commit"}
    else:
        git = git_info()
    metadata = load_metadata(inputs["metadata.yaml"])
    for name, file in INDEX_FILES.items():
        build_index(
            inputs[file],
            name,
            embedder=embedder,
            index_root=index_root,
            limit=chunk_limit,
            metadata=metadata,
            git=git,
        )
    indexes = {
        name: RetrievalIndex.load(name, index_root, metadata, embedder) for name in INDEX_FILES
    }
    report = run_eval(
        questions,
        indexes,
        embedder,
        reranker,
        configs=args.configs.split(",") if args.configs else None,
        git=git,
        testset_path=args.testset,
    )
    report["job"] = {"smoke": args.smoke, "inputs": {k: str(v) for k, v in inputs.items()}}
    if held_out:
        report["end_of_phase"] = True
    path = write_report(report, out / "eval" / "reports")
    summary = json.dumps(metrics_summary(report), ensure_ascii=False, indent=2)
    (out / "metrics.json").write_text(summary + "\n", encoding="utf-8")
    print(format_tables(report))
    print(f"\nreport: {path}")
    cache.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
