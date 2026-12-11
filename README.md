# vn-payment-assistant

A Vietnamese RAG assistant for e-wallet and digital-payment users. It answers questions about
payment services and regulations, cites the article (Điều/Khoản) it relies on, uses tools for
calculations, and refuses when the evidence is not enough.

Status: phase 1 (core), in progress. So far the repo can:
- download the source legal documents and extract them to text;
- parse them into articles, clauses and points with their amendment footnotes, and build
  retrieval chunks;
- index the chunks and search them with hybrid retrieval: bge-m3 on FAISS plus BM25, fused with
  reciprocal rank fusion and reranked with bge-reranker-v2-m3;
- evaluate retrieval on a test set.

Generation and the demo UI come next.

## Setup

Requires [uv](https://docs.astral.sh/uv/). uv installs Python 3.11 if it is missing.

```bash
uv sync
cp .env.example .env   # only needed once LLM features exist
```

## Data pipeline

```bash
uv run python -m ingestion.download   # data/raw/{slug}.pdf, fills sha256 and retrieved_at
uv run python -m ingestion.extract    # data/processed/text/{slug}.txt (Unicode NFC)
uv run python -m ingestion.legal_parser   # data/processed/parsed/{slug}.json (structure tree)
uv run python -m ingestion.chunking   # data/processed/chunks.jsonl (retrieval chunks)
```

`data/metadata.yaml` lists every document with its number, dates, status, consolidation info,
and its source URL and checksum. Documents come only from official sources: the Government legal
portal (datafiles.chinhphu.vn) and the Official Gazette (congbao.chinhphu.vn and its file host
congbaocdn.chinhphu.vn). Text-based PDFs are preferred over scans.

## Retrieval

```bash
uv run python -m ingestion.chunking_baseline          # fixed-size windows for the ablation
uv run python -m ingestion.build_index                # data/index/structured/ (FAISS + BM25)
uv run python -m ingestion.build_index --chunks data/processed/chunks_fixed.jsonl --name fixed
uv run python -m retrieval.search "hạn mức giao dịch qua ví điện tử" --mode current --k 5
uv run python -m eval.retrieval                       # eval/reports/retrieval_{timestamp}.json
```

- `--mode current` leaves out documents that a consolidated text in the corpus supersedes.
- `--mode all` searches everything, for before/after questions.
- The models run on CPU and use a GPU when torch sees one.
- The full evaluation runs on a Kaggle T4 through `eval/kaggle_job.py` (see CLAUDE.md).

## Development

```bash
uv run pytest -q
uv run ruff check . --fix
uv run ruff format .
```
