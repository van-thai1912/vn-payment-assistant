# vn-payment-assistant

A Vietnamese RAG assistant for e-wallet and digital-payment users. It answers questions about
payment services and regulations, cites the article (Điều/Khoản) it relies on, uses tools for
calculations, and refuses when the evidence is not enough.

Status: phase 1 (core), in progress. So far the repo can download the source legal documents,
extract them to text, parse them into articles, clauses and points with their amendment
footnotes, and build retrieval chunks. Retrieval, generation and the demo UI come next.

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

## Development

```bash
uv run pytest -q
uv run ruff check . --fix
uv run ruff format .
```
