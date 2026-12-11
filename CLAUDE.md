# vn-payment-assistant

Vietnamese RAG assistant for e-wallet and digital-payment users. It answers questions about
payment services and regulations with article-level citations, uses tools for calculations,
and refuses when the evidence is not enough. Portfolio project for an AI Engineering trainee
application. The core version must be ready by 2026-12-15 12:00 (Asia/Saigon).

## Current phase: 1 (core), 2026-12-11 to 2026-12-15

In scope:
- 5–8 Vietnamese legal documents on payments and e-wallets, with effective-date metadata
- Structure-aware chunking (Điều/Khoản), hybrid retrieval (bge-m3 dense + BM25) with reranking
- Answers with citations; rule-based citation and number checks
- 50-question eval set; Recall@5, MRR, RAGAS; a Chainlit demo

Out of scope until told otherwise: FAQ scraping, scam-warning data, LangGraph agent, MCP server,
Qdrant/Milvus, fine-tuning, vLLM. Do not add them early, not even as stubs.

## Stack

- Python 3.11, uv (`uv add <pkg>`, `uv run <cmd>`), ruff, pytest
- Ingestion and indexing: LlamaIndex
- LLM: Anthropic API through langchain-anthropic. Default model `claude-haiku-5-5` for answers
  and RAGAS; `claude-sonnet-5-5` only for judge calibration. Env vars: LLM_PROVIDER=anthropic,
  LLM_API_KEY, LLM_MODEL, JUDGE_MODEL, CALIBRATION_MODEL. Build every chat model in one factory
  function, so that LLM_PROVIDER=openai_compat plus LLM_BASE_URL can point at vLLM later
- Pass the API key explicitly from settings. Never read or export ANTHROPIC_API_KEY in shell
  config or scripts: Claude Code would then bill that key instead of my subscription
- Embeddings: BAAI/bge-m3, also used as the RAGAS embedding model (no paid embedding API).
  Reranker: BAAI/bge-reranker-v2-m3. Must run on CPU; GPU optional
- FAISS (faiss-cpu); BM25 (rank-bm25) on Vietnamese word-segmented text (underthesea or pyvi)
- PDF: PyMuPDF. DOCX: python-docx. Config: pydantic-settings. UI: Chainlit

## Environment

- Dev machine: Windows, PowerShell 5.1 (Git Bash if installed). Repo: C:\Projects\vn-payment-assistant.
- Always read and write text files with encoding="utf-8". YAML: allow_unicode=True.
  JSON: ensure_ascii=False. Use pathlib for paths. CLIs call
  sys.stdout.reconfigure(encoding="utf-8") so Vietnamese text prints correctly.
- PowerShell 5.1 has no `&&`: run commands one at a time.

## Commands

- Install: `uv sync`
- Tests: `uv run pytest -q` (one file: `uv run pytest -q tests/test_x.py`)
- Lint: `uv run ruff check . --fix`, then format: `uv run ruff format .` (one at a time)
- Download documents: `uv run python -m ingestion.download`
- Extract text: `uv run python -m ingestion.extract`
- Add new commands here when you create them.

## Planned layout (phase 1)

```text
data/        metadata.yaml, raw/ (original files, committed), processed/ (git-ignored)
ingestion/   download.py, extract.py, legal_parser.py, chunking.py, build_index.py
retrieval/   embedder.py, bm25.py, hybrid.py, reranker.py, stores/faiss_store.py
generation/  llm.py (model factory), prompts.py, answer.py
guardrails/  citation_check.py, number_check.py
eval/        testset/, retrieval.py, ragas_eval.py, reports/
app/         ui.py
tests/
```

## Data rules

- Every document has an entry in data/metadata.yaml with: doc_id, slug, title, doc_type, issuer,
  issued_date, effective_date, base_effective_date (required when consolidated is true: the
  effective date of the base text), status, consolidated, consolidates, amended_by, source_url,
  local_path, sha256, retrieved_at, notes. Dates are ISO (YYYY-MM-DD). Slugs are unique.
- Download only from official sites: vbpl.vn, vbpl.moj.gov.vn, datafiles.chinhphu.vn,
  congbao.chinhphu.vn, congbaocdn.chinhphu.vn (the official file host for Công báo), sbv.gov.vn.
  If a download is blocked or needs a login or CAPTCHA, stop and ask me to download the file by
  hand. Never try to get around a block.
- Legal texts (văn bản quy phạm pháp luật) may be committed. Never edit files in data/raw/.
- Prefer consolidated texts (văn bản hợp nhất, VBHN) for current law. Keep originals with
  their dates so the assistant can answer "before and after" questions.
- Never commit .env, API keys or scraped company FAQ text, and never print keys in logs.
  Never use MoMo's (or any wallet's) name, logo or colors in the UI or in README screenshots.

## Vietnamese legal text: what the code must handle

- Hierarchy: Chương (Roman numerals) > Mục (optional) > "Điều N. <title>" > khoản "1." >
  điểm "a)". Điểm letters follow the Vietnamese alphabet: a b c d đ e g h i k l m n o p q r s t
  u v x y (no f, j, w, z).
- VBHN files: footnote markers are glued to words in extracted text (for example
  "ví điện tử2"), and the footnote text at the bottom of the page names the amending document.
  Repealed parts read "(được bãi bỏ)". Strip markers from chunk text; keep footnotes as metadata.
- Page headers and footers, page numbers and digital-signature blocks are noise.
- Normalize Unicode to NFC. For indexing only, also normalize tone-mark placement
  (hoà to hòa) and lowercase. Keep the original text for display and citations.
- Default chunk = one Điều; split a long Điều by khoản. Prefix each chunk with a breadcrumb
  "<document title> > <Chương> > Điều N. <title>". Chunk id: `{slug}#d{N}` or `{slug}#d{N}-k{M}`.
- When unsure how a document is formatted, look at the extracted text before writing rules.

## API budget (about $14 in total)

- Every script that calls an LLM logs input and output tokens and the estimated cost in its
  report, accepts `--limit N`, and defaults to a 5-item dry run.
- At most 4 requests in parallel; retry 429 and 529 errors with exponential backoff.
- Ask me before any run whose estimated cost is above $1.

## How to work

- Before saying a task is done, run the tests and ruff and show the commands with their output.
- Write tests for deterministic logic: parsing, chunk ids, normalization, citation and number
  checks.
- Small commits with clear messages (feat:, fix:, test:, docs:, chore:).
- Every experiment writes a JSON report to eval/reports/ with its config, git commit and timestamp.
- End each task with a short report: files changed, how to run, test output, open questions.
  I paste this report to my project coordinator.
