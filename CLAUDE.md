# vn-payment-assistant

Vietnamese RAG assistant for e-wallet and digital-payment users. It answers questions about
payment services and regulations with article-level citations, uses tools for calculations,
and refuses when the evidence is not enough. Portfolio project for an AI Engineering trainee
application. Phase 1 (the core version) is done and pushed (main = 07646c8, 2026-12-16).

## Current phase: 2, 2026-12-16 to 2026-12-28

In scope:
- a LangGraph agent with tools (contracts in docs/tools.md) and corrective retrieval
- an MCP server
- scam warnings from official sources
- Qdrant, benchmarked against FAISS and Milvus
- an NLI hallucination detector
- judge calibration against human labels

Fine-tuning and vLLM stay in phase 3; FAQ scraping stays out until told otherwise. Build each
item only in the task that asks for it: nothing early, not even as stubs.

Decided for phase 2 (Task 7's open questions):
- The second hop for appendix questions (a transaction's type, then its confirmation method)
  goes to the agent's corrective retrieval (Task 9).
- The gate is recalibrated in Task 9 on the development set, including the p2 boundary questions.
- The two appendix chunks over 1,024 bge-m3 tokens (#pl01-nhom-i-3, #pl01-nhom-ii-2) stay as
  they are.

Decided in Task 9, by the rule fixed before the full runs (eval/reports/decision_20261217-121833.json):
- The agent is the default pipeline of generation.answer and the eval scripts
  (generation.answer.DEFAULT_PIPELINE). Since Task 10 the demo answers with it too, with a
  setting back to classic.
- The graded follow-up stays on (generation.agent.FOLLOWUP_DEFAULT).
- The agent's gate is 0.503 (generation.agent.AGENT_GATE_THRESHOLD, from
  eval/reports/gate_20261217-031818.json); classic keeps 0.579.

Decided in Task 10:
- The agent's gate stays at 0.503 as a safety net (Task 9, note 9.3.1). With the router in front
  it caught no development out-of-scope question, and it refuses no development in-scope one.
- The checks stay c3 in Task 10, so its comparison with Task 9 stays clean. Check rules c4 come
  in Task 11: the number check reads "một tháng 2 triệu đồng" as the month "tháng 2" (p2-05 and
  p2-06 needed a repair for it). c4 fixes that, and every report is rescored offline.
- No agent fix ships: DEFAULT_AGENT_VERSION stays ag1 (Task 9's agent).
  - ag2 (the three fixes; answers_20261217-180022.json) failed the rule on partial labels: 33
    full answers labelled partial against ag1's 22, limit 23 (fix_decision_20261217-190602.json).
    a4t is dropped because it raised them. The refusal wording ("the documents do not regulate"
    when the passages lack the answer) stays an open point.
  - ag3 = ag2 without a4t (the second run you approved; answers_20261217-190617.json) failed by
    one: 24 partial, p2-52 among them (fix_decision_20261217-191627.json). Its rule, agreed
    before the run: the conditions on the fixes it carries, the same thresholds, all or nothing.
- The calculation metric checks the amount the question's wording asks for
  (eval.agent_metrics.CALCULATION_METRIC "asked", since Task 10): Task 9's headline (the first
  payment of a loan, the interest of a deposit) missed p2-10's right total interest. ag1 and
  ag2 were rescored with it offline; classic stays 2 of 20 and ag1 20 of 20.
- Demo starters, from Task 9's ag1 run by the rule you gave: p2-08, p2-12 (the first accented
  installment question passing on the first pass with a right tool call), q23 (Phụ lục 02 from a
  link), q30 (the first temporal question passing) and q49.

Phase 1 (2026-12-11 to 2026-12-16): six legal documents with effective-date metadata,
structure-aware chunking, hybrid retrieval (bge-m3 + BM25, optional reranker), cited answers
with rule-based checks, test sets v1 and v2, Recall@5, MRR and RAGAS, and a Chainlit demo.

## Stack

- Python 3.11, uv (`uv add <pkg>`, `uv run <cmd>`), ruff, pytest
- Ingestion and indexing: LlamaIndex
- LLM: Anthropic API through langchain-anthropic. Default model `claude-haiku-5-5` for answers
  and RAGAS; `claude-sonnet-5-5` only for judge calibration. Env vars: LLM_PROVIDER=anthropic,
  LLM_API_KEY, LLM_MODEL, JUDGE_MODEL, CALIBRATION_MODEL (and DEMO_SPEND_CAP for the demo). Build
  every chat model in one factory function, so that LLM_PROVIDER=openai_compat plus LLM_BASE_URL
  can point at vLLM later
- Pass the API key explicitly from settings. Never read or export ANTHROPIC_API_KEY in shell
  config or scripts: Claude Code would then bill that key instead of my subscription
- Claude Haiku 5.5 and Sonnet 5.5 return a 400 for any non-default temperature, top_p or top_k,
  so the factory never sets them for Anthropic (temperature 0 only for openai_compat). Effort and
  max_tokens are set per role (query, answer, grade, judge, calibration); thinking stays adaptive
- RAGAS 0.4: the ragas.metrics.collections metrics, with the judge from make_chat_model through
  eval.ragas_eval.RagasChatLLM and bge-m3 through EmbedderRagasEmbedding. user_input is the
  restored query when it differs from the typed question (each row records user_input_source)
- Embeddings: BAAI/bge-m3, also used as the RAGAS embedding model (no paid embedding API).
  Reranker: BAAI/bge-reranker-v2-m3. Must run on CPU; GPU optional
- FAISS (faiss-cpu); BM25 (rank-bm25) on syllables plus syllable bigrams; pyvi word
  segmentation was tested and dropped (R@5 0.54 vs 0.65 on test set v1, commit f1fd471)
- PDF: PyMuPDF. DOCX: python-docx. Config: pydantic-settings. UI: Chainlit 2.12 (it sends no
  telemetry; a uv constraint keeps opentelemetry-sdk below 1.46, which traceloop-sdk 0.64 needs)
- Check rules: generation.answer.CHECKS_VERSION. c2 (Task 6) exempts from the marker rule a
  sentence that names no provision and whose numbers all come from the question, the restored
  query or today's date. c3 (Task 9): a number from a tool result counts like one from the
  question; an answer with tool results and no context chunk needs no [n]; "khoản" before an
  amount ("khoản 20 triệu đồng") is a sum, not a clause reference
- Answer prompt: generation.prompts.ANSWER_PROMPT_VERSION, a3 since Task 7 (a2 plus one rule
  against over-hedging; it won on test set v1 under a rule fixed before the runs). a2 stays
  available (`--prompt a2`) and keeps its prompt hash
- Agent (Task 9, generation/agent.py, `--pipeline agent`), a LangGraph StateGraph:
  - understand: one call, query prompt q3 (UNDERSTAND_PROMPT_VERSION; classic keeps q1): the
    restored query, the mode, a route (documents, calculation, out_of_scope) and a tool hint;
    the query cache keeps the route and tool;
  - out_of_scope: refused (refused_by_route). Installment and savings: straight to their tool,
    no retrieval. documents and check_limit: hybrid_noaccent top 8, then the gate on the
    documents route only (AGENT_GATE_THRESHOLD);
  - corrective step (generation/corrective.py), one round, at most 6 added blocks: appendix links
    (≤ 4, only when the question asks how a transaction is confirmed: a Phụ lục 01/03 row brings
    the 02/04 rows of the types it names), reference links (≤ 2, same-document clause references
    in the top 3 chunks, via get_article), then on the documents route the graded follow-up:
    one Haiku call (role grade, effort low, prompt g1) and, when it finds the context incomplete,
    one retrieval adding ≤ 2 chunks (FOLLOWUP_DEFAULT; `--no-followup`);
  - tools on the calculation route (tool_choice auto, ≤ 3 calls), results in a
    `<ket_qua_cong_cu>` block and one source line per call;
  - answer prompt a3t (a3 plus the tool rules: call the tool for every calculation; the
    installment method from the wording, else equal_payment, said in one sentence with an offer
    to recompute and no provision cited; never whether a listed payment also counts against the
    general 100,000,000 limit), then checks c3 and one repair. The listed-payments rule covers
    the text in force from 2025-11-05, whose khoản 3 Điều 26 does not say. Before that date the
    original khoản 2 điểm b Điều 26 exempts those payments in words, so an answer for an earlier
    date that quotes it is right (p2-05, accepted in Task 9). The prompt stays as it ran
  - versions (generation.agent.AGENT_VERSIONS, `--agent-version`; DEFAULT_AGENT_VERSION ships).
    ag1 is Task 9's agent and ships. ag2 (Task 10, not shipped) changes four switches:
    - links "fit": the card pair (Phụ lục 03 → 04, and a 04 row back to its 03 row) only when
      the question or the restored query is about a card (corrective.about_card: an accented
      "thẻ" not followed by "ma trận" or "căn cước", or the accent-free word "card"); the
      account pair (01 → 02) as before;
    - one of the 6 slots kept for the graded follow-up when it will run (documents route);
    - answer prompt a4t: a3t with rules 1–3 reworded. When the passages lack the answer, it says
      the answer was not found in the retrieved passages and names what is missing. It never
      says the documents do not regulate something unless a passage says so (then cited);
    - tool results r2 (generation.prompts.render_tool_result): r1 plus the values the model
      tends to derive: the monthly rate, the conventions' constants (12 tháng, 365 ngày), the
      month numbers, the last payment's rounding difference, and for check_limit the month and
      a one-sentence conclusion. r1's text is byte-for-byte Task 9's
    ag3 (Task 10's second run, not shipped) is ag2 with a3t: links "fit", the slot kept, r2
- Tools (tools/, contracts in docs/tools.md): calc_installment (equal_payment, declining_balance,
  flat_rate), calc_savings_interest, check_limit (rows in data/tools/check_limit.yaml) and
  get_article (tools.articles.ArticleStore: the chunker's own text). Pure functions, JSON in and
  out, served over MCP unchanged in Task 10; tools.run_tool never raises. The tools and
  eval/reference_calc.py never import each other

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
- Parse structure: `uv run python -m ingestion.legal_parser` (data/processed/parsed/{slug}.json,
  report in data/processed/parse_report.json; an appendix with TABLE blocks gets its rows
  rendered by ingestion/tables.py and a "table" entry)
- Build chunks: `uv run python -m ingestion.chunking` (data/processed/chunks.jsonl, report in
  data/processed/chunk_report.json)
- Baseline chunks for the ablation: `uv run python -m ingestion.chunking_baseline`
  (data/processed/chunks_fixed.jsonl: windows of ~1,200 characters, 200 overlap, ids `{slug}#w{K}`)
- Build an index: `uv run python -m ingestion.build_index` (data/index/structured/); the baseline:
  `uv run python -m ingestion.build_index --chunks data/processed/chunks_fixed.jsonl --name fixed`.
  Chunk embeddings are cached in data/index/embedding_cache.sqlite, so a rebuild re-embeds only
  changed chunks. The manifest's appendix_tokens gives each appendix chunk's bge-m3 token count
  against the 1,024-token limit and where the cut falls (only legend text may fall outside).
- Search: `uv run python -m retrieval.search "câu hỏi" --mode current --k 5` (several queries at
  once; `--report` writes eval/reports/search_*.json; `--staged` loads one model at a time, for
  measuring only; `--download-only`; stage switches `--no-dense`, `--no-bm25`, `--no-rerank`,
  `--no-accent-insensitive`; rerank budget `--rerank-top N`, `--rerank-max-length L`)
- Retrieval eval, local (slow on CPU): `uv run python -m eval.retrieval`
  (eval/reports/retrieval_{timestamp}.json; `--configs`, `--limit N`; config names include
  `hybrid_noaccent`, `best@top20`, `best@top10`, `best@top10_len512`, `best@accented_oracle`)
- Markdown tables from a report: `uv run python -m eval.summary eval/reports/retrieval_<ts>.json`
  (`--out file.md`; `--readme` rewrites the README section of the report's test set: "Retrieval
  evaluation (test set v1)" or "(test set v2, held out)"; `--before <report>` compares two runs
  in two groups: the questions with appendix gold and the other in-scope questions)
- Retrieval eval without the reranker (Task 7, laptop CPU, a few minutes): `uv run python -m
  eval.retrieval --configs dense,bm25_syllable,hybrid,hybrid_noaccent,best@fixed,best@current,best@all
  --device cpu`; add `--testset eval/testset/questions_v2.jsonl` for test set v2
- Test set review: `uv run python -m eval.review coverage` (also a document × type table); after
  a pre-review run `uv run python -m eval.review flag <report>` and `uv run python -m eval.review
  csv <report>` (eval/testset/review_v1.csv, UTF-8 with BOM); after the review
  `uv run python -m eval.review apply eval/testset/review_v1.csv` (ok -> verified). `csv` takes
  `--out` and `--ids q23,q36` (only those rows) and works without a report (v3: no retrieval
  columns); `oos` flags out-of-scope questions whose oos_probes occur in a chunk text, for the
  review. For another test set put `--testset eval/testset/questions_<x>.jsonl` before the
  subcommand. coverage, oos, csv and apply run on v3 too (data steps); flag needs
  `--end-of-phase` there
- Test set checks (Task 8, no model, no API call): `uv run python -m eval.testset_check
  eval/testset/questions_v3.jsonl eval/testset/questions_p2.jsonl` (schema, gold units in the
  parsed text and the chunks, evidence inside its clause, expected_result recomputed by
  eval/reference_calc.py, mode rules, oos probe hits as warnings, near-duplicates against v1, v2,
  v3 and p2, coverage; eval/reports/testset_check_{ts}.json; v3 questions by id only). `--fill`
  first writes expected_result; `--shared-units` lists the gold units p2 shares with v3
- p2 pre-review (CPU, hybrid_noaccent only): `uv run python -m eval.retrieval --testset
  eval/testset/questions_p2.jsonl --configs hybrid_noaccent --device cpu`, then `eval.review
  --testset eval/testset/questions_p2.jsonl flag <report>` and `csv <report> --out
  eval/testset/review_p2.csv`
- The end-of-phase evaluation only: `--end-of-phase` lets eval.retrieval, eval/kaggle_job.py,
  eval.answer_eval (also `--rescore`), eval.ragas_eval, eval.gate_calibration, `eval.review flag`
  and `eval.summary --before` read v3; runs must be full (no dry run, no `--limit`; gate
  calibration `--full`) and each report records `end_of_phase: true`
- Retrieval eval on a Kaggle T4, one command at a time (`<KAGGLE_RUN>` is
  `python "$HOME/.claude/skills/kaggle-gpu/scripts/kaggle_run.py"`, the kaggle-gpu skill's
  script; `$HOME` expands in PowerShell and Git Bash):
  1. smoke test, no downloads: `uv run python eval/kaggle_job.py --smoke`
  2. after `uv add` or `uv lock`: `uv run python -m eval.kaggle requirements`
  3. `uv run python -m eval.kaggle stage` (.kaggle_data/: chunks.jsonl, chunks_fixed.jsonl,
     metadata.yaml only)
  4. `kaggle datasets version -p .kaggle_data -m "<note>"` (it was first created, private, with
     `kaggle datasets create -p .kaggle_data`); wait for `kaggle datasets status
     <KAGGLE_USERNAME>/vn-payment-retrieval-data` to say ready
  5. `<KAGGLE_RUN> push --datasets <KAGGLE_USERNAME>/vn-payment-retrieval-data --slug
     vn-payment-retrieval --include "ingestion/*,retrieval/*,eval/*,requirements-kaggle.txt"
     --exclude "eval/reports/*,eval/testset/review_*.csv" eval/kaggle_job.py --git-commit <sha>`
     (`--dry-run` before the script name checks the bundle; add `--testset`, `--configs`,
     `--limit` after the script name)
  6. `<KAGGLE_RUN> wait` (results in runs/vn-payment-retrieval/<run>/)
  7. `uv run python -m eval.kaggle install runs/vn-payment-retrieval/<run>` (copies the indexes,
     cache and report into place and checks that they load here)
- Answer one question: `uv run python -m generation.answer "câu hỏi"` (`--pipeline
  classic|agent`, default the agent; `--agent-version ag1|ag2|ag3`, default
  DEFAULT_AGENT_VERSION;
  `--mode current|all`, `--json`, `--no-gate`, `--no-followup`, `--rerank`, `--answer-effort
  low|medium|high`, `--prompt a2|a3|a3t|a4t`, `--device`)
- Run a tool: `uv run python -m tools <name> '<json>'` (`--list`). PowerShell 5.1 strips the
  quotes inside a native argument, so escape them there: `uv run python -m tools
  calc_savings_interest '{\"deposit\": 1000000, \"annual_rate_percent\": 5, \"months\": 12}'`
- LLM spend so far against the $14 budget: `uv run python -m generation.usage` (the ledger is
  data/processed/usage.jsonl, git-ignored; the query cache is data/processed/query_cache.sqlite)
- Gate calibration: `uv run python -m eval.gate_calibration` (dry run of 5 questions; `--full`;
  eval/reports/gate_{ts}.json). The agent's (Task 9): `uv run python -m eval.gate_calibration
  --pipeline agent --dev --full` (the development set with the agent's routing, calculation-only
  questions left out; leave-one-out, bootstrap and nearby thresholds); the value goes into
  generation.agent.AGENT_GATE_THRESHOLD. Classic's (v1, Task 5): `--pipeline classic --full`,
  into generation.answer.GATE_THRESHOLD
- Answer eval: `uv run python -m eval.answer_eval` (`--pipeline classic|agent`, default the
  agent; dry run: the first lookup, temporal, false_premise, partial and out_of_scope question,
  and for the agent also the first check_limit, installment and Phụ lục 02/04 question; `--limit
  N`, `--full`, `--answer-effort`, `--concurrency 4`, `--max-cost 1.0`, `--prompt a2|a3|a3t|a4t`,
  `--no-followup`, `--testset` (several files), `--dev` (v1 + v2 + p2), `--agent-version
  ag1|ag2|ag3`, `--ids p2-52,q45` (adds those questions to the dry run);
  eval/reports/answers_{ts}.json, with the agent's metrics: routes, tool calls, calculations,
  recall at each stage, corrective activity, refusal layers, cost and latency).
  `--rescore <report>` reruns the current checks on saved outputs with no API call and writes
  `answers_<ts>_rescored-<checks version>.json` (never overwrites a report; `--suffix`; with
  `--testset` it also recomputes the gold ranks from that test set); `--compare <report A>
  <report B>` (over-hedging, partial and refusal counts, checks, latency, answerability flips);
  `--estimate-from <answers report>` estimates a run without a dry run
- RAGAS: `uv run python -m eval.ragas_eval eval/reports/answers_<ts>.json` (dry run of 5 in-scope
  questions, or every in-scope question of an agent dry run; `--limit N`, `--full`, `--max-cost
  1.0`, `--testset`, `--dev`, `--estimate-from <ragas report>`; tool results count as contexts;
  eval/reports/ragas_{ts}.json)
- Agent decision (Task 9, no API call): `uv run python -m eval.agent_decision --classic <answers
  v1> <answers v2> <answers p2> --agent <answers, dev> --ragas-classic <ragas v1> <v2> <p2>
  --ragas-agent <ragas>` (the rule in its docstring; eval/reports/decision_{ts}.json)
- Fix decision (Task 10, no API call), eval/fix_decision.py:
  - `uv run python -m eval.fix_decision replay <answers report of ag1>`: ag1's and ag2's links on
    that run's retrieved contexts, and its calculation answers rechecked with r2's tool texts
    (eval/reports/fix_replay_{ts}.json);
  - `uv run python -m eval.fix_decision decide --classic <answers v1> <answers v2> <answers p2>
    --previous <ag1's answers, dev> --agent <ag2's or ag3's answers, dev>`: which fix to keep or
    revert, by the rule in its docstring (ag2: each fix on its own; ag3: all or nothing; only the
    conditions on the fixes a version carries; eval/reports/fix_decision_{ts}.json)
- Test set v2 runs of Task 7 (classic; held out then: no dry run, each once):
  `uv run python -m eval.answer_eval --pipeline classic --testset eval/testset/questions_v2.jsonl
  --full --prompt a3 --max-cost 0.50 --estimate-from eval/reports/answers_<v1 full run of
  a3>.json --device cpu`,
  then `uv run python -m eval.ragas_eval eval/reports/answers_<v2 run>.json --testset
  eval/testset/questions_v2.jsonl --full --max-cost 0.50 --estimate-from eval/reports/ragas_<v1
  full run>.json --device cpu`
- README "Answer evaluation, one-pass pipeline" sections (classic reports only; the report's
  test set: v1, or v2 held out):
  `uv run python -m eval.answer_summary <answers report> <ragas report> --readme`
  (`--compare-with <answers> <ragas>` adds another prompt's run on the same test set)
- Demo: `uv run chainlit run app/ui.py` (http://localhost:8000; listens on 127.0.0.1 only;
  answers with the agent, and the "Cách trả lời" setting switches to classic; loads the index
  and bge-m3 at startup, once for both pipelines; no new question once the usage ledger passes
  DEMO_SPEND_CAP, default $12, or after 30 questions in a session)
- Demo check: `uv run python -m app.demo` (the 5 starters through the agent with stage
  logging, a few cents; `--limit N`; eval/reports/demo_{ts}.json)
- Demo GIF: `uv run python scripts/record_demo.py` (docs/demo.gif: Playwright drives the Edge
  installed on Windows through the 5 starters; reuses a demo on 127.0.0.1:8000 or starts and
  stops one; a few cents; raw frames in a temp folder or `--frames-dir`; `--limit N`;
  eval/reports/demo_gif_{ts}.json)
- MCP server (Task 10): `uv run python -m mcp_server` (stdio; the tools calc_installment,
  calc_savings_interest, check_limit and get_article from tools.TOOL_SPECS, search_documents
  and answer_question; answer_question stops at DEMO_SPEND_CAP or after 30 questions per
  process; logs on stderr; the Claude Desktop config is in the README, "MCP server")
- Add new commands here when you create them.

## Layout (phase 1, plus Tasks 8–10)

```text
data/        metadata.yaml, raw/ (original files, committed), tools/ (check_limit.yaml),
             processed/ (git-ignored)
ingestion/   download.py, extract.py, legal_parser.py, tables.py, chunking.py, build_index.py
retrieval/   embedder.py, bm25.py, hybrid.py, reranker.py, stores/faiss_store.py
generation/  settings.py, llm.py (model factory, structured calls, tool turns, limiter), usage.py
             (prices, ledger), query.py, prompts.py, answer.py, agent.py (the LangGraph agent),
             corrective.py (links and the graded follow-up), fakes.py (test model)
tools/       __init__.py (TOOL_SPECS, run_tool), calc.py, limits.py, articles.py, __main__.py
mcp_server/  server.py (the six MCP tools and the spend guard), __main__.py (stdio: the protocol
             runs on private copies of fds 0 and 1, and fds 0 and 1 point at NUL and stderr; a
             native module that queries the standard handles while the stdin read is pending
             hung the server on Windows)
guardrails/  references.py, citation_check.py, number_check.py
eval/        testset/ (questions.jsonl v1, questions_v2.jsonl v2, questions_p2.jsonl p2,
             questions_v3.jsonl v3 held out, review CSVs), retrieval.py (also the test-set
             schema and the v3 guard), gate_calibration.py, answer_eval.py, ragas_eval.py,
             summary.py, answer_summary.py, reference_calc.py (expected results of calculation
             questions), testset_check.py, agent_metrics.py (the agent's metrics),
             agent_decision.py (the Task 9 decision rule), fix_decision.py (the Task 10 rule
             and its replay), reports/
app/         ui.py (Chainlit wiring), demo.py (starters, messages, spend guard, starter check);
             Chainlit files: .chainlit/config.toml, .chainlit/translations/vi.json,
             public/theme.json, chainlit.md
scripts/     record_demo.py (docs/demo.gif)
docs/        demo.gif, tools.md (the phase-2 tool contracts), commit-map.txt
tests/       fixtures/ (50-2024-tt-nhnn-vbhn_p31-45.txt: the appendix pages as extracted)
```

## Data rules

- Every document has an entry in data/metadata.yaml with: doc_id, slug, title, doc_type, issuer,
  issued_date, effective_date, base_effective_date (required when consolidated is true: the
  effective date of the base text), status, consolidated, consolidates, amended_by, source_url,
  local_path, sha256, retrieved_at, notes. Dates are ISO (YYYY-MM-DD). Slugs are unique.
  Optional `repealed_parts` on a partially repealed document: [{articles, repealed_by (one of
  amended_by), provision, effective_date}]; the chunker flags those articles' chunks as repealed.
  Optional `application_dates` when provisions of an amending text apply later than it takes
  effect: [{amended_by (one of consolidates or amended_by), provisions, date, applies_to}]; the
  demo's welcome message lists them. Effective dates read "có hiệu lực từ", application dates
  "áp dụng từ".
- The corpus already holds a document's text when the document is in the `consolidates` list of
  a consolidated text in the corpus (ingestion.metadata.text_holder). Such a document needs no
  download (ingestion.download skips it when it has no source_url) and gets no
  pending-amendment note.
- Download only from official sites: vbpl.vn, vbpl.moj.gov.vn, datafiles.chinhphu.vn,
  congbao.chinhphu.vn, congbaocdn.chinhphu.vn (the official file host for Công báo), sbv.gov.vn.
  If a download is blocked or needs a login or CAPTCHA, stop and ask me to download the file by
  hand. Never try to get around a block.
- Legal texts (văn bản quy phạm pháp luật) may be committed. Never edit files in data/raw/.
- Prefer consolidated texts (văn bản hợp nhất, VBHN) for current law. Keep originals with
  their dates so the assistant can answer "before and after" questions.
- Never commit .env, API keys or scraped company FAQ text, and never print keys in logs.
  Never use the name, logo or colors of any real wallet or bank in the UI or in README
  screenshots.

## Vietnamese legal text: what the code must handle

- Hierarchy: Chương (Roman numerals) > Mục (optional) > "Điều N. <title>" > khoản "1." >
  điểm "a)". Điểm letters follow the Vietnamese alphabet: a b c d đ e g h i k l m n o p q r s t
  u v x y (no f, j, w, z).
- VBHN files: footnote numbers glued to words in the PDF ("ví điện tử2") become "[^2]" markers
  in the extracted text, and the footnote text names the amending document. Repealed parts read
  "(được bãi bỏ)". Strip markers from chunk text; keep footnotes as metadata.
- When a footnote quotes when the amending provisions start to apply ("thời gian áp dụng các quy
  định tại Điều 3, Điều 10 … kể từ ngày …"), its note line gives those dates and effective_from
  takes the earliest one.
- Extract format (data/processed/text/{slug}.txt): a "<<<PAGE n>>>" line starts every page;
  PDF blocks are separated by blank lines, one line per PDF line, and a block is often a single
  wrapped line. Footnote numbers are "[^n]" in the body and at the start of each footnote. A
  page's footnote area comes last, after a "<<<FOOTNOTES>>>" line; a block there without
  "[^n]" continues the previous footnote (a continuation from the previous page comes first).
  Signature stamps are dropped; page numbers and Công báo headers stay at the top of each page
  and the parser removes them.
- Tables in the extract format: a ruled table whose header starts with "STT" (3+ columns) is
  written where its text was, as "<<<TABLE>>>", a line of column labels (header rows combined
  with " – "), one line per row (cells joined with " | ", an empty cell empty), "<<<END
  TABLE>>>". A row with an empty STT continues the row above across a page break. Cell text is
  rendered like the body ([^n] marks, subscripts such as Tksth kept whole).
- Page headers and footers, page numbers and digital-signature blocks are noise.
- Normalize Unicode to NFC. For indexing only, also normalize tone-mark placement
  (hoà to hòa) and lowercase. Keep the original text for display and citations.
- Default chunk = one Điều; an article over 1,800 characters is split by khoản, a khoản over
  2,500 between điểm (parts of about 1,500). Prefix each chunk with a breadcrumb
  "{doc_id} – <document title> > <Chương> > <Mục> > Điều N. <title>". Chunk ids: `{slug}#d{N}`,
  `#d{N}-k{M}`, `#d{N}-k{M}-p{K}`, `#d{N}-p{K}`, `#pl{NN}-p{K}`, and notes `#fn{n}` and
  `#amended-by-{slug}`. The fixed-size baseline (chunks_fixed.jsonl, for the ablation only) uses
  `{slug}#w{K}`.
- An appendix with a table (Phụ lục 01–04 of 50/2024) is chunked by row:
  - Chunk ids:
    - `#pl{NN}-nhom-{group}`: a group, e.g. `#pl01-nhom-i-3` for Nhóm I.3;
    - `#pl{NN}-loai-{type}`: a type, e.g. `#pl02-loai-c`;
    - `#pl{NN}-dong-{stt}`: a row with neither name, e.g. `#pl03-dong-1`.
  - Each row is rendered as one line per labelled cell ("Nhóm I.3 – Giao dịch loại C: …"); an
    empty cell reads "(để trống)".
  - A chunk holds, in this order:
    1. the row's lines;
    2. the appendix intro;
    3. the dated note line;
    4. the legend entries the row uses: the definitions of its symbols (G, T, Tksth), the notes
       its marks point to, and every general note.
  - Fields: appendix_row, appendix_row_name, appendix_section, legend_line.
  - The fixed windows read the same rendered lines.
  - An appendix without a table keeps `#pl{NN}-p{K}`.
- When unsure how a document is formatted, look at the extracted text before writing rules.

## Test sets

- Provenance (v1, v2, p2 and v3): the questions were drafted by Claude Code from the chunk texts
  and reviewed one by one against their gold texts by a separate Claude session acting as
  reviewer, with deterministic checks; I approved the verdicts.
- The development set is v1 + v2 + p2. Phase 2 tunes on it (prompts, tools, the agent, the gate).
  - v1 (eval/testset/questions.jsonl, 50 questions): prompts, chunking and the gate of phase 1
    were tuned on it.
  - v2 (eval/testset/questions_v2.jsonl, 20 questions, source "drafted-v2"): held out in Task 7,
    where each config ran on it once; it joined the development set in Task 8. Its Task 7
    numbers stay in the README as the held-out result of that time.
  - p2 (eval/testset/questions_p2.jsonl, 70 questions, source "drafted-p2"): written in Task 8
    for what phase 2 tunes. Each question has a `focus`: calculation, gate (near-domain out of
    scope, or in scope but far from the legal wording), false_premise, multi_hop, temporal,
    lookup. Its pre-review hybrid_noaccent check only flagged misses for the review.
- v3 (eval/testset/questions_v3.jsonl, 60 questions, source "drafted-v3"): held out for the end
  of phase 2.
  - Drafted from the chunk texts and reviewed (see Provenance) before any system ran on it. No
    v3 question is a near-duplicate of a v1, v2 or p2 question (text similarity,
    eval.testset_check).
  - Frozen on 2026-12-16 after the review (all 60 verified), sha256
    `e4495d27e991aa1cab3274909d4d88c9e4af1837bda4c934c14b2edf764513d6`. The same value is
    `eval.retrieval.TESTSET_V3_SHA256`; tests/test_held_out.py checks that the file, the
    constant and this line agree. The file is not edited again.
  - v2's rules apply: each final configuration runs on it once; nothing (code, prompt, chunking,
    gate, tools, test sets) is changed because of a v3 result; a bug found on v3 is reported, not
    fixed and rerun; no dry runs (each answers or RAGAS run is estimated from the development
    full run of the same configuration with `--estimate-from` and runs with `--max-cost 0.50`).
  - Stricter than v2: nothing runs on v3 before the end-of-phase evaluation. No retrieval,
    answer or RAGAS run and no pre-review check. At that evaluation each final configuration
    runs on it once, as a full run with `--end-of-phase` (no dry run, no `--limit`); each report
    records `end_of_phase: true`.
  - The guard recognises v3 by content, not by file name: `eval.retrieval.load_questions` refuses
    a file that holds a question with source "drafted-v3" or the text of a v3 question, or whose
    sha256 is v3's, unless the caller passes allow_held_out. Only `--end-of-phase` does that.
    Data checks stay allowed: `eval.testset_check` and `eval.review coverage | csv | apply | oos`.
  - A rule for Claude, since the guard only covers code. In Tasks 9–12, do not read, grep or
    print the questions in questions_v3.jsonl or review_v3.csv yourself (running the test suite
    and eval.testset_check is fine), keep v3's questions out of memory notes, and do not use
    what you know of v3 when designing or tuning anything. Only the end-of-phase evaluation
    reads it.
- Fields: v2's, plus `expected_tool`, `expected_args` and `expected_result` on calculation
  questions (the result comes from eval/reference_calc.py, independent of the tool code), `focus`
  on p2, and `oos_probes` on the out-of-scope questions of v3 and p2: phrases grepped accent-free
  over the chunk texts. Hits are flagged for review; they are a review aid, not proof.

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
