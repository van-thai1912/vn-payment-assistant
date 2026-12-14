# vn-payment-assistant

A Vietnamese question-answering assistant for e-wallet and digital-payment users, grounded in
official Vietnamese legal texts. Users ask in everyday Vietnamese, with or without diacritics.
Every claim in an answer carries an [n] marker that opens the quoted legal text. Rule-based checks
verify each quote, cited provision and number against the sources, and the assistant refuses
questions the documents do not cover.

This is phase 1 (core) of a portfolio project: retrieval, cited answers, guardrails, evaluation
and a local demo.

![The demo answers five questions: the monthly e-wallet limit, a question typed without diacritics, a before/after question, a partial answer and an out-of-scope refusal](docs/demo.gif)

*The Chainlit demo (`uv run chainlit run app/ui.py`), recorded with `scripts/record_demo.py`;
waiting time is cut.*

## Key results

Test set v1: 50 questions written for this project (42 in scope, 8 out of scope). Read them with
the [caveats](#evaluation).

| measure | result |
|---|---|
| retrieval, `hybrid_noaccent` without a reranker | Hit@5 0.93, R@5 0.82, MRR@10 0.81 |
| out-of-scope questions refused | 8 of 8 (4 by the retrieval gate, before any answer call) |
| in-scope questions answered | 42 of 42; the 4 partial ones labelled partial |
| answers passing every rule-based check | 0.82 on the first pass, 0.92 after at most one repair |
| numbers in the answers found in their sources | 110 of 110 |
| RAGAS faithfulness / context recall | 0.86 / 0.90 (the judge is the generator's model) |
| latency of a whole question, p50 / p95 | 11.0 s / 31.0 s (retrieval: 0.12 s on a laptop CPU) |
| API cost per question | $0.0027 (Claude Haiku 5.5) |

## Example

> **Một tháng mình được chuyển tiền và thanh toán qua ví điện tử tối đa bao nhiêu?**
>
> Theo Điều 26 Thông tư 40/2024/TT-NHNN (hợp nhất, áp dụng từ 05/11/2025), tổng giao dịch qua các
> ví điện tử cá nhân của một khách hàng tại một tổ chức cung ứng ví điện tử, gồm chuyển tiền và
> thanh toán hàng hóa, dịch vụ, tối đa là 100 triệu đồng trong một tháng [1]. Ngoài hạn mức này,
> các khoản thanh toán như Cổng Dịch vụ công quốc gia, điện, nước, viễn thông, học phí, viện phí,
> đóng bảo hiểm xã hội, bảo hiểm y tế, phí bảo hiểm và chi trả nợ cho tổ chức tín dụng được có thêm
> hạn mức, nhưng tổng các khoản này không vượt quá 300 triệu đồng trong một tháng [1]. Quy định 100
> triệu đồng không áp dụng đối với ví điện tử cá nhân của người đã ký hợp đồng hoặc thỏa thuận làm
> đơn vị chấp nhận thanh toán với tổ chức cung ứng ví [1]. Khoản 2 Điều 26 đã được bãi bỏ từ
> 05/11/2025 theo Thông tư 41/2025/TT-NHNN [1], nên hạn mức trên là quy định hiện hành. Các đoạn
> tài liệu không nêu thêm nội dung nào khác về phần này.
>
> Nguồn: [1] Thông tư 40/2024/TT-NHNN (văn bản hợp nhất), Điều 26
>
> ✓ Đã kiểm tra tự động: mọi trích dẫn có nguyên văn trong đoạn được dẫn và mọi con số khớp với
> văn bản.

The question asks how much one can transfer and pay through e-wallets in a month. The answer:
at most 100 million đồng a month across one customer's personal e-wallets at one provider.
Payments for public services, utilities, tuition, hospital fees, insurance and loan repayments
get a separate limit, with a total of at most 300 million a month. The limit does not apply to
the wallets of merchants. Source: Article 26 of Circular 40/2024/TT-NHNN, consolidated text.

- **Typed without diacritics or with abbreviations:** `vdt co dc ck sang tk ngan hang cua nguoi
  khac ko` is restored to *Ví điện tử có được chuyển khoản sang tài khoản ngân hàng của người
  khác không?* ("Can an e-wallet transfer to someone else's bank account?") before retrieval.
- **Not covered:** asked whether cashback promotions have a cap, it answers that the documents do
  not regulate cashback promotions and points to the provider's published terms, rather than
  guessing.

## How it works

```mermaid
flowchart TD
    Q["Question in Vietnamese, diacritics optional"] --> QS["Query step: Claude Haiku 5.5, effort low, cached<br/>restore diacritics, expand abbreviations,<br/>mode: current rules or all versions"]
    QS --> R["Hybrid retrieval, top 8 chunks<br/>bge-m3 dense on FAISS + BM25 on syllables and bigrams,<br/>reciprocal rank fusion"]
    R --> G{"Gate: dense top-1 cosine at least 0.579?"}
    G -- no --> RG["Refusal, no answer call"]
    G -- yes --> A["Answer call: Claude Haiku 5.5, effort medium<br/>[n] markers, word-for-word quotes,<br/>answerability full / partial / none"]
    A --> N{"Answerability none?"}
    N -- yes --> RM["Refusal from the content"]
    N -- no --> C{"Rule-based checks<br/>markers, quotes, cited articles, numbers"}
    C -- pass --> OK["Answer and source list built from chunk metadata"]
    C -- fail --> REP["One repair call with the problems found"]
    REP --> C2{"Checks again"}
    C2 -- pass --> OK
    C2 -- fail --> F["The output with fewer problems,<br/>shown as not verified"]
```

1. **Query step.** Claude Haiku 5.5 (effort low) restores diacritics, expands common
   abbreviations (ck, tk, vdt, …) and picks the mode: current rules, or all versions for
   questions about what applied before a change. Results are cached in SQLite.
2. **Retrieval.** bge-m3 embeddings on FAISS and BM25 over syllables and syllable bigrams, with an
   accent-free BM25 index for queries without diacritics, fused by reciprocal rank fusion. The
   model gets the top 8 chunks, each with a status line built from the metadata: in force,
   repealed, not yet in force, or about to be amended.
3. **Gate.** When the best dense match scores below 0.579, the question is refused without an
   answer call.
4. **Answer.** Claude Haiku 5.5 (effort medium) answers only from the numbered chunks, puts [n]
   after each claim, copies a word-for-word quote from each cited chunk and labels the answer
   full, partial or none. It corrects a false premise first and gives both versions, with their
   dates, for before/after questions. The source list under the answer is built by code from
   chunk metadata, never by the model.
5. **Checks and one repair.** See [design decision 6](#6-rule-based-checks-with-one-repair).

Every chat model comes from one factory (`generation/llm.py`). Claude Haiku 5.5 rejects
non-default sampling parameters, so none are sent; the factory can also point at an
OpenAI-compatible server such as vLLM. The pipeline is `generation.answer.answer_question()`,
and the demo (`app/ui.py`) shows its stages as steps.

## Data

| document | type, issuer | issued | in force from | status (December 2026) | in the corpus |
|---|---|---|---|---|---|
| 40/2024/TT-NHNN on intermediary payment services, including e-wallets: consolidated text 76/VBHN-NHNN | circular, State Bank of Vietnam | 2026-05-26 (consolidation) | 2024-07-17; latest amendment 2026-05-19 | in force | the current rules, with 41/2025 and 22/2026 merged in |
| 40/2024/TT-NHNN, original 2024 text | circular, State Bank of Vietnam | 2024-07-17 | 2024-07-17 (some articles apply from later dates, up to 2025-07-01) | amended | for before/after questions |
| 41/2025/TT-NHNN, amending 40/2024 | circular, State Bank of Vietnam | 2025-11-05 | 2025-11-05 (some articles apply from 2026-01-01) | partly repealed: Articles 16–18 from 2026-05-19 | the amending text |
| 22/2026/TT-NHNN, amending 40/2024 | circular, State Bank of Vietnam | 2026-05-19 | 2026-05-19 | in force | through the consolidated text only |
| 52/2024/NĐ-CP on non-cash payments | decree, Government | 2024-05-15 | 2024-07-01 | in force; to be amended by 436/2026 from 2027-03-01 | full text |
| 436/2026/NĐ-CP, amending 52/2024 | decree, Government | 2026-12-05 | 2027-03-01 | not yet in force | not indexed (only an image scan is published); a status note flags the coming change |
| 50/2024/TT-NHNN on the security of online banking services: consolidated text 25/VBHN-NHNN | circular, State Bank of Vietnam | 2026-01-20 (consolidation) | 2025-01-01; latest amendment 2026-03-01, whose Articles 3 and 10 apply from 2026-07-01 (2026-10-01 for units serving only organisations) | in force | with 77/2025/TT-NHNN merged in |
| 91/2025/QH15, Law on Personal Data Protection | law, National Assembly | 2025-06-26 | 2026-01-01 | in force | full text |

The dates and statuses come from `data/metadata.yaml`; the files were retrieved on 2026-12-11.

- **Why consolidated texts.** A consolidated text (*văn bản hợp nhất*) merges a document and its
  amendments into one text, with footnotes naming each amending provision and its date. Current
  rules are then in one place, and the parser keeps the footnotes as notes. The original texts
  stay in the corpus with their own dates for before/after questions: mode "current" leaves out
  the documents a consolidated text supersedes, and mode "all" searches every version.
- **Official sources only.** Every file comes from an official Government site: the Official
  Gazette (congbao.chinhphu.vn, with files on congbaocdn.chinhphu.vn) and the Government's legal
  document portal (datafiles.chinhphu.vn). Each entry in `data/metadata.yaml` records its source
  URL, SHA-256, retrieval time and notes. Text-based PDFs were preferred over scans.

## Design decisions

### 1. Chunks follow the legal structure

A chunk is one article (*Điều*), split by clause (*khoản*) when the article is over 1,800
characters and between points (*điểm*) when a clause is over 2,500, and it starts with a
breadcrumb: document > chapter > section > article. Compared with fixed windows of about 1,200
characters over the same texts, with the same retriever, R@5 is 0.82 against 0.76 and MRR@10
0.81 against 0.71 on the 42 in-scope questions. The paired bootstrap intervals include zero
(R@5 +0.059 [−0.036, +0.167]; MRR@10 +0.096 [−0.017, +0.209]), so on 42 questions this is a
trend rather than proof. The deciding reason is that a chunk is a citable unit: an [n] points to
an article and clause, and the citation check can test the article that a sentence names.

### 2. No reranker

bge-reranker-v2-m3 over the fused candidates adds nothing measurable on this test set: R@5
+0.000 [−0.083, +0.083] and MRR@10 −0.020 [−0.110, +0.068], reranked minus not. It would also
be by far the slowest stage. On the laptop CPU (an i5-1240P) it takes 79–94 s per question over
all ~50 candidates, and still 19.5–24.0 s for the top 10 at 512 tokens. Retrieval without it
takes 0.12 s (p50). On a T4 GPU it takes 6.4 s and 1.0 s. It stays available as an option
(`--rerank`).

### 3. BM25 on syllables and syllable bigrams

Vietnamese words are often two or three syllables ("ví điện tử"). BM25 over syllables plus
adjacent-syllable bigrams beat word segmentation with pyvi: R@5 0.65 against 0.54 and MRR@10
0.61 against 0.54, BM25 alone. pyvi was dropped.

### 4. Accent-free routing and diacritic restoration

Many users type without diacritics ("vdt co dc ck …"). Two measures:

- **Accent-free routing.** BM25 has a second, accent-free index, and a query without diacritics
  goes to it. In hybrid retrieval this raises Hit@1 from 0.71 to 0.74 and MRR@10 from 0.79 to
  0.81 overall, and MRR@10 on the five no-diacritics questions from 0.12 to 0.29.
- **Restoring diacritics.** This helps much more. When those five questions are given with their
  diacritics, the reranked retriever goes from R@5 0.50 and MRR@10 0.44 to 0.90 and 1.00. So the
  query step restores diacritics and expands abbreviations before retrieval. On test set v1 it
  restored all five exactly, left the 45 accented questions unchanged and picked the right mode
  for 50 of 50.

### 5. Two levels of refusal

A gate refuses before any answer call when the dense top-1 cosine is below 0.579: the lowest
in-scope score on test set v1 (0.599) minus 0.02. It caught 4 of the 8 out-of-scope questions,
including both off-domain ones, and refused none of the 42 in-scope ones. Near-domain questions
(cashback, loyalty points, e-invoices, income tax on transfers) score like in-scope ones, up to
0.708. So the answer prompt adds a second level: answer only from the context, say what it does
not cover, and label the answer full, partial or none. The model refused all 8 out-of-scope
questions and answered all 42 in-scope ones. The threshold was picked on the same questions, so
the gate's figures are optimistic.

### 6. Rule-based checks with one repair

Code checks the model's output; no second model judges it. The checks:

- every [n] is in range;
- every quote is found word for word in its chunk, after normalization;
- every sentence with a number or a named provision carries a marker;
- every article a sentence names is held by a chunk it cites;
- every number (amounts, dates, durations, counts) is found in the cited chunks or the question.

A failed check gets one repair call with the list of problems. If the repair fails too, the
output with fewer problems is kept and the demo marks it as not verified; a broken repair once
replaced a good answer, which is why fewer problems wins.

Since check rules c2, a sentence that names no provision and whose numbers all come from the
question or today's date needs no marker ("Hôm nay là 12/12/2026", "không quy định trẻ 16
tuổi"). On the same saved outputs of test set v1:

| check rules | passing every check, first pass | after repair | repair calls needed |
|---|---|---|---|
| c1 | 0.76 | 0.86 | 11 |
| c2 (current) | 0.82 | 0.92 | 9 |

Under c2, the live pipeline would have skipped 2 of the 11 repair calls of the full run.

## Evaluation

Both evaluations use test set v1: 50 questions written for this project from the chunk texts,
with gold provisions, checked by hand. 42 are in scope (lookup, multi-hop, temporal, false
premise, no diacritics, partial) and 8 out of scope (6 near-domain, 2 off-domain). Retrieval ran
on a Kaggle T4; the answers ran on a laptop CPU with the Anthropic API.

Each report in `eval/reports/` records the commit it ran on (its `git` field). Those hashes
predate publication: the history was rewritten before the first push to set the commit author,
and `docs/commit-map.txt` maps each old hash to the published one.

Caveats:

- **The test set is small.** One question moves an in-scope metric by 0.024, and the bootstrap
  intervals below are wide.
- **The gate threshold was picked on the same 50 questions,** so its refusal figures are
  optimistic.
- **Answers vary a little between runs.** Claude Haiku 5.5 runs at its default sampling (the API
  accepts no temperature for it), so a rerun changes some answers, check results and RAGAS
  scores.
- **RAGAS:** its judge is the generator's model, and its prompts are in English while the data
  are Vietnamese (details under the RAGAS table).

<!-- retrieval-eval:start -->
### Retrieval evaluation (test set v1)

50 verified questions (42 in scope, 8 out of scope), run on Tesla T4; report `eval/reports/retrieval_20261212-115959.json`. Tables generated by `uv run python -m eval.summary <report> --readme`.

| config | index | mode | n | Hit@1 | Hit@5 | R@5 | R@10 | MRR@10 | nDCG@10 | total p50 ms | reranked pairs |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `dense` | structured | per-question | 42 | 0.57 | 0.81 | 0.71 | 0.80 | 0.68 | 0.68 | 20 | – |
| `bm25_syllable` | structured | per-question | 42 | 0.50 | 0.74 | 0.65 | 0.74 | 0.61 | 0.61 | 8 | – |
| `bm25_pyvi` | structured | per-question | 42 | 0.45 | 0.64 | 0.54 | 0.62 | 0.54 | 0.51 | 3 | – |
| `hybrid` | structured | per-question | 42 | 0.71 | 0.93 | 0.82 | 0.87 | 0.79 | 0.78 | 27 | – |
| `hybrid_noaccent` | structured | per-question | 42 | 0.74 | 0.93 | 0.82 | 0.89 | 0.81 | 0.80 | 27 | – |
| `hybrid_rerank` | structured | per-question | 42 | 0.67 | 0.88 | 0.79 | 0.83 | 0.75 | 0.74 | 6,408 | 50.5 |
| `hybrid_rerank_noaccent` | structured | per-question | 42 | 0.71 | 0.90 | 0.82 | 0.85 | 0.79 | 0.77 | 6,473 | 50.6 |
| `hybrid_noaccent@fixed` | fixed | per-question | 42 | 0.60 | 0.88 | 0.76 | 0.79 | 0.71 | 0.69 | 25 | – |
| `hybrid_noaccent@current` | structured | current | 42 | 0.76 | 0.93 | 0.79 | 0.86 | 0.82 | 0.79 | 28 | – |
| `hybrid_noaccent@all` | structured | all | 42 | 0.60 | 0.88 | 0.76 | 0.85 | 0.71 | 0.72 | 27 | – |
| `hybrid_rerank_noaccent@top20` | structured | per-question | 42 | 0.69 | 0.93 | 0.83 | 0.90 | 0.78 | 0.78 | 3,280 | 20 |
| `hybrid_rerank_noaccent@top10` | structured | per-question | 42 | 0.69 | 0.93 | 0.83 | 0.89 | 0.79 | 0.79 | 1,428 | 10 |
| `hybrid_rerank_noaccent@top10_len512` | structured | per-question | 42 | 0.74 | 0.93 | 0.83 | 0.89 | 0.82 | 0.80 | 1,055 | 10 |
| `hybrid_rerank_noaccent@accented_oracle` | structured | per-question | 42 | 0.79 | 0.95 | 0.87 | 0.90 | 0.85 | 0.83 | 6,356 | 49.9 |

Best config: `hybrid_noaccent`; best config with the reranker: `hybrid_rerank_noaccent`.

Paired bootstrap, A − B over the in-scope questions (2,000 resamples, fixed seed):

| comparison | A − B | metric | difference | 95% interval | n |
|---|---|---|---|---|---|
| structured vs fixed | `hybrid_noaccent` − `hybrid_noaccent@fixed` | R@5 | +0.059 | [-0.036, +0.167] | 42 |
| structured vs fixed | `hybrid_noaccent` − `hybrid_noaccent@fixed` | MRR@10 | +0.096 | [-0.017, +0.209] | 42 |
| reranker gain | `hybrid_rerank_noaccent` − `hybrid_noaccent` | R@5 | +0.000 | [-0.083, +0.083] | 42 |
| reranker gain | `hybrid_rerank_noaccent` − `hybrid_noaccent` | MRR@10 | -0.020 | [-0.110, +0.068] | 42 |
| accent-aware vs accent-free BM25, reranked | `hybrid_rerank` − `hybrid_rerank_noaccent` | R@5 | -0.024 | [-0.071, +0.000] | 42 |
| accent-aware vs accent-free BM25, reranked | `hybrid_rerank` − `hybrid_rerank_noaccent` | MRR@10 | -0.040 | [-0.103, +0.000] | 42 |
<!-- retrieval-eval:end -->

<!-- answer-eval:start -->
### Answer evaluation (test set v1)

claude-haiku-5-5 (effort medium, prompts q1/a2) on `hybrid_noaccent` top 8, gate at a dense top-1 cosine of 0.579. 50 verified questions (42 in scope, 8 out of scope); every question is answered with the gate off and the gate's decision is recorded. The answers were rescored with check rules c2 (same model outputs, no new calls). Reports `eval/reports/answers_20261212-223529_rescored-c2.json` and `eval/reports/ragas_20261213-125514.json`; tables generated by `uv run python -m eval.answer_summary <answers> <ragas> --readme`.

| measure | value |
|---|---|
| diacritics restored, exact / character score | 1.00 / 1.00 (5 no_diacritics questions) |
| accented questions left unchanged | 45 of 45 |
| mode accuracy | 1.00 (50 questions) |
| out of scope refused: gate / model / either | 4 / 8 / 8 of 8 |
| in scope answered (full or partial) | 42 of 42 |
| partial questions labelled partial | 4 of 4 |
| statuses | answered 33, failed_checks 4, refused_by_model 8, repaired 5 |
| gold units in the 8 context chunks (recall) | 0.91 (42 questions) |

Rule-based checks (a failed check gets one repair call):

| check | first pass | after repair |
|---|---|---|
| quotes found in their chunk | 149/150 | 157/158 |
| markers in range | 212/212 | 216/216 |
| sentences with a number or provision that carry a marker | 127/134 | 133/135 |
| sentences exempt: numbers only from the question or today's date | 5 | 5 |
| article references held by a cited chunk | 91/92 | 92/93 |
| numbers found in the cited chunks or the question | 110/110 | 110/110 |
| answers passing every check | 0.82 | 0.92 |

RAGAS 0.4.4 on the 42 in-scope questions, judge claude-haiku-5-5 (effort low), bge-m3 embeddings:

| metric | all | lookup | multi_hop | temporal | false_premise | no_diacritics | partial |
|---|---|---|---|---|---|---|---|
| faithfulness | 0.86 | 0.89 | 0.84 | 0.91 | 0.88 | 0.85 | 0.74 |
| response relevancy | 0.63 | 0.76 | 0.68 | 0.69 | 0.60 | 0.32 | 0.43 |
| context precision (with reference) | 0.84 | 0.90 | 0.92 | 0.78 | 0.69 | 0.79 | 0.93 |
| context recall | 0.90 | 1.00 | 0.86 | 0.85 | 1.00 | 0.75 | 0.83 |
| factual correctness (F1) | 0.51 | 0.59 | 0.41 | 0.61 | 0.53 | 0.25 | 0.60 |
| questions | 42 | 12 | 8 | 8 | 5 | 5 | 4 |

> **Caveat.** RAGAS's built-in English prompts were kept: the questions, answers, contexts and references are Vietnamese, so the judge reads across languages, and response relevancy compares bge-m3 embeddings of questions the judge writes from the answer with the question as typed.
>
> The judge (Claude Haiku 5.5) is the same model as the generator, so its scores may favour the answers. Calibrating the judge against Claude Sonnet 5.5 comes in a later phase.
>
> RAGAS scored the answers of `answers_20261212-223529_rescored.json`, not the `answers_20261212-223529_rescored-c2.json` in the tables. 1 of its 42 answers differs from the ones shown now (q29); the others are the same.

- Latency p50 / p95: answer call 10.5 s / 18.0 s (thinking included), whole question 11.0 s / 31.0 s; retrieval on the laptop CPU 0.1 s / 0.4 s.
- Cost: answers $0.135 for 50 questions ($0.0027 per question, 61 calls); RAGAS $0.388 for 42 questions.
<!-- answer-eval:end -->

## Limitations and roadmap

**Limitations**

- Six documents. Nghị định 436/2026/NĐ-CP is flagged but not indexed, since only an image scan
  of it is published so far.
- Each question is answered on its own; there is no conversation memory.
- An answer takes about 11 s (p50), and about 30 s when a repair is needed. The demo shows
  progress steps instead of streaming.
- Answers over-hedge: 19 of the 38 in-scope answers that should be full are labelled partial,
  mostly because they add a sentence on what the documents do not cover.
- Appendix tables (Phụ lục 01 of 50/2024) lose their layout in the chunks, so the model cannot
  always tell which transaction type a group belongs to.
- RAGAS response relevancy reads the no-diacritics questions as typed (0.32 on that type).

**Next, with a held-out test set v2:** tune the partial-answer rule on questions that were not
used to write it, chunk appendix tables by row group or one row per line, and give RAGAS the
restored question.

**Later phases:**

- a LangGraph agent with tools, such as calculations on limits and fees;
- an MCP server for search and answers;
- a Qdrant or Milvus benchmark against FAISS;
- NLI-based hallucination detection;
- judge calibration against a stronger model (Claude Sonnet 5.5);
- QLoRA fine-tuning;
- serving with vLLM.

## How to run

This needs [uv](https://docs.astral.sh/uv/), which installs Python 3.11 if needed, and an
Anthropic API key. The commands work in PowerShell and in a POSIX shell.

**Install and configure**

```bash
uv sync
cp .env.example .env    # PowerShell: Copy-Item .env.example .env
```

Then put your key in `LLM_API_KEY` in `.env`. The other variables have defaults;
`DEMO_SPEND_CAP` caps the demo's spending.

**Build the data and the index.** The six source PDFs are committed in `data/raw/` (their
official URLs and checksums are in `data/metadata.yaml`); the extracted text, chunks and indexes
are not.

```bash
uv run python -m ingestion.extract
uv run python -m ingestion.legal_parser
uv run python -m ingestion.chunking
uv run python -m ingestion.build_index
```

The first index build downloads bge-m3 (about 2.3 GB) and embeds about 630 chunks. It runs on a
CPU and is faster on a GPU. The full retrieval evaluation runs on a Kaggle T4 through
`eval/kaggle_job.py`; the steps are in `CLAUDE.md`.

**Ask a question**

```bash
uv run python -m generation.answer "Một tháng chuyển tiền qua ví điện tử tối đa bao nhiêu?"
```

Add `--json` for the whole result, or `--mode all` for a before/after question.

**Run the demo**

```bash
uv run chainlit run app/ui.py
```

It opens http://localhost:8000 and listens on 127.0.0.1 only. The index and bge-m3 load at
startup, which takes up to a minute or two on a laptop. The demo takes no new question once the
usage ledger passes `DEMO_SPEND_CAP` (default $12), or after 30 questions in a session.

**Tests and evaluation**

```bash
uv run pytest -q
uv run ruff check .
uv run python -m eval.answer_eval        # dry run: 5 questions, a few cents
uv run python -m generation.usage        # API spending so far
uv run python scripts/record_demo.py     # re-record docs/demo.gif, a few cents
```

## Repository layout

```text
data/        metadata.yaml (documents, dates, status, official URLs), raw/ (the source PDFs)
ingestion/   download, PDF text extraction, legal-structure parser, chunking, index build
retrieval/   bge-m3 embedder, BM25, hybrid retriever, reranker, FAISS store
generation/  settings, model factory, usage ledger, query step, prompts, answer pipeline
guardrails/  legal references, citation check, number check
eval/        test set, retrieval, answer and RAGAS evaluations, reports/
app/         the Chainlit demo (ui.py) and its logic (demo.py)
scripts/     record_demo.py (docs/demo.gif)
tests/       unit tests with fake models and a tiny index, no network
```

## Disclaimer

This is a portfolio project. Its answers are information drawn from the legal texts listed
above, not legal advice, and they may be incomplete, wrong or out of date. It is not affiliated
with or endorsed by any bank, e-wallet or payment service provider, nor by the State Bank of
Vietnam or any government body.

## License

The code is released under the MIT License (see `LICENSE`). The legal texts in `data/raw/` are
official Vietnamese legal documents (*văn bản quy phạm pháp luật*) published by the Government
and the Official Gazette. They are not covered by that license and, under Article 15 of Vietnam's
Law on Intellectual Property, are not subject to copyright.
