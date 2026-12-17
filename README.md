# vn-payment-assistant

A Vietnamese question-answering assistant for e-wallet and digital-payment users, grounded in
official Vietnamese legal texts. Users ask in everyday Vietnamese, with or without diacritics.
Every claim in an answer carries an [n] marker that opens the quoted legal text. Rule-based checks
verify each quote, cited provision and number against the sources, and the assistant refuses
questions the documents do not cover.

A portfolio project. Phase 1 built the core: retrieval, cited answers, guardrails, evaluation and
a local demo. Phase 2, in progress, adds an agent and an MCP server. The agent routes each
question, computes installments, savings interest and wallet limits with tools, and fetches
related provisions in one corrective step.

![The demo answers five questions with the agent: a limit check typed without diacritics, computed with a tool; an installment, computed with a tool; a transfer's type and how it must be confirmed, from two appendix tables; which ID papers opened a wallet before and now; and an out-of-scope refusal](docs/demo.gif)

*The Chainlit demo (`uv run chainlit run app/ui.py`) answering with the agent, recorded with
`scripts/record_demo.py`; waiting time is cut. Its steps show the route, the passages the agent
added and the tool calls.*

## Key results

Phase 1's one-pass pipeline (retrieve once, then answer), on two test sets written for this
project; read them with the [caveats](#evaluation).

- **v1 (development set):** 50 questions, 42 in scope and 8 out of scope. Prompts, chunking and the
  gate were tuned on it.
- **v2 (held out):** 20 questions, 17 in scope and 3 out of scope. They were drafted by Claude Code
  from the chunk texts and reviewed one by one against their gold texts by a separate Claude
  session acting as reviewer, with deterministic checks, and the author approved the verdicts, all
  before any result on them existed. They were then run once per configuration. Nothing was
  changed because of a v2 result.

| measure | v1 (development) | v2 (held out) |
|---|---|---|
| retrieval, `hybrid_noaccent` without a reranker: Hit@5 / R@5 / MRR@10 | 0.90 / 0.83 / 0.83 | 0.88 / 0.68 / 0.68 |
| out-of-scope questions refused | 8 of 8 (4 by the retrieval gate, before any answer call) | 3 of 3 (all by the gate) |
| in-scope questions answered; partial ones labelled partial | 42 of 42; 4 of 4 | 17 of 17, but the gate would have refused 1; 2 of 2 |
| answers that should be full but are labelled partial | 11 of 38 | 7 of 15 (in each, a gold provision was missing from the context) |
| answers passing every rule-based check: first pass / after at most one repair | 0.84 / 0.96 | 0.85 / 1.00 |
| RAGAS faithfulness / context recall (the judge is the generator's model) | 0.85 / 0.88 | 0.84 / 0.69 |
| latency of a whole question, p50 / p95 (retrieval on a laptop CPU: 0.2–0.3 s of it) | 10.2 s / 19.9 s | 12.4 s / 30.0 s |
| API cost per question (Claude Haiku 5.5) | $0.0025 | $0.0028 |

The v1 answers ran with the query step's results already in its cache, so the v1 latency and
cost leave out the query call. On v2 that call took about 1.3 s (p50) and $0.0002 per question.

The agent, which answers by default since phase 2, is compared with this pipeline on the
development set in [Agent against the one-pass pipeline](#agent-against-the-one-pass-pipeline-development-set).
Its held-out results come at the end of phase 2.

## Example

An answer of the one-pass pipeline in phase 1 (test set v1, report
`eval/reports/answers_20261212-223529.json`):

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

The assistant answers with an agent, a LangGraph graph (`generation/agent.py`):

```mermaid
flowchart TD
    Q["Question in Vietnamese, diacritics optional"] --> U["Understand: Claude Haiku 5.5, effort low, cached<br/>restore diacritics, expand abbreviations,<br/>pick the mode, the route and the tool"]
    U -- "out of scope" --> RR["Refusal, no answer call"]
    U -- "installment or savings interest" --> T["Tool calls, at most 3<br/>calc_installment, calc_savings_interest, check_limit"]
    U -- "documents, or a limit check" --> R["Hybrid retrieval, top 8 chunks<br/>bge-m3 on FAISS + BM25 on syllables and bigrams,<br/>reciprocal rank fusion"]
    R --> G{"Documents route:<br/>dense top-1 cosine at least 0.503?"}
    G -- no --> RG["Refusal, no answer call"]
    G -- "yes, or a limit check" --> C["Corrective step, one round, at most 6 passages:<br/>Phụ lục 02/04 rows for the types a Phụ lục 01/03 row names,<br/>clauses the top chunks refer to,<br/>a graded follow-up search (documents route)"]
    C -- "limit check" --> T
    C -- documents --> A
    T --> A["Answer call: Claude Haiku 5.5, effort medium<br/>[n] markers, word-for-word quotes, tool results,<br/>answerability full / partial / none"]
    A --> N{"Answerability none?"}
    N -- yes --> RM["Refusal from the content"]
    N -- no --> K{"Rule-based checks<br/>markers, quotes, cited articles, numbers"}
    K -- pass --> OK["Answer and source list built by code"]
    K -- fail --> REP["One repair call with the problems found"]
    REP --> K2{"Checks again"}
    K2 -- pass --> OK
    K2 -- fail --> F["The output with fewer problems,<br/>shown as not verified"]
```

1. **Understand.** One Claude Haiku 5.5 call (effort low, cached in SQLite) restores diacritics,
   expands common abbreviations (ck, tk, vdt, …), picks the mode (current rules, or all versions
   for questions about what applied before a change) and routes the question: to the documents,
   to a calculation and its tool, or out of scope. An out-of-scope question is refused here,
   with no answer call.
2. **Retrieval.** bge-m3 embeddings on FAISS and BM25 over syllables and syllable bigrams, with an
   accent-free BM25 index for queries without diacritics, fused by reciprocal rank fusion. The
   model gets the top 8 chunks, each with a status line built from the metadata: in force,
   repealed, not yet in force, or about to be amended. Installment and savings questions skip
   it: they need only their tool.
3. **Gate.** On the documents route, a question whose best dense match scores below 0.503 is
   refused without an answer call. With the router in front it is a safety net: on the
   development set it refused no in-scope question, and the out-of-scope ones were refused by
   the router or the model.
4. **Corrective step.** One round adds at most 6 passages:
   - **appendix links:** when the question asks how a transaction must be confirmed, a Phụ lục 01
     or 03 row (which type the transaction is) brings the Phụ lục 02 or 04 rows of the types it
     names (how each type is confirmed), the second hop one retrieval rarely made;
   - **reference links:** clauses of the same document that the top 3 chunks refer to, fetched
     with the `get_article` tool;
   - **a graded follow-up** on the documents route: one Claude Haiku 5.5 call judges whether the
     passages answer the question and, when they do not, one more search adds up to 2 chunks.
5. **Tools.** On the calculation route the model calls `calc_installment`,
   `calc_savings_interest` or `check_limit`, at most 3 times. The tools are pure functions with
   JSON in and out (contracts in `docs/tools.md`); each result enters the context with a source
   line. The answer names the method or the convention it used and cites no provision for the
   arithmetic.
6. **Answer.** Claude Haiku 5.5 (effort medium) answers only from the numbered passages and the
   tool results, puts [n] after each claim, copies a word-for-word quote from each cited passage
   and labels the answer full, partial or none. It says what the documents do not cover only for
   parts of the question itself, and labels the answer partial only when such a part is left
   unanswered (prompt a3t: a3, see
   [design decision 8](#8-a-rule-against-over-hedging-tested-on-held-out-questions), plus the
   tool rules). It corrects a false premise first and gives both versions, with their dates, for
   before/after questions. The source list under the answer is built by code from chunk
   metadata and the tool calls, never by the model.
7. **Checks and one repair.** See [design decision 6](#6-rule-based-checks-with-one-repair); a
   number from a tool result counts like one from the question.

The one-pass pipeline of phase 1 (retrieve once, a gate at 0.579, answer, checks) stays
available: `--pipeline classic` on the command line and a setting in the demo. The
[evaluation](#evaluation) tables below are its own, except the
[comparison with the agent](#agent-against-the-one-pass-pipeline-development-set).

Every chat model comes from one factory (`generation/llm.py`). Claude Haiku 5.5 rejects
non-default sampling parameters, so none are sent; the factory can also point at an
OpenAI-compatible server such as vLLM. The corrective step is `generation/corrective.py` and the
tools are in `tools/`. `generation.answer.answer_question()` runs the agent or the one-pass
pipeline, and the demo (`app/ui.py`) shows the stages as steps.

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
breadcrumb: document > chapter > section > article. It was compared with fixed windows of about
1,200 characters over the same texts, using the same retriever:

| test set | R@5, structured vs fixed | MRR@10, structured vs fixed | paired bootstrap, R@5 | paired bootstrap, MRR@10 |
|---|---|---|---|---|
| v1, 42 in scope | 0.83 vs 0.75 | 0.83 vs 0.72 | +0.083 [+0.000, +0.179] | +0.103 [−0.004, +0.209] |
| v2, 17 in scope, held out | 0.68 vs 0.63 | 0.68 vs 0.69 | +0.049 [−0.098, +0.216] | −0.007 [−0.232, +0.212] |

On the held-out questions the difference shrinks to nothing measurable. The deciding reason is
that a chunk is a citable unit: an [n] points to an article and clause, and the citation check
can test the article that a sentence names.

### 2. No reranker

bge-reranker-v2-m3 over the fused candidates adds nothing measurable on test set v1: R@5
+0.000 [−0.083, +0.083] and MRR@10 −0.020 [−0.110, +0.068], reranked minus not (measured on a
T4 before the table change of decision 7; the later runs leave the reranker out). It would also
be by far the slowest stage. On the laptop CPU (an i5-1240P) it takes 79–94 s per question over
all ~50 candidates, and still 19.5–24.0 s for the top 10 at 512 tokens. Retrieval without it
takes 0.12 s (p50). On a T4 GPU it takes 6.4 s and 1.0 s. It stays available as an option
(`--rerank`).

### 3. BM25 on syllables and syllable bigrams

Vietnamese words are often two or three syllables ("ví điện tử"). BM25 over syllables plus
adjacent-syllable bigrams beat word segmentation with pyvi: R@5 0.65 against 0.54 and MRR@10
0.61 against 0.54, BM25 alone on test set v1 (before the table change). pyvi was dropped.

### 4. Accent-free routing and diacritic restoration

Many users type without diacritics ("vdt co dc ck …"). Two measures:

- **Accent-free routing.** BM25 has a second, accent-free index, and a query without diacritics
  goes to it. In hybrid retrieval on test set v1 this raises Hit@1 from 0.76 to 0.79 and MRR@10
  from 0.81 to 0.83 overall, and MRR@10 on the five no-diacritics questions from 0.12 to 0.27. On
  the two no-diacritics questions of the held-out test set v2, R@5 goes from 0.00 to 0.75.
- **Restoring diacritics.** This helps much more. When the five v1 questions are given with their
  diacritics, the reranked retriever goes from R@5 0.50 and MRR@10 0.44 to 0.90 and 1.00. So the
  query step restores diacritics and expands abbreviations before retrieval. It restored all
  seven no-diacritics questions of both test sets exactly, left the 63 accented ones unchanged
  and picked the right mode for all 70.

### 5. Two levels of refusal

A gate refuses before any answer call when the dense top-1 cosine is below 0.579: the lowest
in-scope score on test set v1 (0.599) minus 0.02. It caught 4 of the 8 out-of-scope questions,
including both off-domain ones, and refused none of the 42 in-scope ones. Near-domain questions
(cashback, loyalty points, e-invoices, income tax on transfers) score like in-scope ones, up to
0.708. So the answer prompt adds a second level: answer only from the context, say what it does
not cover, and label the answer full, partial or none. The model refused all 8 out-of-scope
questions and answered all 42 in-scope ones. The threshold was picked on the same questions, so
the gate's figures are optimistic.

The held-out test set v2 shows the cost of that. The gate refused its 3 out-of-scope questions,
whose top-1 scores were 0.522–0.557. It would also have refused an in-scope question about using
a banking app on a rooted phone: its top-1 chunk was the right clause, but it scored 0.568. The
evaluation answers every question with the gate off and records the gate's decision, so this
answer was scored. In the demo the question would be refused. The threshold stays at 0.579,
because v2 results change nothing; a threshold for the next phase needs more questions near the
boundary.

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
tuổi"). Both rule sets were run on the same saved outputs: those of Task 5's full run on test set
v1, with prompt a2 and before the table change of decision 7 (report
`eval/reports/answers_20261212-223529.json`):

| check rules | passing every check, first pass | after repair | repair calls needed |
|---|---|---|---|
| c1 | 0.76 | 0.86 | 11 |
| c2 (current) | 0.82 | 0.92 | 9 |

Under c2, the live pipeline would have skipped 2 of the 11 repair calls of the full run. With
prompt a3 on the current chunks, c2 passes 0.84 on the first pass and 0.96 after repair (see
[Key results](#key-results)).

### 7. Tables rendered by row

Phụ lục 01–04 of Circular 50/2024 are ruled tables:

- **Phụ lục 01** gives each group of online transactions (Nhóm I.1–II.3) a row, with one cell per
  transaction type A–D.
- **Phụ lục 02** gives each type's minimum confirmation method, for individual and for
  organisational customers.
- **Phụ lục 03–04** do the same for online card payments (types E–G).

In the plain-text extract a cell lost its column. A chunk said which transactions a group covers,
but not which type a condition belongs to. In Task 5 the model hedged on all three v1 questions
that ask for a type (q23, q36, q39).

**The fix.**
- The extractor reads the cell grid with PyMuPDF. Each cell's text comes from the same span
  renderer as the body, so subscripts such as Tksth and footnote marks survive.
- Each row is rendered as one line per labelled cell ("Nhóm I.3 – Giao dịch loại C: …"). An empty
  cell reads "(để trống)".
- Each appendix is chunked by row: one chunk per group in Phụ lục 01, one per type in Phụ lục 02
  and 04, and one for Phụ lục 03's single row (15 chunks).
- A chunk holds, in this order: its row, the appendix's intro line, its application dates and the
  legend entries the row uses.
- 2 of the 15 chunks are longer than bge-m3's 1,024 tokens (1,348 and 1,474 tokens). Because of
  the order, only legend text falls outside the vector, and BM25 and the model read the whole
  chunk.

**Before → after on test set v1** (`hybrid_noaccent`, no reranker). The gold of the four appendix
questions was rewritten for the new chunks, so that group compares the same evidence split two
ways:

| questions | Hit@5 | R@5 | MRR@10 |
|---|---|---|---|
| the 4 appendix questions | 1.00 → 0.50 | 0.50 → 0.38 | 0.48 → 0.38 |
| the other 38 in-scope questions | 0.92 → 0.95 | 0.85 → 0.88 | 0.84 → 0.87 |

- **What improved.** Prompt a2 was held fixed: Task 5's run on the old chunks against a run on the
  new ones. Two of the three type questions now name the right type; none did before.
  - q23 (Nhóm I.3): type C if the day's total G + T is at most 1.5 billion đồng, else D.
  - q36 (Nhóm I.1): type A.
- **What did not: the second hop.** The confirmation methods are in the Phụ lục 02 type chunks.
  Those rank below the Phụ lục 01 groups and the articles on OTP.
  - q23 and q36 name the type without its method; q36 even says type A has no minimum method.
  - q39 does not find its group, because Nhóm I.2 was not retrieved. It reasons from Nhóm I.3
    instead.
- **The other questions did not get worse.** On the other 38, the paired bootstrap of R@5 is
  +0.026 [+0.000, +0.079]. Three questions moved up; one gold unit moved from rank 9 to 10.
- **Held out.** On test set v2 the five appendix questions reach Hit@5 0.80 and R@5 0.53; the other
  12 questions reach 0.92 and 0.74. In all four that need a method, the Phụ lục 02 or 04 chunk is
  missing from the top 10. The second-hop weakness holds out of sample.

### 8. A rule against over-hedging, tested on held-out questions

In Task 5, 19 of the 38 in-scope v1 answers that should be full were labelled partial. Most added
a sentence on what the documents do not cover. Prompt a3 adds one generic rule to a2:

- say what the documents do not cover only for parts of the question itself;
- label an answer partial only when such a part is left unanswered.

a3 was developed on v1. Answers vary between runs, so a decision rule was fixed before the full
runs. a3 would replace a2 only if all of these held:

- at least 5 fewer partial labels on those 38 questions;
- more flips from partial to full than back;
- no loss on the partial and out-of-scope questions;
- at most one more answer failing the checks;
- an answer call at most 20% slower.

| | v1, a2 | v1, a3 | v2 held out, a2 | v2 held out, a3 |
|---|---|---|---|---|
| should be full but labelled partial | 18 of 38 | 11 of 38 | 10 of 15 | 7 of 15 |
| … among those with every gold provision in the context | 12 of 31 | 5 of 31 | 2 of 6 | 0 of 6 |
| flips, partial → full / full → partial | | 9 / 2 | | 3 / 0 |
| partial questions labelled partial | 4 of 4 | 4 of 4 | 2 of 2 | 2 of 2 |
| out-of-scope questions refused by the model | 8 of 8 | 8 of 8 | 3 of 3 | 3 of 3 |
| answers passing every check after repair | 49 of 50 | 48 of 50 | 19 of 20 | 20 of 20 |
| answer call, p50 | 10.5 s | 9.5 s | 11.3 s | 9.8 s |

- **v1:** a3 met the rule and became the default.
- **v2, held out:** a3 again labels fewer answers partial. It loses no partial or out-of-scope
  question. The a2 run on v2 came after the a3 run and took the query step from the cache, so its
  cost per question in the v2 answer section leaves out the query call.
- **What remains:**
  - On v2, every remaining partial label comes from a question whose context missed a gold
    provision, so the label is honest about a gap in the retrieval.
  - On v1, 5 answers with a complete context are still labelled partial. That is the
    over-hedging left.

## Evaluation

Two test sets with gold provisions, both drafted for this project by Claude Code from the chunk
texts and reviewed one by one against their gold texts by a separate Claude session acting as
reviewer, with deterministic checks; the author approved the verdicts:

- **v1, the development set:** 50 questions. 42 are in scope (lookup, multi-hop, temporal, false
  premise, no diacritics, partial) and 8 out of scope (6 near-domain, 2 off-domain). Prompts,
  chunking and the gate threshold were tuned on it.
- **v2, held out:** 20 questions of the same types, 17 in scope and 3 out of scope. 5 of them need
  an appendix table. They were written after the last change to the chunks and checked before
  any result on them existed. Every configuration ran on them once, with no dry run, and nothing
  was changed because of a v2 result.

Retrieval and answers ran on a laptop CPU; the answers and RAGAS used the Anthropic API.

Each report in `eval/reports/` records the commit it ran on (its `git` field). The history was
rewritten before the first push to set the commit author. Only the 20 reports timestamped up to
2026-12-14 15:56 (the last is `demo_gif_20261214-155610.json`) carry hashes from before that
rewrite; `docs/commit-map.txt` maps each of them to the published one. The reports behind the
[Key results](#key-results), like every later report, carry published hashes.

Caveats:

- **The test sets are small.** One question moves an in-scope metric by 0.024 on v1 and by 0.059
  on v2, and the bootstrap intervals below are wide.
- **The gate threshold was picked on the 50 v1 questions,** so its v1 refusal figures are
  optimistic. On v2 it refused all 3 out-of-scope questions, but it would also have refused 1 of
  the 17 in-scope ones (see [design decision 5](#5-two-levels-of-refusal)).
- **Answers vary a little between runs.** Claude Haiku 5.5 runs at its default sampling (the API
  accepts no temperature for it), so a rerun changes some answers, check results and RAGAS
  scores.
- **RAGAS:** its judge is the generator's model, and its prompts are in English while the data
  are Vietnamese (details under the RAGAS table).

<!-- retrieval-eval:start -->
### Retrieval evaluation (test set v1)

50 verified questions (42 in scope, 8 out of scope), run on the laptop CPU; report `eval/reports/retrieval_20261214-210712.json`. Tables generated by `uv run python -m eval.summary <report> --readme`.

| config | index | mode | n | Hit@1 | Hit@5 | R@5 | R@10 | MRR@10 | nDCG@10 | total p50 ms | reranked pairs |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `dense` | structured | per-question | 42 | 0.57 | 0.79 | 0.69 | 0.80 | 0.68 | 0.68 | 130 | – |
| `bm25_syllable` | structured | per-question | 42 | 0.50 | 0.71 | 0.64 | 0.72 | 0.60 | 0.60 | 7 | – |
| `hybrid` | structured | per-question | 42 | 0.76 | 0.88 | 0.81 | 0.85 | 0.81 | 0.79 | 136 | – |
| `hybrid_noaccent` | structured | per-question | 42 | 0.79 | 0.90 | 0.83 | 0.87 | 0.83 | 0.81 | 138 | – |
| `hybrid_noaccent@fixed` | fixed | per-question | 42 | 0.64 | 0.86 | 0.75 | 0.78 | 0.72 | 0.69 | 137 | – |
| `hybrid_noaccent@current` | structured | current | 42 | 0.81 | 0.90 | 0.80 | 0.84 | 0.84 | 0.80 | 137 | – |
| `hybrid_noaccent@all` | structured | all | 42 | 0.62 | 0.83 | 0.75 | 0.85 | 0.72 | 0.72 | 136 | – |

Best config: `hybrid_noaccent`. The reranker configs were not run here: Task 4 showed they add nothing on test set v1 (design decision 2).

Paired bootstrap, A − B over the in-scope questions (2,000 resamples, fixed seed):

| comparison | A − B | metric | difference | 95% interval | n |
|---|---|---|---|---|---|
| structured vs fixed | `hybrid_noaccent` − `hybrid_noaccent@fixed` | R@5 | +0.083 | [+0.000, +0.179] | 42 |
| structured vs fixed | `hybrid_noaccent` − `hybrid_noaccent@fixed` | MRR@10 | +0.103 | [-0.004, +0.209] | 42 |
<!-- retrieval-eval:end -->

<!-- retrieval-eval-v2:start -->
### Retrieval evaluation (test set v2, held out)

20 verified questions (17 in scope, 3 out of scope), run on the laptop CPU; report `eval/reports/retrieval_20261214-210636.json`. Tables generated by `uv run python -m eval.summary <report> --readme`.

| config | index | mode | n | Hit@1 | Hit@5 | R@5 | R@10 | MRR@10 | nDCG@10 | total p50 ms | reranked pairs |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `dense` | structured | per-question | 17 | 0.47 | 0.65 | 0.49 | 0.55 | 0.57 | 0.49 | 135 | – |
| `bm25_syllable` | structured | per-question | 17 | 0.47 | 0.65 | 0.50 | 0.62 | 0.55 | 0.49 | 9 | – |
| `hybrid` | structured | per-question | 17 | 0.53 | 0.76 | 0.59 | 0.65 | 0.63 | 0.57 | 144 | – |
| `hybrid_noaccent` | structured | per-question | 17 | 0.53 | 0.88 | 0.68 | 0.74 | 0.68 | 0.62 | 150 | – |
| `hybrid_noaccent@fixed` | fixed | per-question | 17 | 0.59 | 0.82 | 0.63 | 0.69 | 0.69 | 0.62 | 145 | – |
| `hybrid_noaccent@current` | structured | current | 17 | 0.53 | 0.88 | 0.68 | 0.74 | 0.68 | 0.62 | 145 | – |
| `hybrid_noaccent@all` | structured | all | 17 | 0.47 | 0.82 | 0.66 | 0.74 | 0.64 | 0.61 | 144 | – |

Best config: `hybrid_noaccent`. The reranker configs were not run here: Task 4 showed they add nothing on test set v1 (design decision 2).

Paired bootstrap, A − B over the in-scope questions (2,000 resamples, fixed seed):

| comparison | A − B | metric | difference | 95% interval | n |
|---|---|---|---|---|---|
| structured vs fixed | `hybrid_noaccent` − `hybrid_noaccent@fixed` | R@5 | +0.049 | [-0.098, +0.216] | 17 |
| structured vs fixed | `hybrid_noaccent` − `hybrid_noaccent@fixed` | MRR@10 | -0.007 | [-0.232, +0.212] | 17 |

Held out: test set v2 was written and verified before any result on it existed; each configuration ran on it once, and nothing was changed because of a result on it.
<!-- retrieval-eval-v2:end -->

<!-- answer-eval:start -->
### Answer evaluation, one-pass pipeline (test set v1)

The one-pass pipeline: claude-haiku-5-5 (effort medium, prompts q1/a3) on `hybrid_noaccent` top 8, gate at a dense top-1 cosine of 0.579. 50 verified questions (42 in scope, 8 out of scope); every question is answered with the gate off and the gate's decision is recorded. The answers were rescored with check rules c2 against the verified test set (same model outputs, no new calls). Reports `eval/reports/answers_20261214-204619_verified.json` and `eval/reports/ragas_20261216-114152.json`; tables generated by `uv run python -m eval.answer_summary <answers> <ragas> --readme`.

| measure | value |
|---|---|
| diacritics restored, exact / character score | 1.00 / 1.00 (5 no_diacritics questions) |
| accented questions left unchanged | 45 of 45 |
| mode accuracy | 1.00 (50 questions) |
| out of scope refused: gate / model / either | 4 / 8 / 8 of 8 |
| in scope answered (full or partial) | 42 of 42 |
| partial questions labelled partial | 4 of 4 |
| statuses | answered 35, failed_checks 1, refused_by_model 8, repaired 6 |
| gold units in the 8 context chunks (recall) | 0.90 (42 questions) |

Rule-based checks (a failed check gets one repair call):

| check | first pass | after repair |
|---|---|---|
| quotes found in their chunk | 143/146 | 148/149 |
| markers in range | 206/206 | 212/212 |
| sentences with a number or provision that carry a marker | 113/118 | 120/120 |
| sentences exempt: numbers only from the question or today's date | 4 | 4 |
| article references held by a cited chunk | 84/84 | 93/93 |
| numbers found in the cited chunks or the question | 95/96 | 94/95 |
| answers passing every check | 0.84 | 0.96 |

RAGAS 0.4.4 on the 42 in-scope questions, judge claude-haiku-5-5 (effort low), bge-m3 embeddings:

| metric | all | lookup | multi_hop | temporal | false_premise | no_diacritics | partial |
|---|---|---|---|---|---|---|---|
| faithfulness | 0.85 | 0.87 | 0.85 | 0.83 | 0.78 | 0.93 | 0.81 |
| response relevancy | 0.75 | 0.78 | 0.68 | 0.69 | 0.76 | 0.79 | 0.85 |
| context precision (with reference) | 0.84 | 0.95 | 0.86 | 0.79 | 0.80 | 0.74 | 0.80 |
| context recall | 0.88 | 1.00 | 0.88 | 0.85 | 0.82 | 0.78 | 0.81 |
| factual correctness (F1) | 0.53 | 0.63 | 0.41 | 0.65 | 0.59 | 0.20 | 0.60 |
| questions | 42 | 12 | 8 | 8 | 5 | 5 | 4 |

> **Caveat.** RAGAS's built-in English prompts were kept: the questions, answers, contexts and references are Vietnamese, so the judge reads across languages, and response relevancy compares bge-m3 embeddings of questions the judge writes from the answer with the question as asked (the restored query when the user typed without diacritics).
>
> The judge (Claude Haiku 5.5) is the same model as the generator, so its scores may favour the answers. Calibrating the judge against Claude Sonnet 5.5 comes in a later phase.

- Latency p50 / p95: answer call 9.5 s / 16.9 s (thinking included), whole question 10.2 s / 19.9 s; retrieval on the laptop CPU 0.2 s / 1.2 s.
- Cost: answers $0.123 for 50 questions ($0.0025 per question, 57 calls); RAGAS $0.392 for 42 questions.
<!-- answer-eval:end -->

<!-- answer-eval-v2:start -->
### Answer evaluation, one-pass pipeline (test set v2, held out)

The one-pass pipeline: claude-haiku-5-5 (effort medium, prompts q1/a3) on `hybrid_noaccent` top 8, gate at a dense top-1 cosine of 0.579. 20 verified questions (17 in scope, 3 out of scope); every question is answered with the gate off and the gate's decision is recorded. Reports `eval/reports/answers_20261216-113512.json` and `eval/reports/ragas_20261216-114945.json`; tables generated by `uv run python -m eval.answer_summary <answers> <ragas> --readme`.

| measure | value |
|---|---|
| diacritics restored, exact / character score | 1.00 / 1.00 (2 no_diacritics questions) |
| accented questions left unchanged | 18 of 18 |
| mode accuracy | 1.00 (20 questions) |
| out of scope refused: gate / model / either | 3 / 3 / 3 of 3 |
| in scope answered (full or partial) | 17 of 17 |
| partial questions labelled partial | 2 of 2 |
| statuses | answered 14, refused_by_model 3, repaired 3 |
| gold units in the 8 context chunks (recall) | 0.65 (17 questions) |

Rule-based checks (a failed check gets one repair call):

| check | first pass | after repair |
|---|---|---|
| quotes found in their chunk | 58/58 | 60/60 |
| markers in range | 75/75 | 77/77 |
| sentences with a number or provision that carry a marker | 48/51 | 50/50 |
| sentences exempt: numbers only from the question or today's date | 1 | 1 |
| article references held by a cited chunk | 38/38 | 39/39 |
| numbers found in the cited chunks or the question | 42/42 | 44/44 |
| answers passing every check | 0.85 | 1.00 |

RAGAS 0.4.4 on the 17 in-scope questions, judge claude-haiku-5-5 (effort low), bge-m3 embeddings:

| metric | all | lookup | multi_hop | temporal | false_premise | no_diacritics | partial |
|---|---|---|---|---|---|---|---|
| faithfulness | 0.84 | 0.89 | 0.77 | 0.83 | 0.94 | 0.69 | 0.91 |
| response relevancy | 0.79 | 0.79 | 0.82 | 0.83 | 0.74 | 0.69 | 0.79 |
| context precision (with reference) | 0.73 | 0.77 | 0.81 | 0.85 | 0.17 | 0.80 | 0.83 |
| context recall | 0.69 | 0.80 | 0.68 | 0.93 | 0.17 | 0.50 | 0.75 |
| factual correctness (F1) | 0.45 | 0.43 | 0.32 | 0.67 | 0.32 | 0.30 | 0.66 |
| questions | 17 | 5 | 3 | 3 | 2 | 2 | 2 |

> **Caveat.** RAGAS's built-in English prompts were kept: the questions, answers, contexts and references are Vietnamese, so the judge reads across languages, and response relevancy compares bge-m3 embeddings of questions the judge writes from the answer with the question as asked (the restored query when the user typed without diacritics).
>
> The judge (Claude Haiku 5.5) is the same model as the generator, so its scores may favour the answers. Calibrating the judge against Claude Sonnet 5.5 comes in a later phase.

- Latency p50 / p95: answer call 9.8 s / 15.2 s (thinking included), whole question 12.4 s / 30.0 s; retrieval on the laptop CPU 0.3 s / 0.8 s.
- Cost: answers $0.057 for 20 questions ($0.0028 per question, 43 calls); RAGAS $0.157 for 17 questions.

Prompt a3 against prompt a2 on the same questions, each run once (`eval/reports/answers_20261216-113745.json`, `eval/reports/ragas_20261216-115352.json`):

| measure | prompt a3 | prompt a2 |
|---|---|---|
| answers labelled partial, in-scope questions that are not of type partial | 7 of 15 | 10 of 15 |
| partial questions labelled partial | 2 of 2 | 2 of 2 |
| out of scope refused: model / either | 3 / 3 of 3 | 3 / 3 of 3 |
| answers passing every check: first pass / after repair | 0.85 / 1.00 | 0.85 / 0.95 |
| RAGAS: faithfulness / response relevancy / context precision (with reference) / context recall / factual correctness (F1) | 0.84 / 0.79 / 0.73 / 0.69 / 0.45 | 0.84 / 0.69 / 0.68 / 0.68 / 0.49 |
| answer call p50 | 9.8 s | 11.3 s |
| cost per question | $0.0028 | $0.0027 |

Held out: test set v2 was written and verified before any result on it existed; each configuration ran on it once, and nothing was changed because of a result on it.
<!-- answer-eval-v2:end -->

### Agent against the one-pass pipeline (development set)

These are results on the questions the agent was designed and tuned on: the development set (v1,
v2 and p2, 140 questions: 121 in scope, 19 out of scope). p2 (70 questions) was written for what
phase 2 tunes: calculations, questions near the gate, false premises, multi-hop and temporal
questions. The held-out results, on test set v3, come at the end of phase 2.

The agent ran once on the 140 questions; the one-pass pipeline's figures join its runs on v1 and
v2 (phase 1) and on p2. Every run had 4 requests in parallel, with retrieval on a laptop CPU,
and every answer is checked under the same rules:

- **one-pass pipeline,** prompt a3: `answers_20261214-204619_rescored-c3.json` (v1),
  `answers_20261216-113512_rescored-c3.json` (v2) and `answers_20261217-112231.json` (p2); RAGAS
  `ragas_20261216-114152.json`, `ragas_20261216-114945.json` and `ragas_20261217-114332.json`;
- **agent ag1,** the agent that answers: `answers_20261217-113029.json`; RAGAS
  `ragas_20261217-115525.json`.

The rule was fixed before the full runs (`eval/agent_decision.py`, report
`decision_20261217-121833.json`), and every criterion holds:

| # | criterion | one-pass pipeline | agent ag1 |
|---|---|---|---|
| 1 | calculations right ≥ 16 of 20, and tool calls right ≥ 16 | 2 | 20; tool calls 20 |
| 2 | Phụ lục 02/04 gold in the final context ≥ 10 of 13, and recall@8 of the gold units ≥ the one-pass pipeline's | 5; 0.814 | 12; 0.887 |
| 3 | in-scope questions refused, and "should be full" answers labelled partial, each ≤ the one-pass pipeline's | 19; 34 | 1; 22 |
| 4 | out-of-scope questions refused (of 19) ≥ the one-pass pipeline's | 19 | 19 |
| 5 | checks passed after a repair, on the 102 in-scope questions both answered, ≥ the one-pass pipeline's − 2 | 98 | 97 |
| 6 | route accuracy ≥ 0.90 | – | 0.964 |
| 7 | cost per question ≤ 2× the one-pass pipeline's, and p50 latency ≤ 1.5× (both without the query step) | $0.00263; 10.3 s | $0.00341 (1.30×); 13.2 s (1.28×) |
| 8 | RAGAS faithfulness and factual correctness ≥ the one-pass pipeline's − 0.05, on the 121 both scored | 0.815; 0.445 | 0.828; 0.547 |

- **Calculations:** the one-pass pipeline refused the 12 installment and savings questions and
  got 2 of the 8 limit checks right. A calculation counts as right when the answer states the
  amount the question asks for.
- **RAGAS:** the gain comes almost entirely from the 20 calculation questions. On the other 101,
  faithfulness and context precision are a little lower for the agent (0.832 against 0.849,
  0.725 against 0.758), with more passages in the context, not all of them relevant; context
  recall and factual correctness are higher (0.906 against 0.834, 0.529 against 0.495).
- **Cost and latency** leave out the query step, whose cache state differed between the runs.
  The agent's p95 is 29.4 s.

**Three fixes tested, none shipped.** Phase 2 then tested fixes for three weaknesses of ag1 on the
same 140 questions, under a rule fixed before the runs: every criterion above must still hold,
and none may get worse than ag1's by more than one question. The weaknesses: p2-52, the one
in-scope refusal (appendix links for card payments and reference links filled all 6 slots, so
the follow-up search never ran); answers that say the documents do not regulate something the
retrieved passages merely lack; and 10 of the 20 calculation answers needing a repair for a
number the model worked out itself.

- **ag2** (`answers_20261217-180022.json`): links only from the appendix rows that fit the
  question, with one slot kept for the follow-up; a refusal wording that names what the passages
  lack; tool results that also state those derived values. It answered p2-52 and cut the
  calculation repairs to 2 and the "documents do not regulate" sentences from 42 to 3, but
  labelled 33 full answers partial (limit 23).
- **ag3** (`answers_20261217-190617.json`): ag2 with ag1's answer prompt. It labelled 24 partial,
  p2-52 among them (refused under ag1, answered partial).

Every other condition held for both. Neither ships (`fix_decision_20261217-190602.json`,
`fix_decision_20261217-191627.json`), so the table above stays ag1's. The partial label also
varies between runs: of the 12 answers ag3 labelled partial and ag1 did not, 9 are on questions
the fixes do not change, and 10 answers went the other way.

## Limitations and roadmap

**Limitations**

- Six documents. Nghị định 436/2026/NĐ-CP is flagged but not indexed, since only an image scan
  of it is published so far.
- Each question is answered on its own; there is no conversation memory.
- **The agent was designed and tuned on the development set,** and every agent figure in this
  README comes from it. Its held-out results come at the end of phase 2.
- **Latency:** on the development set the agent takes 13.2 s a question at the median and 29.4 s
  at the 95th percentile, leaving out the query step. The demo shows progress steps instead of
  streaming.
- **Appendix links follow every row named.** A transaction's type comes from Phụ lục 01 and its
  confirmation method from Phụ lục 02 or 04. The links bring the method for 12 of the 13
  development questions that need it (one retrieval: 5); the one they miss, v2-12, never
  retrieves its Phụ lục 01 row. On p2-52, a bank transfer, they added card-payment rows, which
  with the reference links filled all 6 slots: the follow-up search never ran, and the model
  refused.
- **Refusal wording.** When the retrieved passages lack an answer, the agent sometimes says the
  documents do not regulate the point (42 such sentences in its development run), though the
  search may only have missed it. A prompt that says "not found in the retrieved passages"
  instead cut them to 3 but labelled too many full answers partial, so it was not shipped.
- **Over-hedging:** 22 development answers that should be full are labelled partial (the
  one-pass pipeline: 34), and this count varies by several questions between runs.
- **Calculation answers often need a repair:** 10 of the 20 in development, for a number the
  model worked out itself (a monthly rate, 12 or 365, a rounding difference) that the checks do
  not find in the tool result. All 20 pass after the repair.
- **The gates were tuned on the questions they are measured on.** The agent's (0.503, on the
  development set) would refuse about 1% of new in-scope questions by leave-one-out (1 of 101),
  and it catches none of the out-of-scope questions that reach it: the router refuses 14 of the
  19 and the model the other 5. The one-pass pipeline's (0.579, on v1) would refuse one in-scope
  question of v2 (top-1 score 0.568).
- **Two appendix chunks exceed bge-m3's 1,024 tokens** (Nhóm I.3 and II.2 of Phụ lục 01). Only
  their legend text falls outside the vector.

**Next, in phase 2:**

- the end-of-phase evaluation on the held-out test set v3;
- a Qdrant or Milvus benchmark against FAISS;
- NLI-based hallucination detection;
- judge calibration against a stronger model (Claude Sonnet 5.5).

**Later phases:**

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
CPU and is faster on a GPU. The retrieval evaluation without the reranker takes a few minutes on
a laptop CPU:

```bash
uv run python -m eval.retrieval --configs dense,bm25_syllable,hybrid,hybrid_noaccent,best@fixed,best@current,best@all --device cpu
```

Add `--testset eval/testset/questions_v2.jsonl` for test set v2. The configurations with the
reranker need a GPU; they run on a Kaggle T4 through `eval/kaggle_job.py`, with the steps in
`CLAUDE.md`.

**Ask a question**

```bash
uv run python -m generation.answer "Một tháng chuyển tiền qua ví điện tử tối đa bao nhiêu?"
```

It answers with the agent. Add `--json` for the whole result, `--mode all` for a before/after
question, or `--pipeline classic` for the one-pass pipeline.

**Run the demo**

```bash
uv run chainlit run app/ui.py
```

It opens http://localhost:8000 and listens on 127.0.0.1 only. The index and bge-m3 load at
startup, which takes up to a minute or two on a laptop. It answers with the agent and shows its
steps (the route, the passages it added, the tool calls); a setting switches to the one-pass
pipeline. The demo takes no new question once the usage ledger passes `DEMO_SPEND_CAP` (default
$12), or after 30 questions in a session.

**Tests and evaluation**

```bash
uv run pytest -q
uv run ruff check .
uv run python -m eval.answer_eval        # the agent's dry run: 6 questions of v1, a few cents
uv run python -m generation.usage        # API spending so far
uv run python scripts/record_demo.py     # re-record docs/demo.gif, a few cents
```

## MCP server

`mcp_server/` serves the assistant to MCP clients such as Claude Desktop, over stdio, with the
official MCP Python SDK. Its six tools:

| tool | what it returns | model call |
|---|---|---|
| `calc_installment` | a loan's monthly payments (equal payments, declining balance or flat rate), the total interest and the total paid | no |
| `calc_savings_interest` | the simple interest on a term deposit, by months (/12) or by days (/365) | no |
| `check_limit` | whether a planned e-wallet transfer or payment stays within a monthly limit of Article 26 of Circular 40/2024 | no |
| `get_article` | the text of an article or clause, its status and its dates | no |
| `search_documents` | the top passages of the hybrid retrieval (`hybrid_noaccent`; mode `current` or `all`; up to 8), each with its citation, status line and source URL | no |
| `answer_question` | the agent's answer, with its sources, its tool calls and the check results | Claude Haiku 5.5 |

The first four keep the JSON schemas of `tools.TOOL_SPECS` (their contracts are in
`docs/tools.md`). Start the server by hand with `uv run python -m mcp_server`. To add it to Claude
Desktop, put this in its `claude_desktop_config.json` (on Windows in `%APPDATA%\Claude\`, on
macOS in `~/Library/Application Support/Claude/`), with the absolute path of your clone, then
restart Claude Desktop:

```json
{
  "mcpServers": {
    "vn-payment-assistant": {
      "command": "uv",
      "args": ["run", "--directory", "/absolute/path/to/vn-payment-assistant", "python", "-m", "mcp_server"]
    }
  }
}
```

- **No key in the config.** The server reads `LLM_API_KEY` from the repository's `.env`, like the
  other commands.
- **Spending.** `answer_question` takes no new question once the usage ledger passes
  `DEMO_SPEND_CAP` (default $12), or after 30 questions in one server process. The other tools
  call no model.
- **Start-up.** The tool list and the calculators answer at once. The index and bge-m3 load in the
  background, and `search_documents` and `answer_question` wait for them (up to a minute or two
  on a laptop CPU).
- **Logs** go to stderr and name the tool, never the question; stdout carries only the protocol.
  The query cache is read-only, so no question is written to disk.
- If Claude Desktop cannot find `uv`, put its full path in `command` (`where uv` on Windows,
  `which uv` elsewhere).

## Repository layout

```text
data/        metadata.yaml (documents, dates, status, official URLs), raw/ (the source PDFs),
             tools/ (the limit table of check_limit)
ingestion/   download, PDF text extraction, legal-structure parser, chunking, index build
retrieval/   bge-m3 embedder, BM25, hybrid retriever, reranker, FAISS store
generation/  settings, model factory, usage ledger, query step, prompts, the one-pass pipeline
             (answer.py), the agent (agent.py) and its corrective step (corrective.py)
tools/       the agent's tools: installments, savings interest, the limit check, article lookup
mcp_server/  the MCP server (stdio)
guardrails/  legal references, citation check, number check
eval/        test sets (v1, v2 and p2 for development, v3 held out), retrieval, answer and RAGAS
             evaluations, the agent's metrics and decision rules, reports/
app/         the Chainlit demo (ui.py) and its logic (demo.py)
scripts/     record_demo.py (docs/demo.gif)
docs/        demo.gif, tools.md (the tool contracts)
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
