# Tool contracts (phase 2)

Task 8 specified these four tools; Task 9 built them in `tools/` (pure functions, JSON in and out,
`tools.run_tool(name, args)`; `uv run python -m tools <name> '<json args>'` prints one result) and
added the flat-rate method. The calculation questions of the test sets
(`eval/testset/questions_p2.jsonl`, and the held-out `questions_v3.jsonl`) carry `expected_tool`,
`expected_args` and `expected_result` in the shapes below. `eval/reference_calc.py` computes
`expected_result` a second time, apart from the tool code; the tools must agree with it (the tests
compare them on a seeded sweep of inputs).

| tool | what it does |
|---|---|
| `calc_installment` | the monthly schedule of an installment loan |
| `calc_savings_interest` | simple interest on a deposit, paid at maturity |
| `check_limit` | whether a planned e-wallet amount fits a monthly limit of Điều 26, Thông tư 40/2024/TT-NHNN |
| `get_article` | the text, status and effective dates of an article or clause in the corpus |

## Conventions shared by all tools

- **Amounts** are integers in đồng (VND), written without separators in JSON: `50000000`.
- **Rates** are `annual_rate_percent`, a percent per year: `18` means 18%/năm, and `10.5` is
  allowed. A tool reads a rate as `Decimal(str(value))`, never with binary float arithmetic.
  A monthly rate in a question ("1,5%/tháng") is converted by the caller: × 12 → `18`.
- **Rounding** is half-up to the đồng (1000.5 → 1001), on Decimal values with 50 significant
  digits. Each formula below says where it rounds.
- **Dates** are ISO `YYYY-MM-DD`; "today" is the date in Asia/Saigon (UTC+7).
- **Results** are JSON objects: `{"ok": true, …}`. Errors return `{"ok": false, "error": "<code>",
  "message": "<one Vietnamese sentence for the user>"}`. Every tool uses `invalid_input` (an
  argument missing, of the wrong type or out of range); the other codes are listed per tool.
- **A question that needs a tool states every input**, in everyday words: the amounts, the rate,
  the term in months or days, the method of an installment loan, the kind of payment, how much was
  already used this month, and the date when it is not today.

## calc_installment

The monthly schedule of an installment loan (vay trả góp).

| argument | type | unit and range |
|---|---|---|
| `principal` | integer | đồng, 100,000 to 100,000,000,000 |
| `annual_rate_percent` | number | percent per year, 0 to 100 |
| `months` | integer | 1 to 360 |
| `method` | string | `equal_payment`, `declining_balance` or `flat_rate` |

**Convention: months/12.** The monthly rate is r = annual_rate_percent / 100 / 12, the same in
every month whatever its number of days. Interest is paid each month on the balance at the start
of the month (flat_rate: on the original principal). No fees, insurance, grace period or early
repayment.

`equal_payment` ("trả góp đều: mỗi tháng trả một khoản bằng nhau, lãi tính trên dư nợ còn lại"):
1. A = P·r / (1 − (1 + r)^−n), or P / n when r = 0, rounded half-up to the đồng.
2. Months 1 to n − 1: interest = round(balance · r); principal = A − interest; payment = A.
3. Month n: interest = round(balance · r); principal = the whole remaining balance; payment =
   principal + interest. The last payment absorbs the rounding, so the principal parts add up to
   P exactly.

`declining_balance` ("trả gốc đều hằng tháng, lãi tính trên dư nợ giảm dần"; the payment falls
each month):
1. Principal part: ⌊P / n⌋ in months 1 to n − 1 (rounded down); the last month pays the rest.
2. Interest = round(balance · r); payment = principal part + interest.

`flat_rate` ("lãi phẳng": interest on the original amount every month; Task 9):
1. Interest = round(P · r) every month, the same in each month (one rounding).
2. Principal part: ⌊P / n⌋ in months 1 to n − 1 (rounded down); the last month pays the rest.
3. Payment = principal part + interest; total_interest = n × the monthly interest.

Not offered: fees, or a rate that changes during the loan. The agent says so instead of
approximating.

**Which method the agent assumes.** The question's wording picks the method when it names one:
"lãi phẳng" or interest on the original amount → `flat_rate`; "gốc chia đều" or a payment that
falls each month → `declining_balance`; otherwise `equal_payment`. When the question did not say,
the answer states the assumed method in one sentence and offers to recompute with another; it
cites no provision for the choice, since no document in the corpus regulates how loan interest is
calculated.

Result: `method`, `principal`, `annual_rate_percent` (as text), `months`, `convention`
(`"months/12"`), `first_payment`, `last_payment`, `total_interest` (the sum of the rounded
monthly interest), `total_payment` (principal + total_interest) and `schedule`, a list of
`{month, payment, principal, interest, balance}`.

A test question's `expected_result` holds `first_payment`, `last_payment`, `total_interest` and
`total_payment`.

| arguments | first_payment | last_payment | total_interest | total_payment |
|---|---|---|---|---|
| 10,000,000 đồng, 12%, 12 months, equal_payment | 888,488 | 888,485 | 661,853 | 10,661,853 |
| 12,000,000 đồng, 12%, 12 months, declining_balance | 1,120,000 | 1,010,000 | 780,000 | 12,780,000 |
| 12,000,000 đồng, 0%, 12 months, equal_payment | 1,000,000 | 1,000,000 | 0 | 12,000,000 |
| 10,000,000 đồng, 12%, 12 months, flat_rate | 933,333 | 933,337 | 1,200,000 | 11,200,000 |
| 7,000,000 đồng, 10%, 3 months, flat_rate | 2,391,666 | 2,391,667 | 174,999 | 7,174,999 |

## calc_savings_interest

Simple interest on a term deposit (gửi tiết kiệm có kỳ hạn), paid at maturity.

| argument | type | unit and range |
|---|---|---|
| `deposit` | integer | đồng, 1 to 100,000,000,000 |
| `annual_rate_percent` | number | percent per year, 0 to 100 |
| `months` | integer | 1 to 120; give exactly one of `months` and `days` |
| `days` | integer | 1 to 3,650 |

**Conventions.** A term in months: interest = round(deposit · rate / 100 · months / 12)
(months/12). A term in days: interest = round(deposit · rate / 100 · days / 365) (days/365, also
in leap years). One rounding, at the end. No compounding, rollover, tax or early withdrawal.

Result: `deposit`, `annual_rate_percent`, `months` or `days`, `convention` (`"months/12"` or
`"days/365"`), `interest`, `total_at_maturity` (deposit + interest). A test question's
`expected_result` holds `interest`, `total_at_maturity` and `convention`.

| arguments | interest | total_at_maturity |
|---|---|---|
| 50,000,000 đồng, 6%, 6 months | 1,500,000 | 51,500,000 |
| 100,000,000 đồng, 5.5%, 91 days | 1,371,233 | 101,371,233 |

## check_limit

Whether a planned amount fits a monthly limit for personal e-wallets in Điều 26 of Thông tư
40/2024/TT-NHNN: the original text until 2025-11-04, the consolidated text (VBHN, amended by
Thông tư 41/2025/TT-NHNN) from 2025-11-05.

| argument | type | unit and range |
|---|---|---|
| `limit_kind` | string | `general` or `listed_payments` |
| `used_this_month` | integer | đồng already used this month under that kind, 0 to 100,000,000,000 |
| `planned_amount` | integer | đồng, 1 to 100,000,000,000 |
| `as_of` | string, optional | `YYYY-MM-DD`; default today |

The tool reads this table from `data/tools/check_limit.yaml` (data, not code: each row names its
document, provision, amending provision, dates and limiting words). The row of `limit_kind` in
force on `as_of` is used, both ends inclusive. A date before 2024-07-17 returns
`no_row_in_force`.

| kind | in force | limit per month | document and provision | limiting words |
|---|---|---|---|---|
| `general` | 2024-07-17 to 2025-11-04 | 100,000,000 | 40/2024 original, khoản 1 Điều 26 | "tối đa là 100 (một trăm) triệu đồng Việt Nam trong một tháng" |
| `listed_payments` | 2024-07-17 to 2025-11-04 | the general limit granted to the customer, at most 100,000,000 | 40/2024 original, khoản 3 Điều 26 | "không lớn hơn tổng hạn mức giao dịch qua các ví điện tử cá nhân đã được tổ chức cung ứng dịch vụ ví điện tử cấp cho khách hàng đó" |
| `general` | from 2025-11-05 | 100,000,000 | VBHN, khoản 1 Điều 26, amended by khoản 1 Điều 10 Thông tư 41/2025/TT-NHNN | "tối đa là 100 (một trăm) triệu đồng Việt Nam trong một tháng" |
| `listed_payments` | from 2025-11-05 | 300,000,000 | VBHN, khoản 3 Điều 26, amended by khoản 3 Điều 10 Thông tư 41/2025/TT-NHNN | "không vượt quá 300 (ba trăm) triệu đồng Việt Nam trong một tháng" |

What each kind covers:
- Every limit is per month, over all personal e-wallets of one customer at one wallet provider
  ("các ví điện tử cá nhân của 01 khách hàng tại 01 tổ chức cung ứng dịch vụ ví điện tử").
  Wallets at two providers have separate limits.
- `general` counts transfers and payments under điểm b, c, d, đ khoản 2 Điều 25: transfers to a
  bank account or debit card (other than the owner's own linked account), transfers to another
  wallet of the same or of another provider, and payments for goods, services and public fees.
  A withdrawal to the owner's own linked account (điểm a) is not in that list.
- `general` does not apply to the personal wallet of a person who signed a contract or agreement
  to be a merchant (đơn vị chấp nhận thanh toán) with the wallet provider (original: khoản 2
  điểm a; VBHN: the second paragraph of khoản 1).
- `listed_payments` are the payments listed in the text in force:
  - until 2025-11-04 (khoản 2 điểm b, original): online payments on the National Public Service
    Portal; electricity; water; telecoms; road-vehicle traffic fees and charges; tuition; hospital
    fees; social and health insurance and insurance premiums under the Law on Insurance Business;
    debts, interest and charges paid to banks and foreign bank branches. Khoản 2 takes them out
    of the general limit, and khoản 3 makes the provider cap them at the general limit it
    granted;
  - from 2025-11-05 (khoản 3, VBHN): the same list (debts paid to credit institutions and foreign
    bank branches). The provider may set an extra limit for them ("ngoài hạn mức quy định tại
    khoản 1"), at most 300,000,000 a month.
- One kind per call. Since 2025-11-05 the text does not say whether a listed payment also draws
  on the general limit, so the tool does not decide it, and no test question depends on it.
- The answer rule that goes with this (prompt a3t, Task 9) covers the text in force from
  2025-11-05. An answer never says whether a payment listed in khoản 3 Điều 26 also counts
  against the general 100,000,000 limit, since that text does not say, and gives only the
  wording of khoản 3. Before 2025-11-05 the original khoản 2 điểm b Điều 26 exempts those
  payments in words ("Quy định tại khoản 1 Điều này không áp dụng đối với: … b) Các giao dịch
  thanh toán: …"), so an answer for an earlier date that quotes it is right (p2-05 in Task 9).

Outputs:
- `limit`: the legal maximum per month. It is a maximum ("tối đa" in khoản 1, "không vượt quá" in
  khoản 3 of the VBHN, "không lớn hơn" in khoản 3 of the original), so a provider may grant less.
  Khoản 4 is the provider's duty to check and enforce the limit it granted; cite it only for
  that.
- `remaining` = max(limit − used_this_month, 0).
- `fits` = used_this_month + planned_amount ≤ limit.
- `legal_basis`: `document` (the corpus slug: `40-2024-tt-nhnn-goc` or `40-2024-tt-nhnn-vbhn`),
  `provision`, `amended_by`, `effective_from`, `effective_to` and `quoted` (the limiting words).
- `limit_kind`, `as_of` and `scope` (what the row covers, in Vietnamese).

A test question's `expected_result` holds `limit`, `remaining`, `fits` and `legal_basis` without
`quoted`. Its gold lists Điều 26 of the text in force on `as_of`, plus khoản 2 Điều 25 when the
question turns on which transactions count.

| arguments | limit | remaining | fits | legal basis |
|---|---|---|---|---|
| general, used 70,000,000, planned 40,000,000, today | 100,000,000 | 30,000,000 | false | VBHN khoản 1 Điều 26, from 2025-11-05 |
| listed_payments, used 250,000,000, planned 50,000,000, today | 300,000,000 | 50,000,000 | true | VBHN khoản 3 Điều 26, from 2025-11-05 |
| listed_payments, used 250,000,000, planned 50,000,000, as_of 2025-11-04 | 100,000,000 | 0 | false | original khoản 3 Điều 26, 2024-07-17 to 2025-11-04 |

## get_article

The text, status and dates of an article or clause, for citing and for checking what a
retrieved chunk left out.

| argument | type | values |
|---|---|---|
| `document` | string | a doc_id (`40/2024/TT-NHNN`, `41/2025/TT-NHNN`, `50/2024/TT-NHNN`, `52/2024/NĐ-CP`, `91/2025/QH15`) or a corpus slug |
| `article` | string | the article number, `"26"` |
| `clause` | string or null | the clause number, `"1"` or `"1a"`; null for the whole article |
| `version` | string, optional | `current` (default) or `original` |

Documents and versions:
- `40/2024/TT-NHNN`: `current` is the consolidated text (`40-2024-tt-nhnn-vbhn`), `original` the
  2024 text (`40-2024-tt-nhnn-goc`).
- `50/2024/TT-NHNN` has only its consolidated text in the corpus: `original` returns
  `version_not_in_corpus`.
- `41/2025/TT-NHNN`, `52/2024/NĐ-CP` and `91/2025/QH15` have one version each.
- `22/2026/TT-NHNN` and `436/2026/NĐ-CP` have no text in the corpus: `text_not_in_corpus`, with
  their dates from data/metadata.yaml in the message (436/2026 amends 52/2024 from 2027-03-01).

Sources: the parsed tree (`data/processed/parsed/{slug}.json`) for the structure and text, and the
chunk metadata (`effective_from`, `amendments`, `repealed`) for dates and status.

Outputs:
- `document`: doc_id, slug, title, version, the document's status and `effective_date` (and
  `base_effective_date` for a consolidated text).
- `article`, `article_title`, `clause`.
- `text`: as the chunks show it: NFC, footnote markers removed, without the breadcrumb and
  without the "Ghi chú" lines (those go to `amendments`). A whole article is its clauses in order.
- `status`:
  - `repealed`: the unit reads "(được bãi bỏ)" or its document's `repealed_parts` cover it;
  - `not_yet_effective`: its `effective_from` is after today;
  - `superseded`: the unit belongs to a text the corpus holds through a consolidated text
    (40/2024 original, 41/2025); `current_document` names the text with the current wording;
  - `in_force`: otherwise.
- `effective_from`: the date from which the unit reads as returned (the latest `effective_from`
  of its chunks). For a whole article, `parts` lists each clause with its own `effective_from`
  and `status`.
- `amendments`: `{action, source_doc, source_provision, effective_date}` for each footnote that
  amended the unit.
- `application_dates`: from data/metadata.yaml when the unit's provisions apply later than they
  take effect (Điều 3 and Điều 10 of 50/2024: 2026-07-01, or 2026-10-01 for units serving only
  organisations).
- `citation`: the label the answer step uses (`generation.prompts.provision_label` plus the
  document), e.g. "khoản 1 Điều 26 Thông tư 40/2024/TT-NHNN (văn bản hợp nhất)".

Errors: `unknown_document`, `version_not_in_corpus`, `text_not_in_corpus`, `article_not_found`,
`clause_not_found`.

## How the test sets use these contracts

- A calculation question has `type` `calculation` (in p2, also `no_diacritics` for one typed
  without accents), `expected_tool` (`calc_installment`, `calc_savings_interest` or
  `check_limit`) and `expected_args` (the arguments above, by name).
- `expected_result` comes from `eval.reference_calc.expected_result(tool, args)`;
  `uv run python -m eval.testset_check --fill <file>` writes it, and the checker recomputes it.
- The gold answer states the headline amounts written as "1.234.567" (the first payment of a
  loan, the interest of a deposit, the limit and the amount left of a wallet limit), with the
  convention used.
- Installment and savings questions have no gold provision: nothing in the corpus covers them.
  check_limit questions cite Điều 26 of the text in force on `as_of`.
