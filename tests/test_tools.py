import ast
import json
import random
from datetime import date, timedelta
from pathlib import Path

import pytest

import tools
from eval import reference_calc as rc
from eval.metrics import flat
from ingestion.build_index import CHUNKS_PATH
from ingestion.legal_parser import PARSED_DIR
from tools import run_tool
from tools.articles import ArticleStore
from tools.calc import calc_installment, calc_savings_interest
from tools.limits import check_limit, load_table

TODAY = date(2026, 12, 17)
SEED = 20261217


def ok(name, args, **kw):
    result = run_tool(name, args, **kw)
    assert result["ok"], result
    return result


# --- the documented examples (docs/tools.md) --------------------------------------------------


@pytest.mark.parametrize(
    ("args", "expected"),
    [
        ((10_000_000, 12, 12, "equal_payment"), (888_488, 888_485, 661_853, 10_661_853)),
        ((12_000_000, 12, 12, "declining_balance"), (1_120_000, 1_010_000, 780_000, 12_780_000)),
        ((12_000_000, 0, 12, "equal_payment"), (1_000_000, 1_000_000, 0, 12_000_000)),
        ((10_000_000, 12, 12, "flat_rate"), (933_333, 933_337, 1_200_000, 11_200_000)),
        ((7_000_000, 10, 3, "flat_rate"), (2_391_666, 2_391_667, 174_999, 7_174_999)),
    ],
)
def test_installment_examples(args, expected):
    principal, rate, months, method = args
    loan = ok(
        "calc_installment",
        {"principal": principal, "annual_rate_percent": rate, "months": months, "method": method},
    )
    got = (loan["first_payment"], loan["last_payment"], loan["total_interest"],
           loan["total_payment"])  # fmt: skip
    assert got == expected
    assert sum(row["principal"] for row in loan["schedule"]) == principal
    assert loan["convention"] == "months/12"


def test_flat_rate_interest_is_the_same_every_month():
    loan = calc_installment(10_000_000, 12, 12, "flat_rate")
    assert {row["interest"] for row in loan["schedule"]} == {100_000}
    assert [row["principal"] for row in loan["schedule"]][-2:] == [833_333, 833_337]


def test_savings_examples():
    months = ok("calc_savings_interest", {"deposit": 50_000_000, "annual_rate_percent": 6,
                                          "months": 6})  # fmt: skip
    assert (months["interest"], months["total_at_maturity"]) == (1_500_000, 51_500_000)
    days = ok("calc_savings_interest", {"deposit": 100_000_000, "annual_rate_percent": 5.5,
                                        "days": 91})  # fmt: skip
    assert (days["interest"], days["convention"]) == (1_371_233, "days/365")


def test_check_limit_examples():
    today = {"limit_kind": "general", "used_this_month": 70_000_000,
             "planned_amount": 40_000_000}  # fmt: skip
    first = ok("check_limit", today, today=TODAY)
    assert (first["limit"], first["remaining"], first["fits"]) == (100_000_000, 30_000_000, False)
    assert first["legal_basis"]["provision"] == "khoản 1 Điều 26"
    listed = {"limit_kind": "listed_payments", "used_this_month": 250_000_000,
              "planned_amount": 50_000_000}  # fmt: skip
    now = ok("check_limit", listed, today=TODAY)
    assert (now["limit"], now["remaining"], now["fits"]) == (300_000_000, 50_000_000, True)
    then = ok("check_limit", {**listed, "as_of": "2025-11-04"})
    assert (then["limit"], then["remaining"], then["fits"]) == (100_000_000, 0, False)
    assert then["legal_basis"]["document"] == "40-2024-tt-nhnn-goc"


@pytest.mark.parametrize(
    ("as_of", "document", "limit"),
    [("2024-07-17", "40-2024-tt-nhnn-goc", 100_000_000),
     ("2025-11-04", "40-2024-tt-nhnn-goc", 100_000_000),
     ("2025-11-05", "40-2024-tt-nhnn-vbhn", 300_000_000)],
)  # fmt: skip
def test_check_limit_row_boundaries(as_of, document, limit):
    result = check_limit("listed_payments", 0, 1, as_of=as_of)
    assert result["legal_basis"]["document"] == document and result["limit"] == limit
    assert result["as_of"] == as_of


def test_check_limit_before_the_text_has_no_row():
    result = run_tool("check_limit", {"limit_kind": "general", "used_this_month": 0,
                                      "planned_amount": 1, "as_of": "2024-07-16"})  # fmt: skip
    assert result["ok"] is False and result["error"] == "no_row_in_force"


# --- agreement with the reference (written apart) ----------------------------------------------


def _amount(rng, low, high):
    exponent = rng.uniform(len(str(low)) - 1, len(str(high)) - 1)
    return max(low, min(high, int(10**exponent) + rng.randint(0, 999)))


def _rate(rng):
    kind = rng.randrange(4)
    if kind == 0:
        return 0
    if kind == 1:
        return rng.randint(1, 36)
    if kind == 2:
        return round(rng.uniform(0.1, 30), 1)
    return round(rng.uniform(0.1, 30), 2)


def test_installments_agree_with_the_reference_on_a_sweep():
    rng = random.Random(SEED)
    checked = 0
    for _ in range(400):
        args = (
            _amount(rng, rc.MIN_PRINCIPAL, 10_000_000_000),
            _rate(rng),
            rng.choice([rng.randint(1, 36), rng.randint(1, 360)]),
            rng.choice(rc.METHODS),
        )
        try:
            expected = rc.installment(*args)
        except rc.CalcError as exc:
            assert run_tool("calc_installment", dict(zip(
                ("principal", "annual_rate_percent", "months", "method"), args, strict=True
            )))["error"] == exc.code  # fmt: skip
            continue
        assert calc_installment(*args) == expected, args
        checked += 1
    assert checked > 300


def test_savings_and_limits_agree_with_the_reference_on_a_sweep():
    rng = random.Random(SEED + 1)
    for _ in range(300):
        deposit, rate = _amount(rng, 1, 100_000_000_000), _rate(rng)
        term = {"months": rng.randint(1, 120)} if rng.random() < 0.5 else {
            "days": rng.randint(1, 3_650)}  # fmt: skip
        assert calc_savings_interest(deposit, rate, **term) == rc.savings_interest(
            deposit, rate, **term
        )
    start = date(2024, 7, 17)
    for _ in range(300):
        kind = rng.choice(rc.LIMIT_KINDS)
        used, planned = rng.randint(0, 400_000_000), rng.randint(1, 400_000_000)
        as_of = (start + timedelta(days=rng.randint(0, 1_200))).isoformat()
        assert check_limit(kind, used, planned, as_of=as_of) == rc.check_limit(
            kind, used, planned, as_of=as_of
        )


def test_the_limit_table_matches_the_reference_rows():
    assert [dict(row) for row in load_table()] == [dict(row) for row in rc.LIMIT_ROWS]


def test_each_table_row_quotes_its_article_26_chunk():
    if not CHUNKS_PATH.exists():
        pytest.skip("chunks.jsonl is not built")
    with CHUNKS_PATH.open(encoding="utf-8") as fh:
        texts = {c["chunk_id"]: flat(c["text"]) for c in map(json.loads, fh)}
    for row in load_table():
        assert flat(row["quoted"]) in texts[f"{row['document']}#d26"], row


def test_tools_and_reference_never_import_each_other():
    for path in Path(tools.__file__).parent.glob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        names = {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
        names |= {n.module or "" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
        assert not any(name.startswith("eval") for name in names), path.name


# --- inputs and results ------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "args"),
    [
        ("calc_installment", {"principal": True, "annual_rate_percent": 12, "months": 12,
                              "method": "equal_payment"}),
        ("calc_installment", {"principal": 99_999, "annual_rate_percent": 12, "months": 12,
                              "method": "equal_payment"}),
        ("calc_installment", {"principal": 10_000_000, "annual_rate_percent": 12,
                              "months": 12.0, "method": "equal_payment"}),
        ("calc_installment", {"principal": 10_000_000, "annual_rate_percent": "12",
                              "months": 12, "method": "equal_payment"}),
        ("calc_installment", {"principal": 10_000_000, "annual_rate_percent": 101,
                              "months": 12, "method": "equal_payment"}),
        ("calc_installment", {"principal": 10_000_000, "annual_rate_percent": 12, "months": 12,
                              "method": "flat"}),
        ("calc_installment", {"principal": 10_000_000, "annual_rate_percent": 12, "months": 12}),
        ("calc_savings_interest", {"deposit": 1_000_000, "annual_rate_percent": 5,
                                   "months": 3, "days": 90}),
        ("calc_savings_interest", {"deposit": 1_000_000, "annual_rate_percent": 5}),
        ("calc_savings_interest", {"deposit": 1_000_000, "annual_rate_percent": 5, "months": 3,
                                   "tax": 5}),
        ("check_limit", {"limit_kind": "daily", "used_this_month": 0, "planned_amount": 1}),
        ("check_limit", {"limit_kind": "general", "used_this_month": 0, "planned_amount": 0}),
        ("check_limit", {"limit_kind": "general", "used_this_month": 0, "planned_amount": 1,
                         "as_of": "05/11/2025"}),
        ("get_article", {"document": "", "article": "26"}),
        ("calc_installment", ["not", "an", "object"]),
    ],
)  # fmt: skip
def test_invalid_inputs_return_invalid_input(name, args):
    result = run_tool(name, args, today=TODAY)
    assert result == {"ok": False, "error": "invalid_input", "message": result["message"]}
    assert result["message"]


def test_unknown_tool_and_json_results():
    assert run_tool("calc_loan", {})["error"] == "unknown_tool"
    loan = ok("calc_installment", {"principal": 10_000_000, "annual_rate_percent": 10.50,
                                   "months": 7, "method": "equal_payment"})  # fmt: skip
    assert loan["annual_rate_percent"] == "10.5" and loan["first_payment"] == 1_479_007
    json.dumps(loan)  # plain JSON


def test_specs_name_every_tool_with_an_object_schema():
    assert [s["name"] for s in tools.TOOL_SPECS] == list(tools.TOOL_NAMES)
    for spec in tools.TOOL_SPECS:
        schema = spec["input_schema"]
        assert schema["type"] == "object" and set(schema["required"]) <= set(schema["properties"])
    assert [s["name"] for s in tools.tool_specs(tools.CALC_TOOLS)] == list(tools.CALC_TOOLS)


# --- get_article on a fixture ------------------------------------------------------------------


def node(kind, number, text="", children=(), footnotes=(), title="", repealed=False):
    return {
        "type": kind,
        "id": f"{kind}-{number}",
        "number": number,
        "title": title,
        "text": text,
        "paragraph_pages": [[1, 1]] * len([x for x in text.split("\n") if x]),
        "footnotes": list(footnotes),
        "repealed": repealed,
        "page_start": 1,
        "page_end": 1,
        "children": list(children),
    }


def footnote(number, action, provision, effective, article, clause=None):
    return {
        "number": number,
        "text": f"Được {action} theo {provision} Thông tư số 9/2025/TT-NHNN.",
        "head": "",
        "action": action,
        "scope": "Khoản",
        "source_doc": "9/2025/TT-NHNN",
        "source_doc_type": "Thông tư",
        "source_provision": provision,
        "effective_date": effective,
        "unit": f"d{article}",
        "chapter": None,
        "section": None,
        "article": article,
        "clause": clause,
        "point": None,
        "pages": [1],
    }


DOC_BASE = {"doc_type": "thong_tu", "issued_date": "2024-01-01", "amended_by": [],
            "consolidates": []}  # fmt: skip
META = [
    {**DOC_BASE, "doc_id": "1/2024/TT-NHNN", "slug": "1-2024-tt-nhnn-vbhn", "title": "Thông tư A",
     "status": "in_force", "consolidated": True, "effective_date": "2025-06-01",
     "base_effective_date": "2024-02-01", "consolidates": ["1/2024/TT-NHNN", "9/2025/TT-NHNN"]},
    {**DOC_BASE, "doc_id": "1/2024/TT-NHNN", "slug": "1-2024-tt-nhnn-goc", "title": "Thông tư A",
     "status": "amended", "consolidated": False, "effective_date": "2024-02-01",
     "amended_by": ["9/2025/TT-NHNN"]},
    {**DOC_BASE, "doc_id": "7/2027/TT-NHNN", "slug": "7-2027-tt-nhnn", "title": "Thông tư B",
     "status": "not_yet_effective", "consolidated": False, "effective_date": "2027-03-01"},
]  # fmt: skip


def parsed(slug, articles, footnotes=()):
    return {"slug": slug, "doc_id": "1/2024/TT-NHNN", "title": "Thông tư A", "tree": articles,
            "footnotes": list(footnotes), "appendices": []}  # fmt: skip


@pytest.fixture
def store():
    vbhn = [
        node("article", "5", title="Hạn mức", children=[
            node("clause", "1", "1. Hạn mức tối đa là 100 triệu đồng.", footnotes=[1]),
            node("clause", "2", "2. (được bãi bỏ)", footnotes=[2], repealed=True),
            node("clause", "3", "3. Tổ chức phải kiểm tra theo khoản 1 Điều này:",
                 children=[node("point", "a", "a) hằng tháng;")]),
        ]),
        node("article", "6", "Thông tư này có hiệu lực từ ngày 01/02/2024.", title="Hiệu lực"),
    ]  # fmt: skip
    notes = [
        footnote(1, "sửa đổi", "khoản 1 Điều 2", "2025-06-01", "5", "1"),
        footnote(2, "bãi bỏ", "khoản 2 Điều 2", "2025-06-01", "5", "2"),
    ]
    goc = [node("article", "5", title="Hạn mức", children=[
        node("clause", "1", "1. Hạn mức tối đa là 50 triệu đồng.")])]  # fmt: skip
    return ArticleStore(
        META,
        {"1-2024-tt-nhnn-vbhn": parsed("1-2024-tt-nhnn-vbhn", vbhn, notes),
         "1-2024-tt-nhnn-goc": parsed("1-2024-tt-nhnn-goc", goc)},
    )  # fmt: skip


def test_get_article_whole_article_and_clause(store):
    whole = store.get_article("1/2024/TT-NHNN", "5", today=TODAY)
    assert whole["text"].split("\n") == [
        "1. Hạn mức tối đa là 100 triệu đồng.",
        "2. (được bãi bỏ theo Thông tư 9/2025/TT-NHNN, từ 01/06/2025)",
        "3. Tổ chức phải kiểm tra theo khoản 1 Điều này:",
        "a) hằng tháng;",
    ]
    assert whole["status"] == "in_force" and whole["effective_from"] == "2025-06-01"
    assert [(p["clause"], p["status"]) for p in whole["parts"]] == [
        ("1", "in_force"), ("2", "repealed"), ("3", "in_force")]  # fmt: skip
    assert whole["parts"][2]["effective_from"] == "2024-02-01"  # base text, unamended
    assert whole["document"]["version"] == "current"
    assert whole["document"]["base_effective_date"] == "2024-02-01"
    one = store.get_article("1/2024/TT-NHNN", "5", "1", today=TODAY)
    assert one["text"] == "1. Hạn mức tối đa là 100 triệu đồng."
    assert one["citation"] == "khoản 1 Điều 5 Thông tư 1/2024/TT-NHNN (văn bản hợp nhất)"
    assert one["amendments"] == [{"action": "sửa đổi", "source_doc": "9/2025/TT-NHNN",
                                  "source_provision": "khoản 1 Điều 2",
                                  "effective_date": "2025-06-01"}]  # fmt: skip
    assert "parts" not in one
    assert store.get_article("1/2024/TT-NHNN", "5", "2", today=TODAY)["status"] == "repealed"


def test_get_article_versions_and_status(store):
    old = store.get_article("1/2024/TT-NHNN", "5", "1", version="original", today=TODAY)
    assert old["text"] == "1. Hạn mức tối đa là 50 triệu đồng."
    assert old["status"] == "superseded" and old["current_document"] == "1-2024-tt-nhnn-vbhn"
    assert old["citation"].endswith("(bản gốc)")
    by_slug = store.get_article("1-2024-tt-nhnn-goc", "5", "1", today=TODAY)
    assert by_slug["document"]["version"] == "original"
    early = store.get_article("1/2024/TT-NHNN", "5", "1", today=date(2025, 1, 1))
    assert early["status"] == "not_yet_effective"


@pytest.mark.parametrize(
    ("args", "code"),
    [
        (("1/2024/TT-NHNN", "99"), "article_not_found"),
        (("1/2024/TT-NHNN", "5", "9"), "clause_not_found"),
        (("2/2024/TT-NHNN", "5"), "unknown_document"),
        (("7/2027/TT-NHNN", "1"), "text_not_in_corpus"),
        (("1/2024/TT-NHNN", "5", None, "draft"), "invalid_input"),
    ],
)
def test_get_article_errors(store, args, code):
    keys = ("document", "article", "clause", "version")
    result = run_tool("get_article", dict(zip(keys, args, strict=False)), store=store)
    assert result["ok"] is False and result["error"] == code, result


def test_get_article_version_not_in_corpus():
    only_vbhn = ArticleStore(META[:1], {"1-2024-tt-nhnn-vbhn": parsed("1-2024-tt-nhnn-vbhn", [
        node("article", "1", "Nội dung.", title="X")])})  # fmt: skip
    result = run_tool("get_article", {"document": "1/2024/TT-NHNN", "article": "1",
                                      "version": "original"}, store=only_vbhn)  # fmt: skip
    assert result["error"] == "version_not_in_corpus"


# --- get_article on the real corpus -------------------------------------------------------------


def test_get_article_matches_the_chunks():
    if not CHUNKS_PATH.exists() or not PARSED_DIR.exists():
        pytest.skip("the corpus is not built")
    real = ArticleStore.load()
    with CHUNKS_PATH.open(encoding="utf-8") as fh:
        chunks = [c for c in map(json.loads, fh) if c["kind"] in ("article", "clause")]
    compared = 0
    for chunk in chunks:
        if chunk.get("part") or chunk["slug"] not in real.contexts:
            continue
        lines = chunk["text"].split("\n")[1:]
        body = "\n".join(line for line in lines if not line.startswith("Ghi chú"))
        result = real.get_article(chunk["slug"], chunk["article"], chunk["clause"], today=TODAY)
        if chunk["kind"] == "article":
            assert result["text"] == body, chunk["chunk_id"]
        else:
            assert body.endswith(result["text"]), chunk["chunk_id"]
        assert result["effective_from"] == chunk["effective_from"], chunk["chunk_id"]
        assert (result["status"] == "repealed") == bool(chunk["repealed"]), chunk["chunk_id"]
        compared += 1
    assert compared > 300
