"""Markdown tables from a retrieval report JSON (eval/reports/retrieval_*.json).

Usage:
    uv run python -m eval.summary eval/reports/retrieval_<ts>.json            # print all tables
    uv run python -m eval.summary eval/reports/retrieval_<ts>.json --out x.md
    uv run python -m eval.summary eval/reports/retrieval_<ts>.json --readme   # README section
    uv run python -m eval.summary <after> --before <before>     # a change, before and after

- full(): main table, bootstrap intervals, metrics by type and by document, rerank budgets,
  refusal calibration, and the best config's misses with chunk titles (from chunks.jsonl).
- --before <report>: the same configs before and after a change (the appendix tables, Task 7), in
  two groups from the test set: the questions with an appendix gold item, whose gold changed
  with the chunks, and the other in-scope questions, whose gold did not. Per group and config:
  the metrics before and after; for the appendix questions each one's gold ranks; for the others
  the questions whose ranks moved and, for hybrid_noaccent, the paired bootstrap (after − before).
- --readme rewrites the README section of the report's test set, between its markers (a level-3
  heading under "## Evaluation"): "Retrieval evaluation (test set v1)" or "(test set v2, held
  out)", with the main table and the bootstrap intervals. A v2 section is added after the v1
  section the first time, with the held-out note.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from eval.metrics import gold_form, mean_metrics, question_metrics
from eval.retrieval import TESTSET_PATH, HeldOutError, add_end_of_phase, load_questions
from eval.stats import paired_bootstrap
from ingestion.build_index import CHUNKS_PATH, read_chunks
from retrieval.runtime import ROOT

README_PATH = ROOT / "README.md"
START = "<!-- retrieval-eval:start -->"
END = "<!-- retrieval-eval:end -->"
START_V2 = "<!-- retrieval-eval-v2:start -->"
END_V2 = "<!-- retrieval-eval-v2:end -->"
V2_FILE = "questions_v2.jsonl"
HELD_OUT_NOTE = (
    "Held out: test set v2 was written and verified before any result on it existed; each"
    " configuration ran on it once, and nothing was changed because of a result on it."
)


def which_testset(report: dict[str, Any]) -> tuple[str, bool]:
    """(the section's test set label, held out) from the report's test set file."""
    if (report.get("testset") or {}).get("path") == V2_FILE:
        return "test set v2, held out", True
    return "test set v1", False


def section_markers(held_out: bool, start: str = START, end: str = END) -> tuple[str, str]:
    return (START_V2, END_V2) if held_out else (start, end)


TYPES = ("lookup", "multi_hop", "temporal", "false_premise", "no_diacritics", "partial")


def _f(value: Any, digits: int = 2) -> str:
    return "–" if value is None else f"{value:.{digits}f}"


def _ms(value: Any) -> str:
    return "–" if value is None else f"{value:,.0f}"


def _table(head: list[str], rows: list[list[str]]) -> list[str]:
    lines = ["| " + " | ".join(head) + " |", "|" + "|".join("---" for _ in head) + "|"]
    return lines + ["| " + " | ".join(row) + " |" for row in rows]


def _mode(config: dict[str, Any]) -> str:
    return config["mode_policy"]


def main_table(report: dict[str, Any]) -> list[str]:
    rows = []
    for c in report["configs"]:
        m = c["metrics"]
        total = c["latency_ms"].get("total", {}).get("p50")
        pairs = c["rerank_pairs"]["mean"] if c.get("rerank_pairs") else None
        rows.append(
            [
                f"`{c['name']}`",
                c["index"],
                _mode(c),
                str(c["questions_scored"]),
                _f(m.get("hit@1")),
                _f(m.get("hit@5")),
                _f(m.get("recall@5")),
                _f(m.get("recall@10")),
                _f(m.get("mrr@10")),
                _f(m.get("ndcg@10")),
                _ms(total),
                "–" if pairs is None else f"{pairs:g}",
            ]
        )
    head = ["config", "index", "mode", "n", "Hit@1", "Hit@5", "R@5", "R@10", "MRR@10", "nDCG@10"]
    return _table([*head, "total p50 ms", "reranked pairs"], rows)


def bootstrap_table(report: dict[str, Any]) -> list[str]:
    rows = [
        [
            b["comparison"],
            f"`{b['a']}` − `{b['b']}`",
            b["metric"].replace("recall@5", "R@5").replace("mrr@10", "MRR@10"),
            f"{b['diff']:+.3f}",
            f"[{b['ci95'][0]:+.3f}, {b['ci95'][1]:+.3f}]",
            str(b["n"]),
        ]
        for b in (report.get("analysis") or {}).get("bootstrap") or []
    ]
    return _table(["comparison", "A − B", "metric", "difference", "95% interval", "n"], rows)


def by_type_table(report: dict[str, Any], metric: str) -> list[str]:
    rows = []
    for c in report["configs"]:
        cells = [_f(c["by_type"].get(t, {}).get(metric)) for t in TYPES]
        rows.append([f"`{c['name']}`", *cells])
    counts = report["configs"][0]["by_type"] if report["configs"] else {}
    head = [f"{t} ({counts.get(t, {}).get('questions', 0)})" for t in TYPES]
    return _table(["config", *head], rows)


def by_doc_table(report: dict[str, Any]) -> list[str]:
    docs = sorted({d for c in report["configs"] for d in c.get("by_doc", {})})
    rows = []
    for c in report["configs"]:
        cells = []
        for d in docs:
            row = c.get("by_doc", {}).get(d)
            cells.append("–" if row is None else f"{row['recall@5']:.2f} / {row['mrr@10']:.2f}")
        rows.append([f"`{c['name']}`", *cells])
    counts = next((c["by_doc"] for c in report["configs"] if c.get("by_doc")), {})
    head = [f"{d} ({counts.get(d, {}).get('questions', 0)})" for d in docs]
    return _table(["config (R@5 / MRR@10)", *head], rows)


def budgets_table(report: dict[str, Any]) -> list[str]:
    base = report["selection"].get("best_rerank_config")
    if not base:
        return []
    names = [base, f"{base}@top20", f"{base}@top10", f"{base}@top10_len512"]
    by_name = {c["name"]: c for c in report["configs"]}
    rows = []
    for name in names:
        c = by_name.get(name)
        if c is None:
            continue
        rerank = c["latency_ms"].get("rerank", {})
        pairs = c["rerank_pairs"]["mean"] if c.get("rerank_pairs") else None
        rows.append(
            [
                f"`{name}`",
                str(c["params"].get("rerank_top") or "all"),
                str(
                    c["params"].get("rerank_max_length")
                    or report["settings"]["reranker_max_length"]
                ),
                _f(c["metrics"].get("recall@5")),
                _f(c["metrics"].get("mrr@10")),
                _f(c["metrics"].get("hit@1")),
                "–" if pairs is None else f"{pairs:g}",
                f"{_ms(rerank.get('p50'))} / {_ms(rerank.get('p95'))}",
            ]
        )
    head = [
        "config",
        "reranked",
        "max_length",
        "R@5",
        "MRR@10",
        "Hit@1",
        "pairs",
        "rerank p50/p95 ms",
    ]
    return _table(head, rows)


def calibration_table(report: dict[str, Any]) -> list[str]:
    calibration = (report.get("analysis") or {}).get("calibration")
    if not calibration:
        return []
    chosen = calibration["recommended"]["threshold"]
    rows = [
        [
            f"**{row['threshold']}**" if row["threshold"] == chosen else str(row["threshold"]),
            str(row["in_scope_refused"]),
            str(row["out_of_scope_accepted"]),
            str(row["errors"]),
        ]
        for row in calibration["table"]
    ]
    n_in = calibration["in_scope"]["n"]
    n_out = len(calibration["out_of_scope"])
    head = ["threshold", f"in-scope refused (of {n_in})", f"out-of-scope accepted (of {n_out})"]
    return _table([*head, "errors"], rows)


def _title(chunk: dict[str, Any] | None) -> str:
    if chunk is None:
        return "?"
    return chunk["text"].split("\n", 1)[0].split(" > ")[-1]


def _unit(gold: dict[str, Any]) -> str:
    if gold.get("note"):
        return f"{gold['slug']} {gold['note']}"
    if gold.get("appendix"):
        return f"{gold['slug']} Phụ lục {gold['appendix']}"
    clause = f" k{gold['clause']}" if gold.get("clause") else ""
    return f"{gold['slug']} Đ{gold['article']}{clause}"


def misses_list(report: dict[str, Any], chunks: dict[str, dict[str, Any]]) -> list[str]:
    missed = (report.get("analysis") or {}).get("misses")
    if not missed:
        return []
    lines = []
    for item in missed["items"]:
        rank = "not among the candidates" if item["rank"] is None else f"rank {item['rank']}"
        lines.append(f"- **{item['id']}**: {_unit(item['gold'])} at {rank}; ranked above it:")
        for i, chunk_id in enumerate(item["above"], start=1):
            lines.append(f"  {i}. `{chunk_id}` {_title(chunks.get(chunk_id))}")
    return lines or ["- none"]


def readme_section(report: dict[str, Any], report_name: str) -> str:
    testset = report["testset"]
    sel = report["selection"]
    device = report["environment"]["device"]
    where = device.get("gpu") or device.get("device") or "?"
    where = "the laptop CPU" if where == "cpu" else where
    out_of_scope = testset.get("by_type", {}).get("out_of_scope", 0)
    label, held_out = which_testset(report)
    if sel.get("best_rerank_config"):
        best = (
            f"Best config: `{sel['best_config']}`; best config with the reranker:"
            f" `{sel['best_rerank_config']}`."
        )
    else:
        best = (
            f"Best config: `{sel['best_config']}`. The reranker configs were not run here: Task 4"
            " showed they add nothing on test set v1 (design decision 2)."
        )
    lines = [
        f"### Retrieval evaluation ({label})",
        "",
        f"{testset['questions']} verified questions ({report['configs'][0]['questions_scored']} in"
        f" scope, {out_of_scope} out of scope), run on {where}; report"
        f" `eval/reports/{report_name}`. Tables generated by"
        " `uv run python -m eval.summary <report> --readme`.",
        "",
        *main_table(report),
        "",
        best,
        "",
        "Paired bootstrap, A − B over the in-scope questions (2,000 resamples, fixed seed):",
        "",
        *bootstrap_table(report),
    ]
    if held_out:
        lines += ["", HELD_OUT_NOTE]
    return "\n".join(lines)


def full(report: dict[str, Any], chunks: dict[str, dict[str, Any]]) -> str:
    parts = [
        ("Main table", main_table(report)),
        ("Paired bootstrap (A − B, 95% interval)", bootstrap_table(report)),
        ("Recall@5 by question type", by_type_table(report, "recall@5")),
        ("MRR@10 by question type", by_type_table(report, "mrr@10")),
        ("By document (slug of the first gold item)", by_doc_table(report)),
        ("Rerank budgets", budgets_table(report)),
        ("Refusal calibration (top-1 rerank score)", calibration_table(report)),
        ("Misses of the best config (gold units outside the top 5)", misses_list(report, chunks)),
    ]
    out = []
    for title, lines in parts:
        if lines:
            out += [f"### {title}", "", *lines, ""]
    return "\n".join(out)


# --- before and after a change ---------------------------------------------------------------

COMPARE_METRICS = (
    ("hit@5", "Hit@5"),
    ("recall@5", "R@5"),
    ("mrr@10", "MRR@10"),
    ("ndcg@10", "nDCG@10"),
)
BOOTSTRAP_CONFIG = "hybrid_noaccent"


def appendix_question_ids(questions: list[dict[str, Any]]) -> set[str]:
    return {q["id"] for q in questions if any(gold_form(g) == "appendix" for g in q["gold"])}


def _records(config: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {r["id"]: r for r in config["questions"] if r["type"] != "out_of_scope"}


def compare_reports(
    after: dict[str, Any], before: dict[str, Any], questions: list[dict[str, Any]]
) -> dict[str, Any]:
    """Per config in both reports: metrics of the two groups before and after, the appendix
    questions' ranks, the other questions whose ranks moved, and the bootstrap."""
    appendix = appendix_question_ids(questions)
    old = {c["name"]: c for c in before["configs"]}
    out: dict[str, Any] = {"appendix_questions": sorted(appendix), "configs": []}
    for config in after["configs"]:
        prior = old.get(config["name"])
        if prior is None:
            continue
        a, b = _records(config), _records(prior)
        ids = [i for i in a if i in b]
        groups = {"appendix": [i for i in ids if i in appendix]}
        groups["other"] = [i for i in ids if i not in appendix]
        row: dict[str, Any] = {"config": config["name"], "groups": {}}
        for name, members in groups.items():
            row["groups"][name] = {
                "n": len(members),
                "before": mean_metrics([question_metrics(b[i]["gold_ranks"]) for i in members]),
                "after": mean_metrics([question_metrics(a[i]["gold_ranks"]) for i in members]),
            }
        row["appendix_ranks"] = {
            i: {"before": b[i]["gold_ranks"], "after": a[i]["gold_ranks"]}
            for i in groups["appendix"]
        }
        row["other_moved"] = {
            i: {"before": b[i]["gold_ranks"], "after": a[i]["gold_ranks"]}
            for i in groups["other"]
            if b[i]["gold_ranks"] != a[i]["gold_ranks"]
        }
        if config["name"] == BOOTSTRAP_CONFIG and groups["other"]:
            row["bootstrap_other"] = {
                metric: paired_bootstrap(
                    [question_metrics(a[i]["gold_ranks"])[metric] for i in groups["other"]],
                    [question_metrics(b[i]["gold_ranks"])[metric] for i in groups["other"]],
                )
                for metric in ("recall@5", "mrr@10")
            }
        out["configs"].append(row)
    return out


def comparison_text(result: dict[str, Any], names: tuple[str, str]) -> str:
    """Markdown tables of compare_reports(): (after, before) report names."""
    lines = [
        f"Before: `{names[1]}`; after: `{names[0]}`. Appendix questions (gold changed with the"
        f" chunks): {', '.join(result['appendix_questions'])}.",
        "",
    ]
    for group, title in (("appendix", "appendix questions"), ("other", "other in-scope questions")):
        n = next((r["groups"][group]["n"] for r in result["configs"]), 0)
        head = ["config"] + [f"{label} before → after" for _, label in COMPARE_METRICS]
        rows = []
        for r in result["configs"]:
            g = r["groups"][group]
            cells = [
                f"{_f(g['before'].get(m))} → {_f(g['after'].get(m))}" for m, _ in COMPARE_METRICS
            ]
            rows.append([f"`{r['config']}`", *cells])
        lines += [f"**{title.capitalize()} ({n})**", "", *_table(head, rows), ""]
    best = next((r for r in result["configs"] if r["config"] == BOOTSTRAP_CONFIG), None)
    if best is not None:
        title = f"Gold ranks of the appendix questions, `{BOOTSTRAP_CONFIG}` (before → after):"
        lines += [title, ""]
        for qid, ranks in best["appendix_ranks"].items():
            lines.append(f"- {qid}: {ranks['before']} → {ranks['after']}")
        lines.append("")
        moved = best["other_moved"]
        lines.append(
            f"Other questions whose gold ranks moved, `{BOOTSTRAP_CONFIG}`: "
            + (", ".join(f"{i} {m['before']} → {m['after']}" for i, m in moved.items()) or "none")
            + "."
        )
        for metric, b in (best.get("bootstrap_other") or {}).items():
            lines.append(
                f"- paired bootstrap on the other questions, {metric} after − before:"
                f" {b['diff']:+.3f} [{b['ci95'][0]:+.3f}, {b['ci95'][1]:+.3f}] (n {b['n']})"
            )
    return "\n".join(lines)


def update_readme(
    section: str,
    path: Path = README_PATH,
    start: str = START,
    end: str = END,
    after: str | None = None,
) -> None:
    """Replace the README block between the start and end markers. The first time, add it after
    the `after` marker when the README has one, else before "## Development", else at the end."""
    text = path.read_text(encoding="utf-8")
    block = f"{start}\n{section}\n{end}"
    if start in text and end in text:
        head, rest = text.split(start, 1)
        tail = rest.split(end, 1)[1]
        text = head + block + tail
    elif after is not None and after in text:
        head, tail = text.split(after, 1)
        text = head + after + "\n\n" + block + tail
    elif "\n## Development" in text:
        head, tail = text.split("\n## Development", 1)
        text = head.rstrip("\n") + "\n\n" + block + "\n\n## Development" + tail
    else:
        text = text.rstrip("\n") + "\n\n" + block + "\n"
    path.write_text(text, encoding="utf-8", newline="\n")


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("report", type=Path)
    parser.add_argument("--out", type=Path, default=None, help="write the tables to this file")
    parser.add_argument("--readme", action="store_true", help="rewrite the README section")
    parser.add_argument("--chunks", type=Path, default=CHUNKS_PATH)
    parser.add_argument("--before", type=Path, default=None, help="the report before a change")
    parser.add_argument("--testset", type=Path, default=TESTSET_PATH)
    add_end_of_phase(parser)
    args = parser.parse_args(argv)

    report = json.loads(args.report.read_text(encoding="utf-8"))
    if args.readme:
        _, held_out = which_testset(report)
        start, end = section_markers(held_out)
        section = readme_section(report, args.report.name)
        update_readme(section, README_PATH, start, end, after=END if held_out else None)
        print(f"updated {README_PATH.name}")
        return 0
    if args.before:
        before = json.loads(args.before.read_text(encoding="utf-8"))
        try:
            questions = load_questions(args.testset, allow_held_out=args.end_of_phase)
        except HeldOutError as exc:
            raise SystemExit(str(exc)) from exc
        result = compare_reports(report, before, questions)
        text = comparison_text(result, (args.report.name, args.before.name))
        if args.out:
            args.out.write_text(text + "\n", encoding="utf-8", newline="\n")
            print(f"wrote {args.out}")
        else:
            print(text)
        return 0
    chunks = {c["chunk_id"]: c for c in read_chunks(args.chunks)} if args.chunks.exists() else {}
    text = full(report, chunks)
    if args.out:
        args.out.write_text(text, encoding="utf-8", newline="\n")
        print(f"wrote {args.out}")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
