"""Statistics for the retrieval report: paired bootstrap intervals, refusal calibration, misses.

All functions are pure: they take per-question values or report records and return plain dicts,
so they can be rerun on a saved report.

- paired_bootstrap: the mean difference A − B of a per-question metric and its 95% percentile
  interval over 2,000 resamples of the questions (fixed seed). Paired: each resample draws
  question indices once and uses both configs' values for them.
- calibration_table / recommend_threshold: a question is refused when its top-1 rerank score is
  below the threshold. For each threshold, the in-scope questions refused and the out-of-scope
  questions accepted; the recommendation has the fewest of both together, ties to the lower
  threshold (fewer good questions refused). It is picked on the same questions it is scored on.
- misses: each gold unit outside the top k, with the chunks ranked above it.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

RESAMPLES = 2000
SEED = 20261212
THRESHOLDS = (0.001, 0.002, 0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.5)


def paired_bootstrap(
    a: Sequence[float],
    b: Sequence[float],
    resamples: int = RESAMPLES,
    seed: int = SEED,
) -> dict[str, Any]:
    """Mean of a − b over questions and its 95% percentile bootstrap interval."""
    if len(a) != len(b):
        raise ValueError("paired values need the same questions on both sides")
    if not len(a):
        raise ValueError("no questions")
    diff = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(diff), size=(resamples, len(diff)))
    means = diff[draws].mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return {
        "n": len(diff),
        "a_mean": round(float(np.mean(a)), 4),
        "b_mean": round(float(np.mean(b)), 4),
        "diff": round(float(diff.mean()), 4),
        "ci95": [round(float(low), 4), round(float(high), 4)],
        "resamples": resamples,
        "seed": seed,
    }


def calibration_table(
    in_scope: Sequence[float],
    out_of_scope: Sequence[float],
    thresholds: Sequence[float] = THRESHOLDS,
) -> list[dict[str, Any]]:
    """Per threshold: in-scope questions refused (score < t) and out-of-scope accepted (≥ t)."""
    rows = []
    for t in thresholds:
        refused = sum(1 for s in in_scope if s < t)
        accepted = sum(1 for s in out_of_scope if s >= t)
        rows.append(
            {
                "threshold": t,
                "in_scope_refused": refused,
                "out_of_scope_accepted": accepted,
                "errors": refused + accepted,
            }
        )
    return rows


def recommend_threshold(table: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """The row with the fewest errors; ties go to the lower threshold."""
    if not table:
        raise ValueError("empty calibration table")
    return min(table, key=lambda row: (row["errors"], row["threshold"]))


def misses(records: Sequence[dict[str, Any]], k: int = 5) -> list[dict[str, Any]]:
    """Every gold unit outside the top k of an in-scope question, with the chunks above it.

    Uses gold_ranks_full (the rank among every candidate; None when the unit was not one) when
    the record has it, else gold_ranks (top 10). The chunks above come from the record's top
    list, so at most its 10 are shown."""
    out = []
    for record in records:
        ranks = record.get("gold_ranks_full") or record.get("gold_ranks") or []
        for i, rank in enumerate(ranks):
            if rank is not None and rank <= k:
                continue
            top = [hit["chunk_id"] for hit in record["top"]]
            above = top if rank is None else top[: rank - 1]
            out.append({"id": record["id"], "gold_index": i, "rank": rank, "above": above})
    return out
