"""Summaries of results.jsonl files: scores by group, cost per question, paired comparisons.

    python -m pecan_lite.stats runs/try1/results.jsonl --compare pecan,solo
"""
from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any, Iterable

GROUPS = ("context_len", "dataset", "answer_type", "task_group")


def load(paths: Iterable[str | Path]) -> list[dict[str, Any]]:
    """Records keyed by (method, id); a later line replaces an earlier one."""
    records: dict[tuple[str, str], dict[str, Any]] = {}
    for path in paths:
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                records[(r["method"], r["id"])] = r
    return list(records.values())


def _methods(records: list[dict[str, Any]], methods: list[str] | None) -> list[str]:
    present = {r["method"] for r in records}
    return [m for m in methods if m in present] if methods else sorted(present)


def _label(by: str, value: Any) -> str:
    if by == "context_len" and isinstance(value, int):
        for unit, size in (("M", 1 << 20), ("K", 1 << 10)):
            if value >= size and value % size == 0:
                return f"{value // size}{unit}"
    return str(value).replace("ANSWER_TYPE.", "")


def score_table(records: list[dict[str, Any]], metric: str = "score", by: str = "context_len", methods: list[str] | None = None) -> str:
    """Mean score (and count) per group and method, plus the mean over all questions."""
    methods = _methods(records, methods)
    cells: dict[tuple[Any, str], list[float]] = defaultdict(list)
    for r in records:
        cells[(r[by], r["method"])].append(r[metric])
    lines = [f"| {by} | " + " | ".join(methods) + " |", "|---|" + "---:|" * len(methods)]
    for group in sorted({r[by] for r in records}):
        row = [f"{mean(v):.3f} ({len(v)})" if (v := cells.get((group, m))) else "-" for m in methods]
        lines.append(f"| {_label(by, group)} | " + " | ".join(row) + " |")
    totals = []
    for m in methods:
        scores = [r[metric] for r in records if r["method"] == m]
        totals.append(f"**{mean(scores):.3f}** ({len(scores)})" if scores else "-")
    lines.append("| all | " + " | ".join(totals) + " |")
    return "\n".join(lines)


def cost_table(records: list[dict[str, Any]], methods: list[str] | None = None) -> str:
    """Per method: failures, mean tokens, sub-model calls, seconds and cost per question."""
    methods = _methods(records, methods)
    lines = [
        "| method | n | errors | no answer | tokens in | tokens out | sub calls | seconds | cost $ |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for m in methods:
        rs = [r for r in records if r["method"] == m]
        costs = [r["cost"] for r in rs if r.get("cost") is not None]
        lines.append(
            f"| {m} | {len(rs)} | {sum(r['status'] == 'error' for r in rs)} | {sum(r['status'] == 'no_answer' for r in rs)} "
            f"| {mean(r['tokens']['prompt_tokens'] for r in rs):,.0f} | {mean(r['tokens']['completion_tokens'] for r in rs):,.0f} "
            f"| {mean(r['sub_calls'] for r in rs):.1f} | {mean(r['seconds'] for r in rs):.1f} "
            f"| {f'{mean(costs):.4f}' if costs else '-'} |"
        )
    return "\n".join(lines)


def paired(records: list[dict[str, Any]], a: str, b: str, metric: str = "score", n_boot: int = 10_000, seed: int = 0) -> dict[str, Any]:
    """Mean of (a - b) over questions both methods answered, with a 95% bootstrap interval that
    resamples context windows, since questions about the same document are correlated."""
    by_id: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for r in records:
        by_id[r["id"]][r["method"]] = r
    clusters: dict[tuple, list[float]] = defaultdict(list)
    for pair in by_id.values():
        if a in pair and b in pair:
            ra = pair[a]
            clusters[(ra["dataset"], ra["context_len"], ra["window_id"])].append(ra[metric] - pair[b][metric])
    diffs = [d for ds in clusters.values() for d in ds]
    result: dict[str, Any] = {"a": a, "b": b, "metric": metric, "n": len(diffs), "windows": len(clusters)}
    if not diffs:
        return result
    sums = [sum(ds) for ds in clusters.values()]
    sizes = [len(ds) for ds in clusters.values()]
    rng = random.Random(seed)
    k = len(sums)
    boots = []
    for _ in range(n_boot):
        picks = [rng.randrange(k) for _ in range(k)]
        boots.append(sum(sums[i] for i in picks) / sum(sizes[i] for i in picks))
    boots.sort()
    result.update(
        mean_diff=mean(diffs),
        ci95=(boots[int(0.025 * n_boot)], boots[int(0.975 * n_boot) - 1]),
        wins=sum(d > 0 for d in diffs),
        ties=sum(d == 0 for d in diffs),
        losses=sum(d < 0 for d in diffs),
    )
    return result


def format_paired(p: dict[str, Any]) -> str:
    if not p["n"]:
        return f"{p['a']} - {p['b']}: no questions answered by both"
    lo, hi = p["ci95"]
    return (
        f"{p['a']} - {p['b']} ({p['metric']}): {p['mean_diff']:+.3f}, 95% CI [{lo:+.3f}, {hi:+.3f}] "
        f"over {p['n']} questions in {p['windows']} windows; {p['a']} better on {p['wins']}, worse on {p['losses']}, tied on {p['ties']}"
    )


def report(records: list[dict[str, Any]], methods: list[str] | None = None, by: str = "context_len", compare: Iterable[tuple[str, str]] = ()) -> str:
    parts = [
        "Score, official OOLONG scorer:", score_table(records, "score", by, methods), "",
        "Score, lenient scorer:", score_table(records, "score_lenient", by, methods), "",
        "Per question:", cost_table(records, methods),
    ]
    pairs = [format_paired(paired(records, a, b)) for a, b in compare]
    if pairs:
        parts += ["", "Paired differences:", *pairs]
    return "\n".join(parts)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m pecan_lite.stats", description=__doc__.splitlines()[0])
    parser.add_argument("paths", nargs="+", help="results.jsonl files")
    parser.add_argument("--by", default="context_len", choices=GROUPS)
    parser.add_argument("--methods", help="comma-separated, in the order to show them")
    parser.add_argument("--compare", action="append", default=[], metavar="A,B", help="paired difference A - B; repeatable")
    args = parser.parse_args(argv)
    records = load(args.paths)
    methods = args.methods.split(",") if args.methods else None
    compare = [tuple(c.split(",", 1)) for c in args.compare]
    print(report(records, methods, args.by, compare))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
