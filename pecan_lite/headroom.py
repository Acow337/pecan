"""Headroom test (task T4 in TASKS.md): how much better the best of N sampled plans is than one plan.

For each question and budget, the planner gets one prompt and N samples are drawn from it (temperature
1.0 by default). Each plan runs in the plan environment (env.PlanEnv), where the frozen sub-model and
finalizer work at temperature 0 and share answers through a cache. The summary gives, by budget,
context length and answer type:
- pass@1: the mean reward of one sample;
- best@k: the expected best reward of k samples drawn from the N, computed exactly from all of them;
  for 0/1 rewards it is the usual unbiased pass@k;
- how often plans are valid and how often they exceed the budget;
- sub-model calls, LLM rounds on the critical path, tokens and seconds per sample.
If best@16 is well above pass@1, reinforcement learning has room to improve the planner. With
`--arms plan,solo` the open agent (`solo`) is sampled N times as well, at the same temperature and
with the same budget, for comparison.

    # no model calls: rule-based mock models on synthetic documents
    python -m pecan_lite.headroom --mock --synthetic 3 --budgets 2,4 --samples 8 --arms plan,solo

    # questions made by `python -m pecan_lite.synth make --out runs/synth`
    python -m pecan_lite.headroom --mock --generated runs/synth --lengths 4k --per-cell 6

    # a vLLM server on this machine; MODEL is the name it serves
    python -m pecan_lite.headroom --split validation --datasets trec_coarse,spam --lengths 8k,16k,32k \\
        --budgets 4,16 --samples 16 --model MODEL --base-url http://localhost:8000/v1 --api-key-env none \\
        --out runs/headroom1

Outputs in --out: manifest.json (settings the samples depend on), invocations.jsonl, samples.jsonl (one
line per sample, with the planner's reply and plan), errors.jsonl (samples lost to failing model
endpoints) and summary.md. Running again with the same --out adds the missing samples, including the
ones that failed, and refuses to mix in samples made with other models, prompts or settings.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, fields, replace
from pathlib import Path
from statistics import mean, median, pstdev
from typing import Any, Callable, Iterable, Sequence

from . import __version__, prompts, run, stats
from .env import CachedChat, ChatCache, EnvConfig, PlanEnv
from .llm import ChatClient, OpenAIChat
from .methods import Config, Models, run_method
from .oolong import Item, score, short_type

ARMS = ("plan", "solo")
UNPARSED = ("no_json", "invalid_plan")  # statuses of plans that never ran
GROUPS = ("budget", "context_len", "answer_type")
# environment settings that do not change samples, so a run may resume with other values
_NOT_FINGERPRINTED = {"workspace_dir", "keep_workspace", "map_workers", "cache"}


# ---------------------------------------------------------------- statistics


def expected_max(scores: Sequence[float], k: int) -> float:
    """The expected best of k scores drawn without replacement from `scores`. With the scores sorted,
    the i-th smallest is the best of C(i-1, k-1) of the C(n, k) subsets of size k."""
    n = len(scores)
    if not 1 <= k <= n:
        raise ValueError(f"k must be between 1 and the number of scores ({n}), not {k}")
    ordered = sorted(scores)
    return sum(math.comb(i - 1, k - 1) * s for i, s in enumerate(ordered, 1) if i >= k) / math.comb(n, k)


def per_question(records: Iterable[dict[str, Any]], ks: Sequence[int]) -> list[dict[str, Any]]:
    """One row per arm, question and budget: its metrics over its samples."""
    groups: dict[tuple, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        groups[(r["arm"], r["id"], r["budget"])].append(r)
    rows = []
    for (arm, qid, budget), rs in groups.items():
        rewards = [r["reward"] for r in rs]
        row = {
            "arm": arm, "id": qid, "budget": budget, "context_len": rs[0]["context_len"], "dataset": rs[0]["dataset"],
            "answer_type": short_type(rs[0]["answer_type"]), "samples": len(rs),
            "pass@1": mean(rewards), "sd": pstdev(rewards),
            **{f"best@{k}": expected_max(rewards, k) for k in ks if k <= len(rs)},
            "sub_calls": mean(r["sub_calls"] for r in rs),
            "llm_rounds": mean(r["llm_rounds"] for r in rs),
            "policy_tokens": mean(r["tokens"]["policy_completion"] for r in rs),
            "total_tokens": mean(r["tokens"]["total"] for r in rs),
            "seconds": mean(r["seconds"] for r in rs),
        }
        if arm == "plan":
            row["valid"] = mean(r["status"] not in UNPARSED for r in rs)
            row["over_budget"] = mean(r["status"] == "budget_exceeded" for r in rs)
        rows.append(row)
    return rows


def _cells(rows: list[dict[str, Any]], key: str, fmt: str) -> str:
    values = [r[key] for r in rows if key in r]
    if not values:
        return "-"
    text = format(mean(values), fmt)
    return text if len(values) == len(rows) else text + "*"  # some questions have too few samples


def summary_table(rows: list[dict[str, Any]], by: str | None, ks: Sequence[int]) -> str:
    """Means over pairs of question and budget, per arm and value of `by` (all pairs together when `by` is
    None)."""
    cells: dict[tuple, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        cells[(r[by] if by else "all", r["arm"])].append(r)
    shown = [k for k in ks if k > 1 and any(f"best@{k}" in r for r in rows)]
    big = max(shown, default=None)
    header = [by or "", "arm", "n", "pass@1", *(f"best@{k}" for k in shown),
              *([f"best@{big} - pass@1"] if big else []), "sd", "valid", "over budget", "sub calls", "rounds",
              "policy tokens", "tokens", "seconds"]
    lines = ["| " + " | ".join(header) + " |", "|---|---|" + "---:|" * (len(header) - 2)]
    for value, arm in sorted(cells, key=lambda c: (c[0], ARMS.index(c[1]) if c[1] in ARMS else 9)):
        qs = cells[(value, arm)]
        gap = [r[f"best@{big}"] - r["pass@1"] for r in qs if f"best@{big}" in r] if big else []
        row = [stats._label(by, value) if by else "all", arm, str(len(qs)), _cells(qs, "pass@1", ".3f"),
               *(_cells(qs, f"best@{k}", ".3f") for k in shown),
               *([(format(mean(gap), "+.3f") + ("*" if len(gap) < len(qs) else "")) if gap else "-"] if big else []),
               _cells(qs, "sd", ".3f"), _cells(qs, "valid", ".0%"), _cells(qs, "over_budget", ".0%"),
               _cells(qs, "sub_calls", ".1f"), _cells(qs, "llm_rounds", ".1f"), _cells(qs, "policy_tokens", ".0f"),
               _cells(qs, "total_tokens", ".0f"), _cells(qs, "seconds", ".1f")]
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def status_table(records: list[dict[str, Any]]) -> str:
    counts = Counter((r["arm"], r["status"]) for r in records)
    order = ["ok", "exec_error", "no_answer", "budget_exceeded", "no_json", "invalid_plan"]
    statuses = [s for s in order if any(k[1] == s for k in counts)] + sorted({s for _, s in counts} - set(order))
    lines = ["| arm | " + " | ".join(statuses) + " | samples |", "|---|" + "---:|" * (len(statuses) + 1)]
    for arm in [a for a in ARMS if any(k[0] == a for k in counts)]:
        total = sum(n for (a, _), n in counts.items() if a == arm)
        lines.append(f"| {arm} | " + " | ".join(f"{counts[(arm, s)] / total:.0%}" for s in statuses) + f" | {total} |")
    return "\n".join(lines)


def _percentile(values: Sequence[float], q: float) -> float:
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, math.ceil(q * len(ordered)) - 1))
    return ordered[idx]


def throughput_stats(records: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Per-arm timing, sub-call counts and cache hit rates, plus per-role token and prefix-cache totals."""
    by_arm: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_role: dict[str, dict[str, int]] = defaultdict(lambda: {"calls": 0, "prompt": 0, "cached": 0, "completion": 0})
    for r in records:
        by_arm[r["arm"]].append(r)
        for role, u in (r.get("usage") or {}).items():
            agg = by_role[role]
            agg["calls"] += u.get("calls", 0)
            agg["prompt"] += u.get("prompt_tokens", 0)
            agg["cached"] += u.get("cached_tokens", 0)
            agg["completion"] += u.get("completion_tokens", 0)

    arm_rows = []
    for arm in [a for a in ARMS if a in by_arm] + sorted(set(by_arm) - set(ARMS)):
        rs = by_arm[arm]
        secs = [float(r["seconds"]) for r in rs]
        logical = sum(r.get("sub_calls", 0) for r in rs)
        has_phys = any("sub_calls_physical" in r for r in rs)
        physical = sum(r.get("sub_calls_physical", 0) for r in rs) if has_phys else None
        hits = sum(r.get("cache_hits", 0) for r in rs)
        cached_roles = ("sub", "finalizer") if arm == "plan" else ("sub",)
        phys_cached = 0
        for r in rs:
            usage = r.get("usage")
            if usage is not None:
                phys_cached += sum(usage.get(role, {}).get("calls", 0) for role in cached_roles)
            elif "sub_calls_physical" in r:
                phys_cached += r["sub_calls_physical"]
        local_total = phys_cached + hits
        prompt = sum(u.get("prompt_tokens", 0) for r in rs for u in (r.get("usage") or {}).values())
        cached = sum(u.get("cached_tokens", 0) for r in rs for u in (r.get("usage") or {}).values())
        completion = sum(u.get("completion_tokens", 0) for r in rs for u in (r.get("usage") or {}).values())
        arm_rows.append({
            "arm": arm,
            "samples": len(rs),
            "mean_s": mean(secs),
            "median_s": median(secs),
            "p90_s": _percentile(secs, 0.9),
            "sub_calls_logical": logical,
            "sub_calls_physical": physical,
            "cache_hits": hits,
            "local_cache_rate": hits / local_total if local_total else None,
            "prompt_tokens": prompt,
            "cached_tokens": cached,
            "completion_tokens": completion,
            "prefix_cache_rate": cached / prompt if prompt else None,
        })

    role_order = ("planner", "solo", "sub", "finalizer")
    role_rows = []
    for role in [k for k in role_order if k in by_role] + sorted(set(by_role) - set(role_order)):
        agg = by_role[role]
        role_rows.append({
            "role": role,
            "calls": agg["calls"],
            "prompt_tokens": agg["prompt"],
            "cached_tokens": agg["cached"],
            "completion_tokens": agg["completion"],
            "prefix_cache_rate": agg["cached"] / agg["prompt"] if agg["prompt"] else None,
        })
    return arm_rows, role_rows


def throughput_section(records: list[dict[str, Any]]) -> str:
    """Markdown tables for per-sample latency, local ChatCache hits and vLLM prefix-cache hits."""
    arm_rows, role_rows = throughput_stats(records)
    lines = [
        "| arm | samples | mean s | median s | p90 s | sub calls (log / phys) | local cache hit | prefix cache hit | prompt tok | cached tok | completion tok |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in arm_rows:
        calls = (f"{r['sub_calls_logical']} / {r['sub_calls_physical']}"
                 if r["sub_calls_physical"] is not None else str(r["sub_calls_logical"]))
        local_hit = f"{r['local_cache_rate']:.0%}" if r["local_cache_rate"] is not None else "-"
        prefix_hit = f"{r['prefix_cache_rate']:.0%}" if r["prefix_cache_rate"] is not None else "-"
        lines.append(
            f"| {r['arm']} | {r['samples']} | {r['mean_s']:.2f} | {r['median_s']:.2f} | {r['p90_s']:.2f} "
            f"| {calls} | {local_hit} | {prefix_hit} | {r['prompt_tokens']:,} | {r['cached_tokens']:,} "
            f"| {r['completion_tokens']:,} |"
        )
    parts = ["\n".join(lines)]
    if any(r["calls"] or r["prompt_tokens"] for r in role_rows):
        rlines = [
            "| role | calls | prompt tok | cached tok | prefix hit | completion tok |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for r in role_rows:
            hit = f"{r['prefix_cache_rate']:.0%}" if r["prefix_cache_rate"] is not None else "-"
            rlines.append(
                f"| {r['role']} | {r['calls']} | {r['prompt_tokens']:,} | {r['cached_tokens']:,} "
                f"| {hit} | {r['completion_tokens']:,} |"
            )
        parts.append("\n".join(rlines))
    return "\n\n".join(parts)


def report(records: list[dict[str, Any]], ks: Sequence[int], setup: str = "") -> str:
    """summary.md: the tables, after `setup`, a line on the models."""
    if not records:
        return "# Headroom\n\nNo samples yet.\n"
    rows = per_question(records, ks)
    sizes = Counter(r["samples"] for r in rows)
    each = (f"{next(iter(sizes))} each" if len(sizes) == 1
            else ", ".join(f"{n} samples for {c}" for n, c in sorted(sizes.items(), reverse=True)))
    arms = [a for a in ARMS if any(r["arm"] == a for r in rows)]
    parts = [
        "# Headroom",
        (setup + " " if setup else "") + f"{len(records)} samples of {len(rows)} combinations of arm, question "
        f"and budget ({each}). Arms: {', '.join(arms)}.",
        "pass@1 is the mean reward of one sample and best@k the expected best reward of k samples, both "
        "averaged over the n pairs of question and budget; sd is the spread of rewards within a pair. The "
        "other columns are means per sample: valid and over budget are shares of plans, tokens are tokens "
        "actually spent (answers from the cache cost none), and policy tokens are those the sampled model "
        "wrote. * marks means over only the pairs that have enough samples.",
        "## All\n\n" + summary_table(rows, None, ks),
        "## By budget\n\n" + summary_table(rows, "budget", ks),
        "## By context length\n\n" + summary_table(rows, "context_len", ks),
        "## By answer type\n\n" + summary_table(rows, "answer_type", ks),
        "## Status of the samples\n\n" + status_table(records),
        "## Throughput and caching\n\n" + throughput_section(records),
    ]
    return "\n\n".join(parts) + "\n"


# ---------------------------------------------------------------- sampling


def solo_config(cfg: EnvConfig) -> Config:
    """The open agent's settings, matched to the environment's. The budget is set per sample."""
    return Config(sub_max_chars=cfg.sub_max_chars, records_per_chunk=cfg.records_per_chunk,
                  sub_max_tokens=cfg.sub_max_tokens, agent_max_tokens=cfg.planner_max_tokens,
                  bash_timeout=cfg.bash_timeout, max_output=cfg.max_output, map_workers=cfg.map_workers,
                  sandbox=cfg.sandbox, workspace_dir=cfg.workspace_dir, keep_workspace=cfg.keep_workspace)


def _tokens(usage: dict[str, dict[str, int]], policy: str) -> dict[str, int]:
    mine = usage.get(policy, {})
    prompt = sum(u.get("prompt_tokens", 0) for u in usage.values())
    completion = sum(u.get("completion_tokens", 0) for u in usage.values())
    cached = sum(u.get("cached_tokens", 0) for u in usage.values())
    return {
        "policy_prompt": mine.get("prompt_tokens", 0),
        "policy_completion": mine.get("completion_tokens", 0),
        "prompt": prompt,
        "completion": completion,
        "cached": cached,
        "total": prompt + completion,
    }


class Sampler:
    """Draws and scores one sample of either arm. Thread-safe: samples run in parallel."""

    def __init__(self, env: PlanEnv, policy: Callable[[str], ChatClient], *, keep_logs: bool = False) -> None:
        self.env = env
        self.policy = policy  # the sampled model (the planner, and the solo arm's agent) for a sample's tag
        self.keep_logs = keep_logs
        self.solo_cfg = solo_config(env.cfg)

    def __call__(self, arm: str, item: Item, budget: int, index: int) -> dict[str, Any]:
        meta = item.meta()
        meta["gold"] = meta.pop("answer")
        head = {"arm": arm, "id": item.id, "budget": budget, "sample": index, **meta}
        policy = self.policy(f"{arm}/{item.id}/{budget}/{index}")
        body = self._plan(item, budget, policy) if arm == "plan" else self._solo(item, budget, policy)
        return {**head, **body}

    def _plan(self, item: Item, budget: int, policy: ChatClient) -> dict[str, Any]:
        rollout = self.env.rollout(item, budget, policy)
        record = rollout.record(keep_log=self.keep_logs)
        record.pop("budget")
        if record.get("workspace") is None:
            record.pop("workspace", None)
        record["tokens"] = _tokens(rollout.usage, "planner")
        return record

    def _solo(self, item: Item, budget: int, policy: ChatClient) -> dict[str, Any]:
        sub = CachedChat(self.env.sub, self.env.cache)
        outcome = run_method("solo", item.question, item.context, Models(policy, policy, sub),
                             replace(self.solo_cfg, max_sub_calls=budget))
        failed = [s for s in outcome.stops.values() if str(s).startswith("error")]
        status = "error" if outcome.status == "error" or failed or sub.counts["error"] else outcome.status
        scores = score(outcome.answer, item)
        tools = outcome.tool_counts
        return {
            "status": status,
            "reward": scores["score"] if status != "error" else 0.0,
            **scores,
            "answer": outcome.answer,
            "sub_calls": outcome.sub_calls,
            "sub_calls_physical": sub.counts["miss"],
            "cache_hits": sub.counts["hit"] + sub.counts["joined"],
            # the agent's turns, plus each tool call that may have asked the sub-model (an upper bound)
            "llm_rounds": outcome.turns.get("solo", 0) + tools.get("llm_query", 0) + tools.get("llm_map", 0),
            "turns": outcome.turns.get("solo", 0),
            "tool_counts": tools,
            "stops": outcome.stops,
            "usage": outcome.usage,
            "tokens": _tokens(outcome.usage, "solo"),
            "seconds": outcome.seconds,
            "error": outcome.error or (failed[0] if failed else None),
        }


# ---------------------------------------------------------------- command line


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="python -m pecan_lite.headroom",
        description=__doc__.split("\n\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__.split("\n\n", 1)[1],
    )
    p.add_argument("--arms", default="plan", help="comma-separated: plan, solo (default: plan)")
    p.add_argument("--budgets", default="4,16", help="sub-model calls allowed per question (default: 4,16)")
    p.add_argument("--samples", type=int, default=16, help="samples per arm, question and budget (default: 16)")
    p.add_argument("--ks", default="1,2,4,8,16", help="k of best@k (default: 1,2,4,8,16)")
    run.add_question_args(p)

    g = p.add_argument_group("models")
    g.add_argument("--mock", action="store_true", help="rule-based mock models: no API calls, no cost")
    g.add_argument("--model", default=os.environ.get("PECAN_MODEL") or os.environ.get("OPENAI_MODEL"),
                   help="the default for every role (default: $PECAN_MODEL or $OPENAI_MODEL)")
    g.add_argument("--planner-model", help="the sampled model: the planner, and the agent of the solo arm (default: --model)")
    g.add_argument("--sub-model", default=os.environ.get("PECAN_SUB_MODEL"), help="model behind llm_query and llm_map (default: --model)")
    g.add_argument("--finalizer-model", help="default: --sub-model")
    g.add_argument("--base-url", default=os.environ.get("PECAN_BASE_URL") or os.environ.get("OPENAI_BASE_URL"),
                   help="OpenAI-compatible endpoint (default: $PECAN_BASE_URL or $OPENAI_BASE_URL)")
    g.add_argument("--api-key-env", help="environment variable holding the API key (default: PECAN_API_KEY, then OPENAI_API_KEY; 'none' for no key)")
    g.add_argument("--temperature", type=float, default=1.0,
                   help="the sampled model's temperature; the sub-model and the finalizer always use 0 (default: 1.0)")
    g.add_argument("--extra-body", type=json.loads, help="JSON added to every request")
    g.add_argument("--planner-extra-body", type=json.loads, help="JSON added to the sampled model's requests, over --extra-body")
    g.add_argument("--max-concurrency", type=int, default=32, help="API calls in flight at once (default: 32)")

    run.add_config_args(p.add_argument_group("environment"), EnvConfig)

    g = p.add_argument_group("run")
    g.add_argument("--out", help="output directory (default: runs/headroom-<date-time>)")
    g.add_argument("--workers", type=int, default=8, help="samples in parallel (default: 8)")
    g.add_argument("--keep-logs", action="store_true", help="also keep each plan's step log in samples.jsonl")
    g.add_argument("--yes", action="store_true", help="skip the confirmation before real API calls")
    g.add_argument("--summary-only", action="store_true", help="summarize the samples in --out without running anything")
    return p.parse_args(argv)


def _ints(text: str, name: str, low: int) -> list[int]:
    try:
        values = sorted({int(x) for x in text.split(",") if x.strip()})
    except ValueError:
        sys.exit(f"--{name} takes whole numbers separated by commas, not {text!r}")
    if not values or values[0] < low:
        sys.exit(f"--{name} needs numbers of at least {low}")
    return values


def build_models(args: argparse.Namespace) -> tuple[Callable[[str], ChatClient], ChatClient, ChatClient, dict[str, str]]:
    """The sampled model for a sample's tag, the sub-model and the finalizer (both at temperature 0), and
    the models' names."""
    if args.mock:
        from .mock import HeuristicChat

        def mock_policy(tag: str) -> ChatClient:
            # one per sample, seeded by its tag: a sample comes out the same however runs are split
            return HeuristicChat(temperature=args.temperature, seed=f"{args.seed}/{tag}")

        frozen = HeuristicChat()
        return mock_policy, frozen, frozen, {"planner": frozen.model, "sub": frozen.model, "finalizer": frozen.model}
    if not args.model:
        sys.exit("no model: pass --model, or set PECAN_MODEL or OPENAI_MODEL")
    key = run._api_key(args)
    limiter = threading.BoundedSemaphore(args.max_concurrency)
    names = {"planner": args.planner_model or args.model, "sub": args.sub_model or args.model}
    names["finalizer"] = args.finalizer_model or names["sub"]

    def client(name: str, temperature: float, extra: dict[str, Any] | None) -> OpenAIChat:
        return OpenAIChat(name, base_url=args.base_url, api_key=key, temperature=temperature, limiter=limiter,
                          extra_body=extra or None)

    policy = client(names["planner"], args.temperature, {**(args.extra_body or {}), **(args.planner_extra_body or {})})
    frozen: dict[str, OpenAIChat] = {}
    for role in ("sub", "finalizer"):
        frozen.setdefault(names[role], client(names[role], 0.0, args.extra_body))
    return (lambda tag: policy), frozen[names["sub"]], frozen[names["finalizer"]], names


def make_manifest(args: argparse.Namespace, cfg: EnvConfig, names: dict[str, str]) -> dict[str, Any]:
    config: dict[str, Any] = {k: v for k, v in asdict(cfg).items() if k not in _NOT_FINGERPRINTED}
    solo = asdict(solo_config(cfg))
    config["solo"] = {k: v for k, v in solo.items() if k not in run._NOT_FINGERPRINTED | {"max_sub_calls", "sandbox"}}
    return {
        "fingerprint": {
            "models": names,
            "base_url": "mock" if args.mock else args.base_url,
            "temperature": args.temperature,
            "extra_body": args.extra_body,
            "planner_extra_body": args.planner_extra_body,
            "config": config,
            "prompts": prompts.prompt_hash(),
        },
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "pecan_lite": __version__,
        "code_sha256": run._code_hash(),
        "git": run._git(),
        "python": sys.version.split()[0],
    }


def setup_line(out_dir: Path) -> str:
    """One sentence on the models, from the run's manifest."""
    path = out_dir / "manifest.json"
    if not path.exists():
        return ""
    fp = json.loads(path.read_text(encoding="utf-8"))["fingerprint"]
    m = fp["models"]
    return (f"Sampled model {m['planner']} at temperature {fp['temperature']}; sub-model {m['sub']} and "
            f"finalizer {m['finalizer']} at temperature 0.")


def load_samples(path: Path) -> list[dict[str, Any]]:
    """The samples in a samples.jsonl, one per arm, question, budget and sample number (the last wins)."""
    if not path.exists():
        return []
    found: dict[tuple, dict[str, Any]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            found[(r["arm"], r["id"], r["budget"], r["sample"])] = r
    return list(found.values())


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    ks = _ints(args.ks, "ks", 1)
    out_dir = Path(args.out or Path("runs") / time.strftime("headroom-%Y%m%d-%H%M%S"))
    samples_path = out_dir / "samples.jsonl"
    if args.summary_only:
        print(report(load_samples(samples_path), ks, setup_line(out_dir)), end="")
        return 0
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    if not arms or set(arms) - set(ARMS):
        sys.exit(f"--arms takes {' and '.join(ARMS)}, not {args.arms!r}")
    budgets = _ints(args.budgets, "budgets", 0)
    if args.samples < 1:
        sys.exit("--samples must be at least 1")
    items = run.select_items(args)
    if not items:
        sys.exit("no questions match the selection")
    if args.list:
        run.print_listing(items)
        return 0

    cfg = EnvConfig(**{f.name: getattr(args, f.name) for f in fields(EnvConfig)})
    policy, sub, finalizer, names = build_models(args)
    env = PlanEnv(sub, finalizer, cfg, cache=ChatCache() if cfg.cache else None)  # checks the sandbox now
    out_dir.mkdir(parents=True, exist_ok=True)
    run.check_manifest(out_dir, make_manifest(args, cfg, names))
    done = {(r["arm"], r["id"], r["budget"], r["sample"]) for r in load_samples(samples_path)}
    items = sorted(items, key=lambda i: (i.dataset, i.context_len, i.window_id, i.id))  # one document's questions together
    todo = [(arm, item, budget, n) for item in items for budget in budgets for arm in arms for n in range(args.samples)
            if (arm, item.id, budget, n) not in done]
    total = len(items) * len(budgets) * len(arms) * args.samples
    print(f"{len(items)} questions x {len(budgets)} budgets x {len(arms)} arms x {args.samples} samples: "
          f"{len(todo)} to run, {total - len(todo)} already in {samples_path}")
    if todo and not args.mock and not args.yes:
        run._confirm(len(todo), names, args.base_url)
    started_at = time.strftime("%Y-%m-%d %H:%M:%S")
    sampler = Sampler(env, policy, keep_logs=args.keep_logs)
    start, rewards, errors, completed = time.monotonic(), defaultdict(list), 0, 0
    phys_sub, run_prompt, run_cached = 0, 0, 0
    every = max(1, len(todo) // 20)
    pool = ThreadPoolExecutor(max_workers=max(1, args.workers))
    try:
        with samples_path.open("a", encoding="utf-8") as sink, (out_dir / "errors.jsonl").open("a", encoding="utf-8") as lost:
            futures = [pool.submit(sampler, *task) for task in todo]
            for n, future in enumerate(as_completed(futures), 1):
                r = future.result()
                failed = r["status"] == "error"
                (lost if failed else sink).write(json.dumps(r, ensure_ascii=False) + "\n")
                (lost if failed else sink).flush()
                if failed:
                    errors += 1
                    print(f"  error in {r['arm']} {r['id']} budget {r['budget']} sample {r['sample']}: "
                          f"{(r.get('error') or '').strip().splitlines()[-1:] or ['?']}", flush=True)
                else:
                    completed += 1
                    rewards[r["arm"]].append(r["reward"])
                    phys_sub += r.get("sub_calls_physical", 0)
                    run_prompt += r.get("tokens", {}).get("prompt", 0)
                    run_cached += r.get("tokens", {}).get("cached", 0)
                if n % every == 0 or n == len(todo):
                    means = ", ".join(f"{arm} {mean(v):.3f}" for arm, v in rewards.items() if v)
                    print(f"[{n}/{len(todo)}] {time.monotonic() - start:.0f}s  mean reward: {means or '-'}  "
                          f"errors: {errors}", flush=True)
    except KeyboardInterrupt:
        pool.shutdown(wait=False, cancel_futures=True)
        sys.exit(f"Interrupted. Finished samples are in {samples_path}; run again to add the rest.")
    finally:
        wall = round(time.monotonic() - start, 2)
        with (out_dir / "invocations.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps({"time": started_at, "argv": sys.argv[1:] if argv is None else argv,
                                "samples": len(todo), "completed": completed, "errors": errors,
                                "wall_seconds": wall}) + "\n")
    pool.shutdown()
    if completed:
        rate = completed / max(wall, 1e-6) * 60
        prefix = f", prefix cache {run_cached / run_prompt:.0%}" if run_prompt else ""
        print(f"Finished {completed} samples in {wall:.1f}s ({rate:.1f}/min, {phys_sub} physical sub-calls{prefix}).")
    if errors:
        print(f"{errors} samples failed at a model endpoint (see errors.jsonl); run again to retry them.")

    wanted = {item.id for item in items}
    records = [r for r in load_samples(samples_path) if r["id"] in wanted and r["budget"] in budgets and r["arm"] in arms]
    text = report(records, ks, setup_line(out_dir))
    (out_dir / "summary.md").write_text(text, encoding="utf-8")
    print("\n" + text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
