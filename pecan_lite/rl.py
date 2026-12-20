"""Single-GPU RL and RFT helpers around PlanEnv (prep for tasks T8-T11 in TASKS.md).

This module imports no GPU libraries so it can be developed and unit-tested locally with `--mock`:
- `split_by_window`: deterministic train/val split that never puts the same context window in both;
- `build_plan_rows`: formats (item, budget) pairs into TRL-compatible chat prompts (`prompt`) while
  keeping the large document text in an in-memory lookup map instead of Arrow dataset columns;
- `PlanReward`: TRL `GRPOTrainer`-compatible callable reward wrapper around `PlanEnv.evaluate`, with
  threaded execution, shared `ChatCache`, `None` masking for endpoint errors, metrics, and JSONL logs;
- `export_rft`: curates deduplicated, budget-compliant chat SFT data from `headroom` `samples.jsonl`
  for cold-start (T9) and iterative rejection-sampling fine-tuning (T10);
- `estimate_vram`: transparent single-GPU VRAM budget for A100 40GB / 80GB.

    python -m pecan_lite.rl estimate --vram 40
    python -m pecan_lite.rl smoke-reward --mock --synthetic 2 --budgets 1,4 --samples 4
    python -m pecan_lite.rl export-rft --samples runs/headroom1/samples.jsonl \\
        --split validation --datasets trec_coarse,spam --lengths 8k,16k,32k --out runs/rft_round1.jsonl
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from typing import Any, Iterable, Mapping, Sequence

from . import headroom, prompts as P, run
from .env import ChatCache, EnvConfig, PlanEnv, Rollout, recon
from .oolong import Item, short_type

# ---------------------------------------------------------------- model sizing (A100 40GB / 80GB)


@dataclass(frozen=True)
class ModelSpec:
    model_id: str
    params_b: float
    layers: int
    kv_heads: int
    head_dim: int
    native_ctx: int
    thinking_default: bool
    note: str

    def weights_gb(self, bytes_per_param: float = 2.0) -> float:
        return self.params_b * bytes_per_param

    def kv_kib_per_token(self, bytes_per_elem: float = 2.0) -> float:
        # 2 (K and V) * layers * kv_heads * head_dim * dtype_bytes
        return 2 * self.layers * self.kv_heads * self.head_dim * bytes_per_elem / 1024


MODELS: tuple[ModelSpec, ...] = (
    ModelSpec(
        model_id="Qwen/Qwen3-4B-Instruct-2507",
        params_b=4.0,
        layers=36,
        kv_heads=8,
        head_dim=128,
        native_ctx=262_144,
        thinking_default=False,
        note="Primary recommendation for A100 40GB: dense text-only, native 256K context, non-thinking by default.",
    ),
    ModelSpec(
        model_id="Qwen/Qwen3-1.7B",
        params_b=1.7,
        layers=28,
        kv_heads=8,
        head_dim=128,
        native_ctx=32_768,
        thinking_default=True,
        note="Lightweight fallback if higher rollout concurrency or tighter VRAM is needed (disable thinking on sub-calls).",
    ),
)


def estimate_vram(vram_gb: int = 40) -> str:
    """Summarize single-GPU BF16 weights, KV capacity and recommended settings for T7/T10/T11."""
    lines = [
        f"# Single-GPU Memory Budget ({vram_gb} GB VRAM)",
        "",
        "Planner inputs are short (~1.2K tokens: fixed 3K-char recon + question + budget) and completions are ~0.5K-1K tokens,",
        "so LoRA SFT / GRPO backward passes stay small even when the raw document is 32K-1M tokens.",
        "",
        "| Model | BF16 weights | KV / 1K tok | Standalone vLLM KV (85% util) | Concurrent 16K sub-calls | Native ctx | Mode |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for m in MODELS:
        w = m.weights_gb()
        kv_1k_mib = m.kv_kib_per_token()  # KiB/token * 1024 tokens / 1024 KiB/MiB == MiB per 1K tokens
        kv_1k_gib = kv_1k_mib / 1024
        usable_vllm = max(0.0, vram_gb * 0.85 - w - 2.0)  # ~2 GB CUDA context / activations
        conc_16k = int(usable_vllm / (kv_1k_gib * 16)) if kv_1k_gib else 0
        mode = "hybrid thinking" if m.thinking_default else "non-thinking"
        lines.append(
            f"| `{m.model_id}` | {w:.1f} GB | {kv_1k_mib:.0f} MiB | ~{usable_vllm:.1f} GB | ~{conc_16k} "
            f"| {m.native_ctx // 1024}K | {mode} |"
        )
    lines += [
        "",
        "## Phase-by-phase fit on this GPU",
        f"- **T7 Headroom / T10 Sampling (standalone vLLM)**: `--max-model-len 32768 --gpu-memory-utilization 0.85 "
        f"--enable-prefix-caching --enable-lora` (planner calls LoRA adapter, frozen sub-model calls base weights on the same engine).",
        f"- **T10 Iterative RFT (LoRA SFT, separate from vLLM)**: BF16 base (~8 GB for 4B) + LoRA r=16/grads/8-bit AdamW + "
        f"gradient checkpointing on <=3K seq length -> ~13-16 GB peak. Short rounds with per-round checkpoints fit interrupted GPU sessions.",
        f"- **T11 GRPO (TRL `GRPOTrainer`, `vllm_mode='colocate'`, `vllm_enable_sleep_mode=True`)**: "
        f"vLLM offloads during backward pass (`vllm_gpu_memory_utilization=0.45` on 40GB, `0.60` on 80GB), "
        f"leaving comfortable headroom for 4B LoRA updates (`per_device_train_batch_size=1`, `num_generations=8`, `save_steps=25`).",
    ]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- splits & datasets


def split_by_window(
    items: Sequence[Item],
    *,
    val_fraction: float = 0.15,
    seed: int = 0,
) -> tuple[list[Item], list[Item]]:
    """Split items into (train, val) by context window, stratified by (dataset, context_len).
    No context window ever appears in both splits; cells with only 1 window stay in train."""
    if not 0.0 <= val_fraction < 1.0:
        raise ValueError(f"val_fraction must be in [0, 1), not {val_fraction}")
    cells: dict[tuple[str, int], dict[str, list[Item]]] = defaultdict(lambda: defaultdict(list))
    for item in items:
        cells[(item.dataset, item.context_len)][item.window_id].append(item)
    rng = random.Random(seed)
    train: list[Item] = []
    val: list[Item] = []
    for key in sorted(cells):
        windows = sorted(cells[key])
        if val_fraction == 0.0 or len(windows) < 2:
            for w in windows:
                train.extend(cells[key][w])
            continue
        order = list(windows)
        rng.shuffle(order)
        n_val = min(len(order) - 1, max(1, round(len(order) * val_fraction)))
        val_set = set(order[:n_val])
        for w in windows:
            (val if w in val_set else train).extend(cells[key][w])
    return train, val


def _recon_cache(items: Sequence[Item], recon_chars: int) -> dict[tuple[str, int, str], str]:
    """Compute the deterministic recon summary once per unique context window."""
    cache: dict[tuple[str, int, str], str] = {}
    for item in items:
        key = (item.dataset, item.context_len, item.window_id)
        if key not in cache:
            cache[key] = recon(item.context, recon_chars)
    return cache


def build_plan_rows(
    items: Sequence[Item],
    budgets: Sequence[int],
    config: EnvConfig | None = None,
    *,
    mode: str = "sample",
    seed: int = 0,
) -> tuple[list[dict[str, Any]], dict[str, Item]]:
    """Build TRL-ready prompt rows and an id -> Item map (keeping raw context out of dataset rows).
    mode='sample' picks one budget per item; mode='all' expands every (item, budget) pair."""
    if not budgets:
        raise ValueError("budgets must not be empty")
    if mode not in ("sample", "all"):
        raise ValueError(f"mode must be 'sample' or 'all', not {mode!r}")
    cfg = config or EnvConfig()
    system = P.plan1_system(cfg.prompt_values())
    recons = _recon_cache(items, cfg.recon_chars)
    rng = random.Random(seed)
    rows: list[dict[str, Any]] = []
    item_map: dict[str, Item] = {}
    for item in items:
        item_map[item.id] = item
        summary = recons[(item.dataset, item.context_len, item.window_id)]
        chosen = [rng.choice(budgets)] if mode == "sample" else list(budgets)
        for budget in chosen:
            user = P.PLAN1_USER.format(recon=summary, question=item.question, budget=budget)
            rows.append({
                "prompt": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                "item_id": item.id,
                "budget": int(budget),
                "dataset": item.dataset,
                "context_len": item.context_len,
                "window_id": item.window_id,
                "answer_type": short_type(item.answer_type),
            })
    return rows, item_map


# ---------------------------------------------------------------- TRL GRPO reward adapter


def extract_completion_text(completion: Any) -> str:
    """Accept plain strings or TRL chat completions ([{'role': 'assistant', 'content': '...'}])."""
    if isinstance(completion, str):
        return completion
    if isinstance(completion, dict):
        return str(completion.get("content") or "")
    if isinstance(completion, Sequence):
        parts = [str(m.get("content") or "") for m in completion if isinstance(m, dict)]
        return "\n".join(p for p in parts if p)
    return str(completion or "")


class PlanReward:
    """TRL `GRPOTrainer`-compatible reward callable backed by `PlanEnv.evaluate`.

    Evaluates a batch of completions in parallel threads sharing `env.cache`. Endpoint errors
    (`status == 'error'`) return `None` by default so TRL masks them instead of training on 0.
    """

    def __init__(
        self,
        env: PlanEnv,
        items: Mapping[str, Item],
        *,
        workers: int = 8,
        on_error: str = "none",
        log_path: str | Path | None = None,
    ) -> None:
        if on_error not in ("none", "zero"):
            raise ValueError(f"on_error must be 'none' or 'zero', not {on_error!r}")
        self.__name__ = "pecan_plan_reward"
        self.env = env
        self.items = items
        self.workers = max(1, workers)
        self.on_error = on_error
        self.log_path = Path(log_path) if log_path is not None else None
        if self.log_path is not None:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self.step = 0
        self.last_metrics: dict[str, Any] = {}
        self.totals: Counter = Counter()

    def __call__(
        self,
        completions: Sequence[Any],
        item_id: Sequence[str],
        budget: Sequence[int],
        **kwargs: Any,
    ) -> list[float | None]:
        n = len(completions)
        if not (len(item_id) == len(budget) == n):
            raise ValueError(f"length mismatch: completions={n}, item_id={len(item_id)}, budget={len(budget)}")
        if n == 0:
            return []

        texts = [extract_completion_text(c) for c in completions]
        tasks = [(self.items[str(qid)], int(b), text) for qid, b, text in zip(item_id, budget, texts)]
        start = time.monotonic()
        with ThreadPoolExecutor(max_workers=min(self.workers, n)) as pool:
            rollouts: list[Rollout] = list(pool.map(lambda t: self.env.evaluate(*t), tasks))
        wall = round(time.monotonic() - start, 2)

        with self._lock:
            self.step += 1
            step = self.step
            metrics = _rollout_metrics(rollouts, wall)
            metrics["step"] = step
            self.last_metrics = metrics
            self.totals["rollouts"] += n
            for r in rollouts:
                self.totals[f"status.{r.status}"] += 1
            if self.log_path is not None:
                with self.log_path.open("a", encoding="utf-8") as f:
                    for qid, b, r in zip(item_id, budget, rollouts):
                        f.write(json.dumps({
                            "step": step, "item_id": str(qid), "budget": int(b), "status": r.status,
                            "reward": r.reward, "score": r.score, "sub_calls": r.sub_calls,
                            "sub_calls_physical": r.sub_calls_physical, "cache_hits": r.cache_hits,
                            "llm_rounds": r.llm_rounds, "seconds": r.seconds, "plan_stats": r.plan_stats,
                            "usage": r.usage, "error": r.error,
                        }, ensure_ascii=False) + "\n")
                    f.flush()

        return [
            None if (r.status == "error" and self.on_error == "none") else float(r.reward)
            for r in rollouts
        ]


def _rollout_metrics(rollouts: Sequence[Rollout], wall_seconds: float) -> dict[str, Any]:
    counts = Counter(r.status for r in rollouts)
    n = len(rollouts)
    valid = [r for r in rollouts if r.status != "error"]
    phys_cached = sum(
        r.usage.get("sub", {}).get("calls", 0) + r.usage.get("finalizer", {}).get("calls", 0)
        for r in rollouts
    )
    hits = sum(r.cache_hits for r in rollouts)
    prompt_tok = sum(u.get("prompt_tokens", 0) for r in rollouts for u in r.usage.values())
    cached_tok = sum(u.get("cached_tokens", 0) for r in rollouts for u in r.usage.values())
    return {
        "n": n,
        "wall_seconds": wall_seconds,
        "statuses": dict(counts),
        "mean_reward": mean(r.reward for r in valid) if valid else 0.0,
        "valid_rate": sum(r.status not in headroom.UNPARSED and r.status != "error" for r in rollouts) / n,
        "over_budget_rate": counts["budget_exceeded"] / n,
        "error_rate": counts["error"] / n,
        "mean_sub_calls": mean(r.sub_calls for r in rollouts),
        "mean_sub_calls_physical": mean(r.sub_calls_physical for r in rollouts),
        "local_cache_hit_rate": hits / (phys_cached + hits) if (phys_cached + hits) else None,
        "prefix_cache_hit_rate": cached_tok / prompt_tok if prompt_tok else None,
        "mean_llm_rounds": mean(r.llm_rounds for r in rollouts),
        "mean_seconds": mean(r.seconds for r in rollouts),
    }


# ---------------------------------------------------------------- RFT / cold-start curation


def _stratified_cap(examples: list[dict[str, Any]], cap: int, seed: int) -> list[dict[str, Any]]:
    """Keep at most `cap` examples, drawing round-robin across (dataset, context_len, answer_type)
    so a small cold-start SFT set stays balanced across task types."""
    if len(examples) <= cap:
        return examples
    buckets: dict[tuple[str, int, str], list[dict[str, Any]]] = defaultdict(list)
    for ex in examples:
        m = ex["meta"]
        buckets[(m["dataset"], m["context_len"], m["answer_type"])].append(ex)
    rng = random.Random(seed)
    keys = sorted(buckets)
    for k in keys:
        rng.shuffle(buckets[k])
    rng.shuffle(keys)
    picked: list[dict[str, Any]] = []
    while len(picked) < cap and any(buckets.values()):
        for k in keys:
            if buckets[k] and len(picked) < cap:
                picked.append(buckets[k].pop())
    return picked


def export_rft(
    sample_paths: Sequence[str | Path],
    items: Mapping[str, Item],
    *,
    min_reward: float = 1.0,
    allow_exec_error: bool = False,
    max_per_pair: int = 1,
    max_examples: int | None = None,
    canonical: bool = False,
    config: EnvConfig | None = None,
    seed: int = 0,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Select verified, within-budget plan samples from headroom `samples.jsonl` files and format
    them as chat SFT examples. Prefers higher reward, fewer sub-calls, fewer rounds, shorter text."""
    cfg = config or EnvConfig()
    allowed = ("ok", "exec_error") if allow_exec_error else ("ok",)
    scanned = 0
    skipped: Counter = Counter()
    grouped: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for path in sample_paths:
        for r in headroom.load_samples(Path(path)):
            if r.get("arm") != "plan":
                continue
            scanned += 1
            status = r.get("status")
            if status not in allowed:
                skipped[f"status:{status}"] += 1
                continue
            if float(r.get("reward", 0.0)) < min_reward:
                skipped["low_reward"] += 1
                continue
            plan = r.get("plan")
            if not isinstance(plan, dict) or not plan.get("steps"):
                skipped["missing_plan"] += 1
                continue
            qid = str(r["id"])
            if qid not in items:
                skipped["missing_item"] += 1
                continue
            grouped[(qid, int(r["budget"]))].append(r)

    system = P.plan1_system(cfg.prompt_values())
    needed_items = [items[qid] for qid, _ in grouped]
    recons = _recon_cache(needed_items, cfg.recon_chars)

    examples: list[dict[str, Any]] = []
    deduped = 0
    for (qid, budget) in sorted(grouped):
        item = items[qid]
        candidates = sorted(
            grouped[(qid, budget)],
            key=lambda r: (
                -float(r.get("reward", 0.0)),
                int(r.get("sub_calls", 0)),
                int(r.get("llm_rounds", 0)),
                len(str(r.get("completion") or "")),
                int(r.get("sample", 0)),
            ),
        )
        seen_plans: set[str] = set()
        kept_here = 0
        summary = recons[(item.dataset, item.context_len, item.window_id)]
        user = P.PLAN1_USER.format(recon=summary, question=item.question, budget=budget)
        for r in candidates:
            plan_key = json.dumps(r["plan"], sort_keys=True, ensure_ascii=False)
            if plan_key in seen_plans:
                deduped += 1
                continue
            seen_plans.add(plan_key)
            assistant = (
                json.dumps(r["plan"], ensure_ascii=False)
                if canonical
                else str(r.get("completion") or json.dumps(r["plan"], ensure_ascii=False)).strip()
            )
            examples.append({
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                    {"role": "assistant", "content": assistant},
                ],
                "meta": {
                    "id": qid,
                    "dataset": item.dataset,
                    "context_len": item.context_len,
                    "window_id": item.window_id,
                    "answer_type": short_type(item.answer_type),
                    "budget": budget,
                    "sample": int(r.get("sample", 0)),
                    "status": r["status"],
                    "reward": float(r["reward"]),
                    "sub_calls": int(r.get("sub_calls", 0)),
                    "llm_rounds": int(r.get("llm_rounds", 0)),
                },
            })
            kept_here += 1
            if kept_here >= max_per_pair:
                break

    before_cap = len(examples)
    if max_examples is not None and len(examples) > max_examples:
        examples = _stratified_cap(examples, max_examples, seed)

    summary = {
        "scanned": scanned,
        "kept": len(examples),
        "before_cap": before_cap,
        "deduped": deduped,
        "skipped": dict(skipped),
        "by_dataset": dict(Counter(e["meta"]["dataset"] for e in examples)),
        "by_length": dict(Counter(e["meta"]["context_len"] for e in examples)),
        "by_budget": dict(Counter(e["meta"]["budget"] for e in examples)),
        "by_answer_type": dict(Counter(e["meta"]["answer_type"] for e in examples)),
        "mean_reward": mean(e["meta"]["reward"] for e in examples) if examples else 0.0,
        "mean_sub_calls": mean(e["meta"]["sub_calls"] for e in examples) if examples else 0.0,
    }
    return examples, summary


# ---------------------------------------------------------------- command line


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="python -m pecan_lite.rl", description="Single-GPU RL and RFT helpers.")
    sub = p.add_subparsers(dest="cmd", required=True)

    est = sub.add_parser("estimate", help="print single-GPU VRAM budget and recommended settings")
    est.add_argument("--vram", type=int, default=40, help="GPU memory in GB (default: 40)")

    exp = sub.add_parser("export-rft", help="extract verified chat SFT data from headroom samples.jsonl")
    exp.add_argument("--samples", nargs="+", required=True, help="one or more headroom samples.jsonl files")
    run.add_question_args(exp)
    exp.add_argument("--min-reward", type=float, default=1.0, help="minimum reward to keep (default: 1.0)")
    exp.add_argument("--allow-exec-error", action="store_true", help="also keep samples whose status is exec_error")
    exp.add_argument("--max-per-pair", type=int, default=1, help="max plans per (question, budget) (default: 1)")
    exp.add_argument("--max-examples", type=int, help="optional stratified cap on total examples")
    exp.add_argument("--canonical", action="store_true", help="write normalized JSON plan instead of raw completion")
    exp.add_argument("--out", required=True, help="output JSONL path")

    smk = sub.add_parser("smoke-reward", help="verify build_plan_rows + PlanReward end to end (offline with --mock)")
    smk.add_argument("--mock", action="store_true", help="use the rule-based mock planner and sub-model")
    run.add_question_args(smk)
    smk.add_argument("--budgets", default="1,4", help="comma-separated budgets (default: 1,4)")
    smk.add_argument("--samples", type=int, default=4, help="completions per prompt (default: 4)")
    smk.add_argument("--temperature", type=float, default=1.0)
    smk.add_argument("--workers", type=int, default=4)
    smk.add_argument("--log", help="optional JSONL rollout log path")

    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.cmd == "estimate":
        print(estimate_vram(args.vram), end="")
        return 0

    if args.cmd == "export-rft":
        items = {item.id: item for item in run.select_items(args)}
        examples, info = export_rft(
            args.samples,
            items,
            min_reward=args.min_reward,
            allow_exec_error=args.allow_exec_error,
            max_per_pair=args.max_per_pair,
            max_examples=args.max_examples,
            canonical=args.canonical,
            seed=args.seed,
        )
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8") as f:
            for ex in examples:
                f.write(json.dumps(ex, ensure_ascii=False) + "\n")
        print(
            f"Exported {info['kept']} SFT examples to {out} "
            f"(scanned={info['scanned']}, deduped={info['deduped']}, mean_reward={info['mean_reward']:.3f}, "
            f"mean_sub_calls={info['mean_sub_calls']:.2f})"
        )
        if info["by_answer_type"]:
            print("  answer types:", ", ".join(f"{k} {v}" for k, v in sorted(info["by_answer_type"].items())))
        if info["skipped"]:
            print("  skipped:", ", ".join(f"{k}={v}" for k, v in sorted(info["skipped"].items())))
        return 0

    if args.cmd == "smoke-reward":
        if not args.mock:
            sys.exit("smoke-reward only runs offline with --mock (use headroom.py for live endpoints)")
        from .mock import HeuristicChat

        items = run.select_items(args)
        if not items:
            sys.exit("no questions match the selection")
        budgets = [int(x) for x in args.budgets.split(",") if x.strip()]
        cfg = EnvConfig()
        rows, item_map = build_plan_rows(items, budgets, cfg, mode="sample", seed=args.seed)
        env = PlanEnv(HeuristicChat(), config=cfg, cache=ChatCache())
        reward_fn = PlanReward(env, item_map, workers=args.workers, log_path=args.log)

        completions: list[list[dict[str, str]]] = []
        qids: list[str] = []
        bs: list[int] = []
        for row in rows:
            for g in range(args.samples):
                planner = HeuristicChat(temperature=args.temperature, seed=f"{args.seed}/{row['item_id']}/{row['budget']}/{g}")
                reply = planner.complete(row["prompt"]).content
                completions.append([{"role": "assistant", "content": reply}])
                qids.append(row["item_id"])
                bs.append(row["budget"])

        scores = reward_fn(completions, item_id=qids, budget=bs)
        m = reward_fn.last_metrics
        hit = f"{m['local_cache_hit_rate']:.0%}" if m["local_cache_hit_rate"] is not None else "-"
        print(
            f"Evaluated {len(scores)} rollouts ({len(rows)} prompts x {args.samples}) in {m['wall_seconds']:.2f}s: "
            f"mean_reward={m['mean_reward']:.3f}, valid={m['valid_rate']:.0%}, "
            f"over_budget={m['over_budget_rate']:.0%}, local_cache_hit={hit}"
        )
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
