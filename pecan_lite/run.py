"""Run methods on OOLONG-synth questions (or synthetic ones) and record one line per question and method.

    # no API calls: rule-based mock model on synthetic documents
    python -m pecan_lite.run --mock --synthetic 2 --methods direct,solo,pecan,pecan_interp

    # see which OOLONG questions a selection picks, without calling any model
    python -m pecan_lite.run --split validation --datasets trec_coarse --lengths 8k,32k --per-cell 5 --list

    # questions made by `python -m pecan_lite.synth make --out runs/synth`
    python -m pecan_lite.run --mock --generated runs/synth --lengths 4k --per-cell 4

    # a real run (asks for confirmation first, since it costs money)
    python -m pecan_lite.run --split validation --datasets trec_coarse --lengths 8k --per-cell 5 \\
        --methods pecan,solo --model deepseek-chat --base-url https://api.deepseek.com \\
        --api-key-env DEEPSEEK_API_KEY --out runs/try1

Outputs in --out: manifest.json (settings that results depend on), invocations.jsonl, results.jsonl and
transcripts/<method>/<id>.json. Running again with the same --out skips finished questions; it refuses
to mix in results from different models, prompts or method settings.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import subprocess
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, fields
from pathlib import Path
from typing import Any

from . import __version__, prompts, stats
from .llm import OpenAIChat, Price
from .methods import METHODS, Config, Models, run_method
from .oolong import Item, load_items, parse_length, score, select
from .plan import plan_stats
from .sandbox import SandboxUnavailable, resolve_sandbox

PACKAGE_DIR = Path(__file__).resolve().parent
# settings that do not change results, so a run may resume with other values
_NOT_FINGERPRINTED = {"workspace_dir", "keep_workspace", "map_workers"}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="python -m pecan_lite.run",
        description=__doc__.split("\n\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__.split("\n\n", 1)[1],
    )
    p.add_argument("--methods", default="pecan", help=f"comma-separated: {', '.join(METHODS)} (default: pecan)")
    add_question_args(p)

    g = p.add_argument_group("models")
    g.add_argument("--mock", action="store_true", help="rule-based mock model: no API calls, no cost")
    g.add_argument("--model", default=os.environ.get("PECAN_MODEL") or os.environ.get("OPENAI_MODEL"),
                   help="executor model; also the default for the others (default: $PECAN_MODEL or $OPENAI_MODEL)")
    g.add_argument("--planner-model", help="default: --model")
    g.add_argument("--sub-model", default=os.environ.get("PECAN_SUB_MODEL"), help="model behind llm_query and llm_map (default: --model)")
    g.add_argument("--base-url", default=os.environ.get("PECAN_BASE_URL") or os.environ.get("OPENAI_BASE_URL"),
                   help="OpenAI-compatible endpoint (default: $PECAN_BASE_URL or $OPENAI_BASE_URL)")
    g.add_argument("--api-key-env", help="environment variable holding the API key (default: PECAN_API_KEY, then OPENAI_API_KEY; 'none' for no key)")
    g.add_argument("--temperature", type=float)
    g.add_argument("--extra-body", type=json.loads, help="JSON added to every request, e.g. '{\"enable_thinking\": false}'")
    g.add_argument("--drop-reasoning", action="store_true", help="do not send reasoning_content back in later turns")
    g.add_argument("--price", type=Price.parse, help="price of the main model in $ per million tokens: IN,OUT[,CACHED_IN]")
    g.add_argument("--sub-price", type=Price.parse, help="price of the sub-model (default: --price)")
    g.add_argument("--max-concurrency", type=int, default=16, help="API calls in flight at once (default: 16)")

    add_config_args(p.add_argument_group("method settings"), Config, {"reduce": list(prompts.REDUCE_RULES)})

    g = p.add_argument_group("run")
    g.add_argument("--out", help="output directory (default: runs/<date-time>)")
    g.add_argument("--workers", type=int, default=4, help="questions in parallel (default: 4)")
    g.add_argument("--no-transcripts", action="store_true", help="do not save the agents' messages")
    g.add_argument("--yes", action="store_true", help="skip the confirmation before real API calls")
    return p.parse_args(argv)


def add_question_args(p: argparse.ArgumentParser) -> None:
    """The options that choose questions (see select_items)."""
    g = p.add_argument_group("questions")
    g.add_argument("--synthetic", type=int, metavar="N", help="N synthetic documents, 2 questions each, instead of OOLONG")
    g.add_argument("--generated", metavar="DIR", help="questions made by `python -m pecan_lite.synth make --out DIR`, instead of OOLONG")
    g.add_argument("--split", default="validation", choices=["validation", "test"])
    g.add_argument("--datasets", help="e.g. trec_coarse,spam")
    g.add_argument("--lengths", help="context lengths in tokens, e.g. 8k,32k,128k")
    g.add_argument("--answer-types", help="e.g. LABEL,COMPARISON,NUMERIC,USER,DATE,MONTH_YEAR")
    g.add_argument("--task-groups", help="e.g. counting,user,timeline")
    g.add_argument("--ids", help="comma-separated question ids")
    g.add_argument("--per-cell", type=int, help="questions per (dataset, length) cell, spread over its windows (default: all)")
    g.add_argument("--limit", type=int, help="keep a random subset of this many questions")
    g.add_argument("--seed", type=int, default=0)
    g.add_argument("--list", action="store_true", help="show the selected questions and exit, without calling any model")


def add_config_args(g: argparse._ArgumentGroup, cls: type, choices: dict[str, list[str]] | None = None) -> None:
    """One option per field of the settings dataclass `cls`, named after it, with its default."""
    defaults = cls()
    for f in fields(cls):
        flag = "--" + f.name.replace("_", "-")
        default = getattr(defaults, f.name)
        if f.type == "bool":
            if default:
                g.add_argument("--no-" + f.name.replace("_", "-"), dest=f.name, action="store_false", help=f"turn off {f.name}")
            else:
                g.add_argument(flag, dest=f.name, action="store_true")
            continue
        kind = {"int": int, "float": float}.get(str(f.type).split(" |")[0], str)
        extra = {"choices": choices[f.name]} if choices and f.name in choices else {}
        g.add_argument(flag, dest=f.name, type=kind, default=default, help=f"default: {default}", **extra)


def _csv(text: str | None, convert=str) -> set | None:
    return {convert(x.strip()) for x in text.split(",") if x.strip()} if text else None


def select_items(args: argparse.Namespace) -> list[Item]:
    filters = dict(
        datasets=_csv(args.datasets),
        lengths=_csv(args.lengths, parse_length),
        answer_types=_csv(args.answer_types.upper() if args.answer_types else None),
        task_groups=_csv(args.task_groups),
        ids=_csv(args.ids),
        per_cell=args.per_cell,
        seed=args.seed,
    )
    if args.synthetic:
        from .mock import synthetic_items

        items = synthetic_items(args.synthetic, seed=args.seed)
    elif args.generated:
        from .synth import load_saved

        pool = load_saved(args.generated)
        if filters["datasets"]:  # generated questions name theirs synth/trec_coarse and so on
            filters["datasets"] = filters["datasets"] | {f"synth/{d}" for d in filters["datasets"]}
        rows = [{**item.meta(), "context_window_id": item.window_id} for item in pool]
        items = [pool[i] for i in select(rows, **filters)]
    else:
        items = load_items(args.split, with_context=not args.list, **filters)
    if args.limit and len(items) > args.limit:
        keep = set(random.Random(args.seed).sample(range(len(items)), args.limit))
        items = [item for i, item in enumerate(items) if i in keep]
    return items


def print_listing(items: list[Item]) -> None:
    cells = Counter((i.dataset, i.context_len) for i in items)
    kinds = Counter(i.answer_type.replace("ANSWER_TYPE.", "") for i in items)
    windows = {(i.dataset, i.context_len, i.window_id) for i in items}
    print(f"{len(items)} questions in {len(windows)} context windows")
    for (dataset, length), n in sorted(cells.items()):
        print(f"  {dataset:<12} {stats._label('context_len', length):>6}  {n}")
    print("  answer types: " + ", ".join(f"{k} {v}" for k, v in kinds.most_common()))
    if len(items) <= 40:
        for i in items:
            print(f"  {i.id}  {i.dataset}  {stats._label('context_len', i.context_len)}  {i.answer_type.replace('ANSWER_TYPE.', '')}  gold={i.answer}")


def _api_key(args: argparse.Namespace) -> str:
    if args.api_key_env and args.api_key_env.lower() == "none":
        return "EMPTY"
    names = [args.api_key_env] if args.api_key_env else ["PECAN_API_KEY", "OPENAI_API_KEY"]
    for name in names:
        if os.environ.get(name):
            return os.environ[name]
    sys.exit(f"no API key in ${' or $'.join(names)}; name the variable that holds it with --api-key-env")


def build_models(args: argparse.Namespace) -> tuple[Models, dict[str, str]]:
    if args.mock:
        from .mock import HeuristicChat

        mock = HeuristicChat()
        return Models.same(mock), {"planner": mock.model, "executor": mock.model, "sub": mock.model}
    if not args.model:
        sys.exit("no model: pass --model, or set PECAN_MODEL or OPENAI_MODEL")
    key = _api_key(args)
    limiter = threading.BoundedSemaphore(args.max_concurrency)
    names = {"planner": args.planner_model or args.model, "executor": args.model, "sub": args.sub_model or args.model}
    clients = {
        name: OpenAIChat(
            name, base_url=args.base_url, api_key=key, temperature=args.temperature, limiter=limiter,
            keep_reasoning=not args.drop_reasoning, extra_body=args.extra_body,
        )
        for name in set(names.values())
    }
    return Models(clients[names["planner"]], clients[names["executor"]], clients[names["sub"]]), names


def _git() -> dict[str, Any]:
    def git(*cmd: str) -> str:
        return subprocess.run(["git", *cmd], cwd=PACKAGE_DIR, capture_output=True, text=True, check=True).stdout.strip()

    try:
        return {"commit": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain"))}
    except (OSError, subprocess.CalledProcessError):
        return {}


def _code_hash() -> str:
    digest = hashlib.sha256()
    for path in sorted(PACKAGE_DIR.glob("*.py")):
        digest.update(path.name.encode() + path.read_bytes())
    return digest.hexdigest()[:16]


def make_manifest(args: argparse.Namespace, cfg: Config, names: dict[str, str]) -> dict[str, Any]:
    config = {k: v for k, v in asdict(cfg).items() if k not in _NOT_FINGERPRINTED}
    return {
        "fingerprint": {
            "models": names,
            "base_url": "mock" if args.mock else args.base_url,
            "temperature": args.temperature,
            "extra_body": args.extra_body,
            "keep_reasoning": not args.drop_reasoning,
            "config": config,
            "prompts": prompts.prompt_hash(),
        },
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "pecan_lite": __version__,
        "code_sha256": _code_hash(),
        "git": _git(),
        "python": sys.version.split()[0],
    }


def check_manifest(out_dir: Path, manifest: dict[str, Any]) -> None:
    path = out_dir / "manifest.json"
    if not path.exists():
        path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
        return
    old = json.loads(path.read_text())["fingerprint"]
    new = manifest["fingerprint"]
    changed = sorted(
        {f"config.{k}" for k in set(old["config"]) | set(new["config"]) if old["config"].get(k) != new["config"].get(k)}
        | {k for k in set(old) | set(new) if k != "config" and old.get(k) != new.get(k)}
    )
    if changed:
        sys.exit(f"{out_dir} holds results made with other settings ({', '.join(changed)}); use a new --out")


def finished(path: Path) -> set[tuple[str, str]]:
    if not path.exists():
        return set()
    done = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            done.add((r["method"], r["id"]))
    return done


def _cost(usage: dict[str, dict[str, int]], args: argparse.Namespace) -> float | None:
    if args.mock or not args.price:
        return None
    sub_price = args.sub_price or args.price
    return round(sum((sub_price if role == "sub" else args.price).cost(u) for role, u in usage.items()), 6)


def run_task(item: Item, method: str, models: Models, cfg: Config, args: argparse.Namespace, out_dir: Path) -> dict[str, Any]:
    outcome = run_method(method, item.question, item.context, models, cfg)
    meta = item.meta()
    meta["gold"] = meta.pop("answer")
    tokens = {k: sum(u.get(k, 0) for u in outcome.usage.values()) for k in ("prompt_tokens", "completion_tokens", "cached_tokens")}
    record = {
        **meta,
        "method": method,
        "response": outcome.answer,
        **score(outcome.answer, item),
        "status": outcome.status,
        "error": outcome.error,
        "stops": outcome.stops,
        "turns": outcome.turns,
        "plan_stats": plan_stats(outcome.plan) if outcome.plan else None,
        "plan": outcome.plan,
        "tool_counts": outcome.tool_counts,
        "sub_calls": outcome.sub_calls,
        "truncated": outcome.truncated,
        "usage": outcome.usage,
        "tokens": tokens,
        "cost": _cost(outcome.usage, args),
        "seconds": outcome.seconds,
        "workspace": outcome.workspace,
    }
    if not args.no_transcripts:
        path = out_dir / "transcripts" / method / f"{re.sub(r'[^A-Za-z0-9_.-]', '_', item.id)}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        transcript = {
            "id": item.id, "method": method, "question": item.question, "gold": item.answer,
            "response": outcome.answer, "messages": outcome.transcripts,
        }
        path.write_text(json.dumps(transcript, ensure_ascii=False, indent=1), encoding="utf-8")
    return record


def _confirm(n_tasks: int, names: dict[str, str], base_url: str | None) -> None:
    models = ", ".join(sorted(set(names.values())))
    print(f"About to send {n_tasks} tasks to {base_url or 'the default OpenAI endpoint'} ({models}); this costs money.")
    if not sys.stdin.isatty():
        sys.exit("No terminal to confirm in: pass --yes to go ahead.")
    if input("Continue? [y/N] ").strip().lower() not in ("y", "yes"):
        sys.exit("Cancelled.")


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    unknown = [m for m in methods if m not in METHODS]
    if unknown:
        sys.exit(f"unknown method(s) {', '.join(unknown)}; choose from {', '.join(METHODS)}")
    items = select_items(args)
    if not items:
        sys.exit("no questions match the selection")
    if args.list:
        print_listing(items)
        return 0

    cfg = Config(**{f.name: getattr(args, f.name) for f in fields(Config)})
    if cfg.sandbox and any(m != "direct" for m in methods):  # every other method runs the model's commands
        try:
            resolve_sandbox()
        except SandboxUnavailable as exc:
            sys.exit(str(exc))
    models, names = build_models(args)
    out_dir = Path(args.out or Path("runs") / time.strftime("%Y%m%d-%H%M%S"))
    out_dir.mkdir(parents=True, exist_ok=True)
    check_manifest(out_dir, make_manifest(args, cfg, names))
    results = out_dir / "results.jsonl"
    done = finished(results)
    todo = [(item, m) for item in items for m in methods if (m, item.id) not in done]
    print(f"{len(items)} questions x {len(methods)} methods: {len(todo)} to run, "
          f"{len(items) * len(methods) - len(todo)} already in {results}")
    if todo and not args.mock and not args.yes:
        _confirm(len(todo), names, args.base_url)
    with (out_dir / "invocations.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "argv": sys.argv[1:] if argv is None else argv,
                            "tasks": len(todo)}) + "\n")

    start = time.monotonic()
    with results.open("a", encoding="utf-8") as sink, ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futures = [pool.submit(run_task, item, m, models, cfg, args, out_dir) for item, m in todo]
        for n, future in enumerate(as_completed(futures), 1):
            r = future.result()
            sink.write(json.dumps(r, ensure_ascii=False) + "\n")
            sink.flush()
            print(f"[{n}/{len(todo)}] {r['method']:<12} {r['id']:<12} {stats._label('context_len', r['context_len']):>5} "
                  f"score={r['score']:.2f} lenient={r['score_lenient']:.2f} {r['status']:<9} "
                  f"sub={r['sub_calls']:<3} {r['seconds']:.1f}s", flush=True)
    if todo:
        print(f"done in {time.monotonic() - start:.0f}s\n")
    wanted = {item.id for item in items}
    records = [r for r in stats.load([results]) if r["id"] in wanted and r["method"] in methods]
    print(stats.report(records, methods))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
