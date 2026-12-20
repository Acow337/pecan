"""Preflight check for running pecan_lite on a new machine (any Linux distro or macOS).

Checks, without modifying the system or spending money:
1. OS / distro / kernel / user / container environment;
2. Python version and required packages (`openai`, `datasets`, `python-dateutil`), plus optional
   GPU/training packages (`torch`, `transformers`, `peft`, `trl`, `vllm`, `unsloth`, `bitsandbytes`);
3. GPU availability and VRAM (via torch or nvidia-smi) with a 40GB/80GB model recommendation;
4. Command sandbox (`sandbox-exec` on macOS, `bubblewrap` on Linux) with distro-specific fixes;
5. Shell utilities plans rely on (`bash`, `awk`, `sed`, `grep`, `sort`, `uniq`, `split`, ...);
6. Offline Hugging Face cache for `oolongbench/oolong-synth`;
7. Optional live OpenAI-compatible endpoint check (`--base-url http://localhost:8000/v1`).

    python -m pecan_lite.preflight
    python -m pecan_lite.preflight --base-url http://localhost:8000/v1
"""
from __future__ import annotations

import argparse
import importlib.metadata
import importlib.util
import json
import os
import platform
import shutil
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from . import oolong, sandbox

CORE_PACKAGES = (("openai", "openai"), ("datasets", "datasets"), ("dateutil", "python-dateutil"))
TRAIN_PACKAGES = (
    ("torch", "torch"),
    ("transformers", "transformers"),
    ("peft", "peft"),
    ("trl", "trl"),
    ("vllm", "vllm"),
    ("accelerate", "accelerate"),
    ("bitsandbytes", "bitsandbytes"),
    ("unsloth", "unsloth"),
)
SHELL_TOOLS = ("bash", "awk", "sed", "grep", "sort", "uniq", "split", "cut", "wc", "head", "tail", "python3")


def parse_os_release(text: str) -> dict[str, str]:
    info: dict[str, str] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, _, v = line.partition("=")
        info[k.strip()] = v.strip().strip('"').strip("'")
    return info


def detect_os_info() -> dict[str, Any]:
    info: dict[str, Any] = {
        "platform": sys.platform,
        "release": platform.release(),
        "machine": platform.machine(),
        "python": sys.version.split()[0],
    }
    if hasattr(os, "geteuid"):
        info["uid"] = os.geteuid()
        info["is_root"] = os.geteuid() == 0
    if sys.platform.startswith("linux"):
        os_rel = Path("/etc/os-release")
        if os_rel.exists():
            parsed = parse_os_release(os_rel.read_text(encoding="utf-8", errors="replace"))
            info["distro_id"] = parsed.get("ID", "")
            info["distro_like"] = parsed.get("ID_LIKE", "")
            info["distro_name"] = parsed.get("PRETTY_NAME") or parsed.get("NAME") or "Linux"
        else:
            info["distro_name"] = "Linux"
        info["in_container"] = Path("/.dockerenv").exists() or Path("/run/.containerenv").exists()
        for key, path in (
            ("apparmor_restrict_userns", "/proc/sys/kernel/apparmor_restrict_unprivileged_userns"),
            ("unprivileged_userns_clone", "/proc/sys/kernel/unprivileged_userns_clone"),
        ):
            p = Path(path)
            if p.exists():
                try:
                    info[key] = p.read_text(encoding="utf-8").strip()
                except OSError:
                    pass
    else:
        info["distro_name"] = platform.platform()
        info["in_container"] = False
    return info


def distro_bwrap_hint(os_info: dict[str, Any]) -> str:
    """Concise install/enable command tailored to the detected Linux distribution and container state."""
    if not str(os_info.get("platform", "")).startswith("linux"):
        return ""
    tokens = f"{os_info.get('distro_id', '')} {os_info.get('distro_like', '')}".lower().split()
    if any(t in tokens for t in ("ubuntu", "debian")):
        install = "sudo apt-get update && sudo apt-get install -y bubblewrap"
    elif any(t in tokens for t in ("rhel", "fedora", "centos", "rocky", "almalinux")):
        install = "sudo dnf install -y bubblewrap"
    elif "arch" in tokens:
        install = "sudo pacman -S bubblewrap"
    elif any(t in tokens for t in ("suse", "opensuse")):
        install = "sudo zypper install -y bubblewrap"
    else:
        install = "install the `bubblewrap` package using your distro's package manager"
    hints = [f"Install bwrap: {install}"]
    if os_info.get("in_container"):
        hints.append(
            "Container detected: bwrap needs `--privileged` or `--security-opt seccomp=unconfined "
            "--security-opt apparmor=unconfined --security-opt systempaths=unconfined` (and host userns enabled)."
        )
    elif os_info.get("apparmor_restrict_userns") == "1" and not os_info.get("is_root"):
        hints.append(
            "AppArmor restricts unprivileged userns (`apparmor_restrict_unprivileged_userns=1`): "
            "add `/etc/apparmor.d/bwrap` (see pecan_lite/README.md) or run "
            "`sudo sysctl -w kernel.apparmor_restrict_unprivileged_userns=0`."
        )
    elif os_info.get("unprivileged_userns_clone") == "0" and not os_info.get("is_root"):
        hints.append("Enable user namespaces: `sudo sysctl -w kernel.unprivileged_userns_clone=1`.")
    return "\n  ".join(hints)


def check_packages(specs: tuple[tuple[str, str], ...]) -> list[tuple[str, str | None]]:
    out: list[tuple[str, str | None]] = []
    for mod, dist in specs:
        if importlib.util.find_spec(mod) is None:
            out.append((dist, None))
            continue
        try:
            ver = importlib.metadata.version(dist)
        except importlib.metadata.PackageNotFoundError:
            ver = "installed"
        out.append((dist, ver))
    return out


def detect_gpus() -> list[dict[str, Any]]:
    if importlib.util.find_spec("torch") is not None:
        try:
            import torch  # type: ignore

            if torch.cuda.is_available():
                gpus = []
                for i in range(torch.cuda.device_count()):
                    props = torch.cuda.get_device_properties(i)
                    gpus.append({"index": i, "name": props.name, "vram_gb": round(props.total_memory / (1 << 30), 1)})
                return gpus
        except Exception:
            pass
    smi = shutil.which("nvidia-smi")
    if smi:
        try:
            res = subprocess.run(
                [smi, "--query-gpu=index,name,memory.total", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=5, check=True,
            )
            gpus = []
            for line in res.stdout.splitlines():
                parts = [p.strip() for p in line.split(",")]
                if len(parts) == 3:
                    gpus.append({"index": int(parts[0]), "name": parts[1], "vram_gb": round(float(parts[2]) / 1024, 1)})
            return gpus
        except Exception:
            pass
    return []


def gpu_recommendation(gpus: list[dict[str, Any]]) -> str:
    if not gpus:
        return "No CUDA GPU detected (OK for local mock/unit tests; A100 40GB+ needed for T7-T12)."
    vram = gpus[0]["vram_gb"]
    if vram >= 70:
        return "80GB class: Qwen/Qwen3-4B-Instruct-2507 (primary) or 8B fits comfortably with high vLLM concurrency."
    if vram >= 35:
        return "40GB class: Qwen/Qwen3-4B-Instruct-2507 (primary, --max-model-len 32768, --gpu-memory-utilization 0.85) or Qwen/Qwen3-1.7B (fallback)."
    if vram >= 20:
        return "24GB class: prefer Qwen/Qwen3-1.7B, or 4B with shorter --max-model-len / 4-bit QLoRA."
    return f"{vram:.1f}GB VRAM is tight for 32K long-context RL; prefer Qwen/Qwen3-1.7B with small concurrency."


def check_shell_tools() -> list[str]:
    return [tool for tool in SHELL_TOOLS if shutil.which(tool) is None]


def check_oolong_cache() -> dict[str, int | str]:
    result: dict[str, int | str] = {}
    for split in ("validation", "test"):
        try:
            ds = oolong.load_split(split)
            result[split] = len(ds)
        except Exception as exc:
            result[split] = f"missing ({type(exc).__name__})"
    return result


def check_endpoint(base_url: str, timeout: float = 5.0) -> tuple[bool, str]:
    url = base_url.rstrip("/") + "/models"
    req = urllib.request.Request(url, headers={"Accept": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = json.loads(resp.read().decode("utf-8", errors="replace"))
        ids = [m.get("id", "?") for m in body.get("data", []) if isinstance(m, dict)]
        return True, f"reachable ({url}); models: {', '.join(ids) if ids else 'none listed'}"
    except (urllib.error.URLError, TimeoutError, ValueError, OSError) as exc:
        return False, f"unreachable ({url}): {exc}"


def run_preflight(*, base_url: str | None = None, skip_data: bool = False) -> tuple[bool, str]:
    """Run all checks and return (all_required_ok, formatted_report)."""
    lines: list[str] = ["PECAN-lite Preflight Check", "=" * 26]
    ok = True

    os_info = detect_os_info()
    who = "root" if os_info.get("is_root") else f"uid={os_info.get('uid', '?')}"
    where = ", container" if os_info.get("in_container") else ""
    lines.append(f"[INFO] OS: {os_info['distro_name']} (kernel {os_info['release']}, {os_info['machine']}, {who}{where})")
    lines.append(f"[INFO] Python: {os_info['python']} ({sys.executable})")

    # 1. Core packages
    core = check_packages(CORE_PACKAGES)
    missing_core = [name for name, ver in core if ver is None]
    if missing_core:
        ok = False
        lines.append(f"[FAIL] Core packages missing: {', '.join(missing_core)} (install: pip install -r pecan_lite/requirements.txt)")
    else:
        lines.append("[ OK ] Core packages: " + ", ".join(f"{n}=={v}" for n, v in core))

    # 2. Training packages (informational)
    train = check_packages(TRAIN_PACKAGES)
    present_train = [f"{n}=={v}" for n, v in train if v is not None]
    absent_train = [n for n, v in train if v is None]
    lines.append("[INFO] Training stack installed: " + (", ".join(present_train) if present_train else "none"))
    if absent_train:
        lines.append("[INFO] Training stack not installed: " + ", ".join(absent_train))

    # 3. GPU (informational)
    gpus = detect_gpus()
    if gpus:
        desc = ", ".join(f"GPU {g['index']}: {g['name']} ({g['vram_gb']:.1f} GB)" for g in gpus)
        lines.append(f"[ OK ] CUDA GPU: {desc}")
    else:
        lines.append("[INFO] CUDA GPU: none detected")
    lines.append(f"       -> {gpu_recommendation(gpus)}")

    # 4. Sandbox (required unless PECAN_SANDBOX=off)
    box, problem = sandbox._detect()
    if box is not None:
        note = " (PECAN_SANDBOX=off disables it)" if sandbox.sandbox_off() else ""
        lines.append(f"[ OK ] Sandbox: {box.kind} at {box.program}{note}")
    else:
        ok = False
        lines.append(f"[FAIL] Sandbox: {problem}")
        hint = distro_bwrap_hint(os_info)
        if hint:
            lines.append("  " + hint)

    # 5. Shell utilities (required)
    missing_tools = check_shell_tools()
    if missing_tools:
        ok = False
        lines.append(f"[FAIL] Missing shell tools: {', '.join(missing_tools)}")
    else:
        lines.append(f"[ OK ] Shell tools: all {len(SHELL_TOOLS)} present")

    # 6. Offline OOLONG cache
    if not skip_data:
        cache = check_oolong_cache()
        missing_splits = [s for s, v in cache.items() if not isinstance(v, int)]
        if missing_splits:
            ok = False
            lines.append("[FAIL] OOLONG-synth offline cache: " + ", ".join(f"{k}={v}" for k, v in cache.items()))
        else:
            lines.append("[ OK ] OOLONG-synth offline cache: " + ", ".join(f"{k}={v} rows" for k, v in cache.items()))

    # 7. Optional vLLM endpoint
    if base_url:
        ep_ok, ep_msg = check_endpoint(base_url)
        if ep_ok:
            lines.append(f"[ OK ] Endpoint: {ep_msg}")
        else:
            ok = False
            lines.append(f"[FAIL] Endpoint: {ep_msg}")

    lines.append("")
    lines.append("Result: READY" if ok else "Result: NOT READY (fix [FAIL] items above)")
    return ok, "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m pecan_lite.preflight", description="Check machine readiness for pecan_lite.")
    p.add_argument("--base-url", help="optional OpenAI-compatible vLLM endpoint to probe, e.g. http://localhost:8000/v1")
    p.add_argument("--skip-data", action="store_true", help="skip checking the local OOLONG-synth Hugging Face cache")
    args = p.parse_args(argv)
    ok, text = run_preflight(base_url=args.base_url, skip_data=args.skip_data)
    print(text, end="")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
