"""Per-question working directories and a sandboxed bash runner.

Commands come from a language model, so they run with:
- the working directory as cwd, with HOME and TMPDIR in hidden folders inside it;
- a scrubbed environment (no API keys);
- a sandbox:
  - macOS: `sandbox-exec`, with no network and no writes outside the working directory;
  - Linux: bubblewrap. The command sees the system directories (/usr, /etc and the like) and this
    Python read-only, the working directory read-write, and its own /tmp, /proc and /dev. Home
    directories, the dataset cache (with its gold labels) and the project are not there at all. It
    has no network but its own loopback, its own PID namespace (other processes and their
    environments are out of sight), no capabilities, and it dies with the process that started it;
- a timeout that kills the command and everything it started, and at most 1 MB of captured output.

The sandbox is checked once per process, on first use; `python -m pecan_lite.sandbox` shows the
result. Where none works, Workspace raises SandboxUnavailable, which says why and how to fix it.
PECAN_SANDBOX=off runs the commands without a sandbox: do that only inside a throwaway container or
VM that holds nothing the model should read or change.
"""
from __future__ import annotations

import os
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import warnings
from dataclasses import dataclass
from pathlib import Path

SANDBOX_EXEC = "/usr/bin/sandbox-exec"
SWITCH = "PECAN_SANDBOX"  # "off" runs commands without a sandbox
OUTPUT_CAP = 1 << 20  # bytes of command output kept in memory
KILL_GRACE = 5.0  # seconds to collect the output of a command killed at its timeout
# What bubblewrap shows read-only, besides this Python. A symlink (merged /usr) stays a symlink.
SYSTEM_DIRS = ("/usr", "/bin", "/sbin", "/lib", "/lib32", "/lib64", "/libx32", "/etc")
_PATH = "/usr/bin:/bin:/usr/sbin:/sbin:/opt/homebrew/bin:/usr/local/bin"
# Run the command in an inner shell, cap its output with head, and exit with the command's status.
_WRAPPER = f'bash -c "$1" 2>&1 | head -c {OUTPUT_CAP}; exit "${{PIPESTATUS[0]}}"'
_OFF = ("off", "0", "false", "no")


class SandboxUnavailable(RuntimeError):
    """No sandbox works on this machine; the message says why and what to do."""


Mounts = tuple[tuple[str, "str | None"], ...]  # (path, symlink target, or None to bind the directory)


@dataclass(frozen=True)
class Sandbox:
    kind: str  # "sandbox-exec" or "bwrap"
    program: str
    mounts: Mounts = ()  # bwrap only

    def wrap(self, argv: list[str], root: Path) -> list[str]:
        if self.kind == "sandbox-exec":
            return [self.program, "-p", _profile(str(root)), *argv]
        return [*bwrap_args(self.program, root, self.mounts), *argv]


def _profile(root: str) -> str:
    # Everything is allowed except network access and writes outside the working directory.
    return (
        "(version 1)\n(allow default)\n(deny network*)\n(deny file-write*)\n"
        f'(allow file-write* (subpath "{root}") (literal "/dev/null") (regex #"^/dev/fd/") (regex #"^/dev/tty"))\n'
    )


def bwrap_args(program: str, root: Path, mounts: Mounts) -> list[str]:
    """bubblewrap's command line, up to the command: new namespaces of every kind (so no network), no
    capabilities, its own session (no terminal), killed with its parent; fresh /proc, /dev and /tmp,
    `mounts` read-only and `root`, the cwd, read-write. Later mounts go on top of earlier ones, so a
    working directory under /tmp shows through the fresh /tmp."""
    args = [program, "--unshare-all", "--die-with-parent", "--new-session", "--cap-drop", "ALL",
            "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp"]
    for path, target in mounts:
        args += ["--ro-bind", path, path] if target is None else ["--symlink", target, path]
    return [*args, "--bind", str(root), str(root), "--chdir", str(root), "--"]


def bwrap_mounts(system_dirs: tuple[str, ...] = SYSTEM_DIRS, prefixes: tuple[str, ...] | None = None) -> Mounts:
    """What bubblewrap shows: the system directories as they are on this machine, and the installation
    of the Python running this, wherever it is, so that `python3` works even where the system has none."""
    mounts: list[tuple[str, str | None]] = []
    for path in system_dirs:
        if os.path.islink(path):
            mounts.append((path, os.readlink(path)))
        elif os.path.isdir(path):
            mounts.append((path, None))
    for prefix in (sys.base_prefix, sys.prefix) if prefixes is None else prefixes:
        real = os.path.realpath(prefix)
        bound = [p for p, target in mounts if target is None]
        if os.path.isdir(real) and not any(real == p or real.startswith(p.rstrip("/") + "/") for p in bound):
            mounts.append((real, None))
    return tuple(mounts)


def command_env(root: Path) -> dict[str, str]:
    """The whole environment a command gets: nothing of ours, so no API keys."""
    path = _PATH
    if sys.platform.startswith("linux"):
        here = os.path.dirname(sys.executable or "")
        if here and here not in path.split(":"):
            path += ":" + here  # this Python, last, for systems without python3
        locale = "C.UTF-8"  # always there, unlike en_US.UTF-8, whose absence makes bash print a warning
    else:
        locale = "en_US.UTF-8"
    return {"PATH": path, "HOME": str(root / ".home"), "TMPDIR": str(root / ".tmp"), "LANG": locale, "LC_ALL": locale}


# The self-check, run inside the sandbox with $1 = a file outside the working directory.
_PROBE = r"""
echo ok > probe.txt && echo "inside=$(cat probe.txt)"
if touch /usr/.pecan_probe 2>/dev/null; then echo usr=writable; rm -f /usr/.pecan_probe; else echo usr=read-only; fi
if [ -e "$1" ]; then echo outside=visible; else echo outside=hidden; fi
for ns in net pid mnt; do echo "$ns=$(readlink /proc/self/ns/$ns)"; done
grep -E '^(CapPrm|CapEff|NoNewPrivs):' /proc/self/status | tr -d ' \t' | tr ':' '='
"""
_INSTALL = ("Install it with `sudo apt-get install bubblewrap` (Debian, Ubuntu) or `sudo dnf install bubblewrap` "
            "(Fedora, RHEL).")
_USERNS = ("This usually means that unprivileged users may not create namespaces here. On Ubuntu 23.10 and later "
           "AppArmor forbids it: `sudo sysctl -w kernel.apparmor_restrict_unprivileged_userns=0`, or an AppArmor "
           "profile for bwrap with `userns,`. On older Debian: `sudo sysctl -w kernel.unprivileged_userns_clone=1`. "
           "Inside Docker, start the container with `--privileged`, or with `--security-opt seccomp=unconfined "
           "--security-opt apparmor=unconfined --security-opt systempaths=unconfined` on a host that lets "
           "unprivileged users create namespaces (see above: the host's AppArmor setting applies inside).")
_ELSEWHERE = (f"Or run inside a throwaway container or VM and set {SWITCH}=off there, which runs the commands "
              "without a sandbox: only where nothing the model should not read or change is reachable (API keys, "
              "the dataset cache with its gold labels, your files).")


def check_bwrap(box: Sandbox, timeout: float = 30.0) -> str | None:
    """Run a probe in the sandbox: None when it is isolated as intended, otherwise what is wrong."""
    with tempfile.TemporaryDirectory(prefix="pecan_probe_") as tmp:
        base = Path(tmp).resolve()
        outside = base / "outside.txt"
        outside.write_text("not for the sandbox\n")
        root = base / "ws"
        root.mkdir()
        argv = box.wrap(["/bin/bash", "-c", _PROBE, "probe", str(outside)], root)
        try:
            done = subprocess.run(argv, cwd=root, env=command_env(root), stdin=subprocess.DEVNULL,
                                  stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=timeout)
        except subprocess.TimeoutExpired:
            return f"{box.program} did not finish the self-check within {timeout:.0f} seconds."
        except OSError as exc:
            return f"{box.program} could not start: {exc}"
    return probe_verdict(done.returncode, done.stdout.decode("utf-8", errors="replace"), _own_namespaces())


def _own_namespaces() -> dict[str, str]:
    own = {}
    for ns in ("net", "pid", "mnt"):
        try:
            own[ns] = os.readlink(f"/proc/self/ns/{ns}")
        except OSError:
            pass
    return own


def probe_verdict(code: int, out: str, own: dict[str, str]) -> str | None:
    """Judge the probe's output: None when the sandbox holds, otherwise what is wrong and what to do."""
    seen = {}
    for line in out.splitlines():
        key, sep, value = line.partition("=")
        if sep:
            seen[key.strip()] = value.strip()
    if code != 0 or seen.get("inside") != "ok":
        said = out.strip()[-600:] or "no output"
        hint = _USERNS if any(s in out.lower() for s in ("namespace", "uid map", "not permitted", "permission denied",
                                                          "rtm_newaddr")) else ""
        if "unknown option" in out.lower() or "unrecognized option" in out.lower():
            hint = "This bubblewrap is too old for the options used here: update it."
        return f"bubblewrap fails here (exit code {code}): {said}" + (f"\n{hint}" if hint else "")
    leaks = []
    if seen.get("usr") != "read-only":
        leaks.append("/usr is writable")
    if seen.get("outside") != "hidden":
        leaks.append("a file outside the working directory is visible")
    for ns in ("net", "pid", "mnt"):
        if not seen.get(ns) or seen.get(ns) == own.get(ns):
            leaks.append(f"the {ns} namespace is not separate")
    for key in ("CapPrm", "CapEff"):
        try:
            held = int(seen.get(key, ""), 16)
        except ValueError:
            held = -1
        if held != 0:
            leaks.append(f"{key} is {seen.get(key, 'unknown')}")
    if seen.get("NoNewPrivs") != "1":
        leaks.append("no_new_privs is not set")
    return f"bubblewrap runs, but the sandbox leaks: {'; '.join(leaks)}." if leaks else None


_lock = threading.Lock()
_detected: tuple[Sandbox | None, str | None] | None = None


def _detect() -> tuple[Sandbox | None, str | None]:
    """This machine's sandbox, or None and why not. Checked once per process."""
    global _detected
    with _lock:
        if _detected is None:
            _detected = _find()
        return _detected


def _find() -> tuple[Sandbox | None, str | None]:
    if sys.platform == "darwin":
        if os.path.exists(SANDBOX_EXEC):
            return Sandbox("sandbox-exec", SANDBOX_EXEC), None
        return None, f"{SANDBOX_EXEC} is missing."
    if not sys.platform.startswith("linux"):
        return None, f"There is no sandbox for {sys.platform}."
    program = shutil.which("bwrap")
    if program is None:
        return None, f"bubblewrap (bwrap) is not installed. {_INSTALL}"
    box = Sandbox("bwrap", program, bwrap_mounts())
    problem = check_bwrap(box)
    return (None, problem) if problem else (box, None)


def sandbox_available() -> bool:
    """Whether commands can be sandboxed on this machine, whatever PECAN_SANDBOX says."""
    return _detect()[0] is not None


def sandbox_off() -> bool:
    return os.environ.get(SWITCH, "").strip().lower() in _OFF


def resolve_sandbox(wanted: bool = True) -> Sandbox | None:
    """The sandbox to run commands in: None when not wanted, or turned off with PECAN_SANDBOX=off (with a
    warning). Raises SandboxUnavailable when one is wanted and none works on this machine."""
    if not wanted:
        return None
    if sandbox_off():
        warnings.warn(f"{SWITCH}={os.environ[SWITCH]}: the model's commands run without a sandbox",
                      RuntimeWarning, stacklevel=2)
        return None
    box, problem = _detect()
    if box is None:
        raise SandboxUnavailable(f"Cannot sandbox the model's commands. {problem}\n{_ELSEWHERE}")
    return box


class Workspace:
    def __init__(self, root: str | Path, *, sandbox: bool = True, keep: bool = False) -> None:
        self.box = resolve_sandbox(sandbox)
        self.sandboxed = self.box is not None
        self.root = Path(root).resolve()
        self.keep = keep
        for hidden in (".tmp", ".home"):  # TMPDIR and HOME, kept out of the model's `ls`
            (self.root / hidden).mkdir(parents=True, exist_ok=True)

    @classmethod
    def create(cls, parent: str | None = None, **kwargs) -> "Workspace":
        if parent:
            Path(parent).mkdir(parents=True, exist_ok=True)
        root = tempfile.mkdtemp(prefix="pecan_ws_", dir=parent)
        try:
            return cls(root, **kwargs)
        except BaseException:
            shutil.rmtree(root, ignore_errors=True)
            raise

    def path(self, rel: str) -> Path:
        """Resolve a path inside the working directory; refuse anything that escapes it."""
        p = (self.root / str(rel)).resolve()
        if p != self.root and self.root not in p.parents:
            raise ValueError(f"{rel!r} is outside the working directory")
        return p

    def write(self, rel: str, text: str) -> None:
        p = self.path(rel)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")

    def bash(self, command: str, timeout: float = 60.0) -> tuple[str, int | None]:
        """Run a command; returns (combined stdout and stderr, exit code or None on timeout)."""
        argv = ["/bin/bash", "-c", _WRAPPER, "pecan", command]
        if self.box is not None:
            argv = self.box.wrap(argv, self.root)
        proc = subprocess.Popen(
            argv,
            cwd=self.root,
            env=command_env(self.root),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            out, _ = proc.communicate(timeout=timeout)
            code: int | None = proc.returncode
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)  # with bubblewrap this ends its PID namespace, so everything
            except ProcessLookupError:
                pass
            code = None
            try:
                out, _ = proc.communicate(timeout=KILL_GRACE)
            except subprocess.TimeoutExpired as exc:
                # A process that left the group still holds the output open (possible only without
                # bubblewrap): stop reading rather than wait for it.
                out = exc.output or b""
                proc.stdout.close()
                proc.wait()
        return out.decode("utf-8", errors="replace"), code

    def cleanup(self) -> None:
        if not self.keep:
            shutil.rmtree(self.root, ignore_errors=True)


def format_output(out: str, code: int | None, limit: int) -> str:
    """What the model sees: the output, cut in the middle if long, plus a status note."""
    notes = []
    if code is None:
        notes.append("[timed out]")
    elif code == 141 and len(out.encode("utf-8", errors="replace")) >= OUTPUT_CAP:
        notes.append("[output exceeded 1 MB and was cut]")
    elif code:
        notes.append(f"[exit code {code}]")
    if len(out) > limit:
        half = limit // 2
        cut = len(out) - 2 * half
        out = (
            f"{out[:half]}\n...[{cut} characters cut: write large output to a file and inspect it with "
            f"head, grep or wc]...\n{out[-half:]}"
        )
    text = out if out.strip() else "(no output)"
    return text + ("\n" + " ".join(notes) if notes else "")


def main() -> int:
    box, problem = _detect()
    if box is None:
        print(f"No sandbox: {problem}\n{_ELSEWHERE}")
        return 1
    print(f"Sandbox: {box.kind} at {box.program}" + (", self-check passed." if box.kind == "bwrap" else "."))
    for path, target in box.mounts:
        print(f"  read-only {path}" if target is None else f"  symlink   {path} -> {target}")
    if sandbox_off():
        print(f"But {SWITCH}={os.environ[SWITCH]} turns it off.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
