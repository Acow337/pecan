import os
import time
import select
import signal
import subprocess
from typing import Optional, Union
import shlex
import json
import fcntl

from .base import BaseTool, register_tool
from skyrl_agent.tools.prompt import *

def is_too_big(cleaned_lines: list[str], limit_kb: int = 200) -> bool:
    limit_bytes = limit_kb * 1024
    total = 0
    for ln in cleaned_lines:
        if ln:
            total += len(ln.encode("utf-8", errors="replace"))
            if total > limit_bytes:
                return True
    return False

_DEFAULT_TIMEOUT = 300  # seconds

workspace = "/Users/jinyuzhou/Desktop/dev/SkyRL/skyrl-agent/workspace/name_3_4"
import shlex

# 保留路径，只把每个元素变成“目录 + 文件名”（去掉URL参数/锚点可选）
def only_file(lst: list[str]) -> list[str]:
    out = []
    for s in lst:
        s = s.split('?', 1)[0].split('#', 1)[0]  # 可选：去掉参数/锚点
        s = s.rstrip('/\\')                      # 去掉末尾分隔符
        d = os.path.dirname(s)
        b = os.path.basename(s)
        out.append(os.path.join(d, b) if d else b)  # 有目录就拼回去，没有就原样文件名
    return out
import shlex
from dataclasses import dataclass
from typing import List, Optional, Tuple, Dict, Any


# --------------------------
# Common: redirection parsing
# --------------------------

@dataclass
class Redirections:
    stdin: Optional[str] = None

    stdout: Optional[str] = None
    stdout_append: bool = False

    stderr: Optional[str] = None
    stderr_append: bool = False

    # for &> / &>> (both stdout+stderr to same file)
    both: Optional[str] = None
    both_append: bool = False

    ignored: List[str] = None

    def __post_init__(self):
        if self.ignored is None:
            self.ignored = []


def _is_fd_dup(tok: str) -> bool:
    # 2>&1, 1>&2, &>file (handled elsewhere), <&0 etc.
    return ("&" in tok and ">" in tok) or ("<&" in tok)

def keep_filename_only(files_disp: List[str]) -> List[str]:
    """
    仅保留“像文件名/文件路径”的字符串：最后一段必须含有扩展名（形如 xxx.ext）
    例如保留: "123.txt", "temp/plan.md"
         排除: "name", "123", "temp/plan"
    """
    out = []
    for s in files_disp:
        if not isinstance(s, str):
            continue
        s = s.strip()
        if not s:
            continue

        base = os.path.basename(s.rstrip("/\\"))
        root, ext = os.path.splitext(base)

        # ext必须存在且不是单独一个点；root不能为空（排除 ".bashrc" 这类可按需调整）
        if ext and ext != "." and root:
            out.append(s)
    return out

def split_redirections(tokens: List[str]) -> Tuple[List[str], Redirections]:
    """
    Split tokens into clean positional tokens + parsed redirections.

    Supports:
      > file, >> file, < file
      1>file, 2>>file, &>file, &>>file
      2> file, 1>> file, etc.

    Does NOT implement fd-dup semantics (2>&1), but will detect and ignore them.
    """
    redir_ops = {"<", ">", ">>", "1>", "1>>", "2>", "2>>", "&>", "&>>"}

    # order matters: longer first
    prefix_ops = ("2>>", "2>", "1>>", "1>", "&>>", "&>", ">>", ">", "<")

    cleaned: List[str] = []
    r = Redirections()

    j = 0
    while j < len(tokens):
        tok = tokens[j]

        # Case: operator and target split in two tokens, e.g. > out.txt
        if tok in redir_ops:
            target = tokens[j + 1] if j + 1 < len(tokens) else None
            if not target:
                r.ignored.append(tok)
                j += 1
                continue

            if tok == "<":
                r.stdin = target
            elif tok in (">", "1>"):
                r.stdout, r.stdout_append = target, False
            elif tok in (">>", "1>>"):
                r.stdout, r.stdout_append = target, True
            elif tok == "2>":
                r.stderr, r.stderr_append = target, False
            elif tok == "2>>":
                r.stderr, r.stderr_append = target, True
            elif tok == "&>":
                r.both, r.both_append = target, False
            elif tok == "&>>":
                r.both, r.both_append = target, True

            j += 2
            continue

        # Case: operator and target joined, e.g. >>out.txt, 2>err.txt
        matched = False
        for op in prefix_ops:
            if tok.startswith(op) and len(tok) > len(op):
                target = tok[len(op):]

                if op == "<":
                    r.stdin = target
                elif op in (">", "1>"):
                    r.stdout, r.stdout_append = target, False
                elif op in (">>", "1>>"):
                    r.stdout, r.stdout_append = target, True
                elif op == "2>":
                    r.stderr, r.stderr_append = target, False
                elif op == "2>>":
                    r.stderr, r.stderr_append = target, True
                elif op == "&>":
                    r.both, r.both_append = target, False
                elif op == "&>>":
                    r.both, r.both_append = target, True

                matched = True
                break

        if matched:
            j += 1
            continue

        # Case: fd duplication like 2>&1. We don't implement; ignore it.
        if _is_fd_dup(tok):
            r.ignored.append(tok)
            j += 1
            continue

        cleaned.append(tok)
        j += 1

    return cleaned, r


def _apply_both_redirects(r: Redirections) -> None:
    """If &> / &>> exists, it overrides stdout+stderr to same target."""
    if r.both:
        r.stdout = r.both
        r.stdout_append = r.both_append
        r.stderr = r.both
        r.stderr_append = r.both_append


# --------------------------
# grep
# --------------------------

# Common grep options that consume an argument (next token), plus long options.
_GREP_TAKES_ARG = {
    "-e", "--regexp",
    "-f", "--file",
    "-m", "--max-count",
    "-A", "-B", "-C",
    "--after-context", "--before-context", "--context",
    "--color", "--directories", "--devices",
    "--exclude", "--include",
    "--exclude-from", "--exclude-dir",
    "--binary-files", "--line-buffered",  # note: line-buffered doesn't take arg; keep minimal
}

def _grep_opt_consumes_next(opt: str) -> bool:
    if opt in _GREP_TAKES_ARG:
        # --line-buffered actually doesn't take arg; remove if you want strictness
        return opt != "--line-buffered"
    # short forms like -m3, -A2, -B2, -C2
    if len(opt) >= 3 and opt[:2] in ("-m", "-A", "-B", "-C") and opt[2:].isdigit():
        return False
    # long form with =, e.g. --max-count=3
    if opt.startswith("--") and "=" in opt:
        return False
    return False

import re
from typing import Optional, Dict, Any

_HEREDOC_RE = re.compile(r"<<-?\s*(?P<q>['\"]?)(?P<tag>[A-Za-z_][A-Za-z0-9_]*)\1")

def parse_cat_heredoc(cmd_strip: str) -> Optional[Dict[str, Any]]:
    """
    Recognize: cat > file <<'EOF' ... EOF
               cat >> file <<EOF ... EOF
               cat 1>file <<EOF ... EOF
               cat &>file <<EOF ... EOF   (rare but ok)
    Return output target + append + tag.
    """
    argv = shlex.split(cmd_strip, posix=True)
    if not argv or argv[0] != "cat":
        return None

    # must contain heredoc operator
    m = _HEREDOC_RE.search(cmd_strip)
    if not m:
        return None

    # try to extract output redirection target from tokens
    # We’ll reuse split_redirections but it DOES NOT know '<<', that's fine:
    # it will leave '<<EOF' in "tail", but we only care stdout_redirect.
    tail, redir = split_redirections(argv[1:])
    _apply_both_redirects(redir)

    out = redir.stdout or redir.both  # 'both' already applied, but keep safe
    if not out:
        # cat <<EOF (prints to stdout) — still heredoc but not "write file"
        return {"heredoc_tag": m.group("tag"), "stdout_redirect": None, "stdout_append": False}

    return {
        "heredoc_tag": m.group("tag"),
        "stdout_redirect": out,
        "stdout_append": bool(redir.stdout_append),
    }


def parse_grep(cmd_strip: str) -> Optional[Dict[str, Any]]:
    argv = shlex.split(cmd_strip.strip())
    if not argv or argv[0] != "grep":
        return None

    # Parse options + pattern (pattern is the first non-option unless -e/--regexp used)
    i = 1
    pattern = None
    options: List[str] = []

    while i < len(argv):
        a = argv[i]

        if a == "--":
            i += 1
            break

        # Explicit pattern
        if a in ("-e", "--regexp"):
            if i + 1 >= len(argv):
                return {"error": "grep: option -e/--regexp requires an argument"}
            options.append(a)
            pattern = argv[i + 1]
            i += 2
            break

        # Option
        if a.startswith("-") and a != "-":
            options.append(a)
            # long --opt=val consumes itself
            if a.startswith("--") and "=" in a:
                i += 1
                continue
            # short with embedded arg: -m3 -A2 ...
            if len(a) >= 3 and a[:2] in ("-m", "-A", "-B", "-C") and a[2:].isdigit():
                i += 1
                continue
            # option consumes next token
            if a in _GREP_TAKES_ARG and _grep_opt_consumes_next(a):
                if i + 1 >= len(argv):
                    return {"error": f"grep: option {a} requires an argument"}
                options.append(argv[i + 1])
                i += 2
                continue
            i += 1
            continue

        # First non-option: pattern
        pattern = a
        i += 1
        break

    # Remaining: files + redirections
    tail = argv[i:]
    tail, redir = split_redirections(tail)
    _apply_both_redirects(redir)

    files = tail

    # stdin inference for grep
    if not files and redir.stdin:
        files = [redir.stdin]
    elif not files:
        files = ["-"]

    if not pattern:
        return {"error": "grep: missing PATTERN"}

    return {
        "pattern": pattern,
        "options": options,
        "files": files,
        "stdout_redirect": redir.stdout,
        "stdout_append": redir.stdout_append,
        "stderr_redirect": redir.stderr,
        "stderr_append": redir.stderr_append,
        "stdin_redirect": redir.stdin,
        "ignored_redirections": redir.ignored,
    }


# --------------------------
# cat
# --------------------------

def parse_cat(cmd_strip: str) -> Optional[Dict[str, Any]]:
    argv = shlex.split(cmd_strip.strip())
    if not argv or argv[0] != "cat":
        return None

    i = 1
    options: List[str] = []
    while i < len(argv):
        a = argv[i]
        if a == "--":
            i += 1
            break
        if a.startswith("-") and a != "-":
            options.append(a)
            i += 1
            continue
        break

    tail = argv[i:]
    tail, redir = split_redirections(tail)
    _apply_both_redirects(redir)

    files = tail

    # stdin inference for cat
    if not files and redir.stdin:
        files = [redir.stdin]
    elif not files:
        files = ["-"]

    result = {
        "options": options,
        "files": files,
        "stdout_redirect": redir.stdout,
        "stdout_append": redir.stdout_append,
        "stderr_redirect": redir.stderr,
        "stderr_append": redir.stderr_append,
        "stdin_redirect": redir.stdin,
        "ignored_redirections": redir.ignored,
    }

    # cat > out: stdin -> out, waits for EOF
    if files == ["-"] and redir.stdout:
        mode = "append" if redir.stdout_append else "truncate"
        result["warning"] = (
            f"cat reads from stdin and writes to '{redir.stdout}' ({mode}); "
            f"it will wait for input until EOF (Ctrl-D)."
        )

    return result


# --------------------------
# wc
# --------------------------

def parse_wc(cmd_strip: str) -> Optional[Dict[str, Any]]:
    argv = shlex.split(cmd_strip.strip())
    if not argv or argv[0] != "wc":
        return None

    i = 1
    options: List[str] = []
    while i < len(argv):
        a = argv[i]
        if a == "--":
            i += 1
            break
        if a.startswith("-") and a != "-":
            options.append(a)
            i += 1
            continue
        break

    tail = argv[i:]
    tail, redir = split_redirections(tail)
    _apply_both_redirects(redir)

    files = tail
    if not files and redir.stdin:
        files = [redir.stdin]
    elif not files:
        files = ["-"]

    return {
        "options": options,
        "files": files,
        "stdout_redirect": redir.stdout,
        "stdout_append": redir.stdout_append,
        "stderr_redirect": redir.stderr,
        "stderr_append": redir.stderr_append,
        "stdin_redirect": redir.stdin,
        "ignored_redirections": redir.ignored,
    }


# --------------------------
# ls
# --------------------------

def parse_ls(cmd_strip: str) -> Optional[Dict[str, Any]]:
    argv = shlex.split(cmd_strip.strip())
    if not argv or argv[0] != "ls":
        return None

    i = 1
    options: List[str] = []
    short_flags = set()
    has_h_long = False
    has_l_long = False

    while i < len(argv):
        a = argv[i]
        if a == "--":
            i += 1
            break
        if a.startswith("--"):
            options.append(a)
            if a == "--human-readable":
                has_h_long = True
            if a == "--format=long" or a == "--long":
                has_l_long = True
            i += 1
            continue
        if a.startswith("-") and a != "-":
            options.append(a)
            # explode combined short options, e.g. -alh
            for ch in a[1:]:
                short_flags.add(ch)
            i += 1
            continue
        break

    tail = argv[i:]
    tail, redir = split_redirections(tail)
    _apply_both_redirects(redir)

    paths = tail if tail else ["."]
    has_lh = (("l" in short_flags and "h" in short_flags) or (has_l_long and has_h_long) or
              (("l" in short_flags) and has_h_long) or (("h" in short_flags) and has_l_long))

    return {
        "options": options,
        "paths": paths,
        "stdout_redirect": redir.stdout,
        "stdout_append": redir.stdout_append,
        "stderr_redirect": redir.stderr,
        "stderr_append": redir.stderr_append,
        "stdin_redirect": redir.stdin,   # kept but typically meaningless for ls
        "has_lh": has_lh,
        "ignored_redirections": redir.ignored,
    }


# --------------------------
# split
# --------------------------

def parse_split(cmd: str) -> Dict[str, Any]:
    """
    Parses split command into structured info, plus a human description.
    """
    argv = shlex.split(cmd.strip())
    if not argv or argv[0] != "split":
        return {"error": "not a split command"}

    mode = "lines"   # lines|bytes
    value = "1000"   # default lines
    i = 1
    options: List[str] = []

    while i < len(argv):
        a = argv[i]
        if a == "--":
            i += 1
            break

        # -l N / --lines[=]N
        if a in ("-l", "--lines"):
            if i + 1 >= len(argv):
                return {"error": "split: missing argument for -l/--lines"}
            mode, value = "lines", argv[i + 1]
            options.extend([a, argv[i + 1]])
            i += 2
            continue
        if a.startswith("--lines="):
            mode, value = "lines", a.split("=", 1)[1]
            options.append(a)
            i += 1
            continue

        # -b SIZE / --bytes[=]SIZE
        if a in ("-b", "--bytes"):
            if i + 1 >= len(argv):
                return {"error": "split: missing argument for -b/--bytes"}
            mode, value = "bytes", argv[i + 1]
            options.extend([a, argv[i + 1]])
            i += 2
            continue
        if a.startswith("--bytes="):
            mode, value = "bytes", a.split("=", 1)[1]
            options.append(a)
            i += 1
            continue

        # legacy: -NUMBER (lines)
        if a.startswith("-") and a[1:].isdigit():
            mode, value = "lines", a[1:]
            options.append(a)
            i += 1
            continue

        # other options: keep but don't interpret
        if a.startswith("-") and a != "-":
            options.append(a)
            i += 1
            continue

        break

    tail = argv[i:]
    tail, redir = split_redirections(tail)
    _apply_both_redirects(redir)

    # split positional: [FILE [PREFIX]]
    input_file = None
    prefix = None

    if len(tail) >= 1:
        input_file = tail[0]
    if len(tail) >= 2:
        prefix = tail[1]

    # stdin inference
    if not input_file and redir.stdin:
        input_file = redir.stdin
    if not input_file:
        input_file = "-"  # stdin

    if not prefix:
        prefix = "x"

    desc = (
        f"Split by number of lines: {value} lines per output file."
        if mode == "lines"
        else f"Split by file size: {value} bytes (or suffix like K/M/G) per output file."
    )

    return {
        "mode": mode,
        "value": value,
        "input_file": input_file,
        "prefix": prefix,
        "options": options,
        "stdout_redirect": redir.stdout,
        "stdout_append": redir.stdout_append,
        "stderr_redirect": redir.stderr,
        "stderr_append": redir.stderr_append,
        "stdin_redirect": redir.stdin,
        "ignored_redirections": redir.ignored,
        "description": desc,
    }

def _fmt_list(xs):
    if not xs:
        return ""
    if len(xs) == 1:
        return xs[0]
    return ", ".join(xs)

def _norm_rel(p: str) -> str:
    """
    Normalize path for display, but NEVER show workspace absolute paths.
    - Keep '-' as stdin marker
    - If user gave absolute path, keep it absolute (it's not "workspace"), but if你想连绝对路径也不展示，可在此处强制转相对或打码
    - Otherwise normalize relative path like ./a/../b -> b
    """
    if p == "-" or not p:
        return p
    if os.path.isabs(p):
        # 如果你连绝对路径也不想展示：return os.path.basename(p)
        return p
    return os.path.normpath(p)

def _norm_list_rel(paths):
    return [_norm_rel(p) for p in (paths or [])]

def _resolve_paths(working_dir, paths):
    # keep "-" as stdin marker
    out = []
    for p in paths:
        if p == "-":
            out.append(p)
        elif os.path.isabs(p):
            out.append(p)
        else:
            out.append(os.path.normpath(os.path.join(working_dir, p)))
    return out

def _list_dir(working_dir):
    r = subprocess.run(["ls", "-1"], cwd=working_dir, capture_output=True, text=True)
    if r.returncode == 0:
        return [x for x in r.stdout.splitlines() if x.strip()]
    return []

def _filter_by_prefix(names, prefix):
    return [n for n in names if n.startswith(prefix)]

def handle_instruction(instruction: str, cmd_strip: str, working_dir: str):
    feedback = ""
    note = None

    if instruction == "grep":
        r = parse_grep(cmd_strip)
        if not r:
            return ("Unrecognized grep command.", "")
        if r.get("error"):
            return (r["error"], "")

        pattern = r["pattern"]
        files = _norm_list_rel(r["files"])
        files_disp = _fmt_list(files)

        if r.get("stdout_redirect"):
            outp = _norm_rel(r["stdout_redirect"])
            mode = "append" if r.get("stdout_append") else "truncate"
            feedback = f"Matches for pattern '{pattern!r}' of the files are written to {outp} ({mode})."
        else:
            feedback = f"Matches for pattern '{pattern!r}' of the files:"

        if r.get("ignored_redirections"):
            note = f"Ignored redirection tokens: {_fmt_list(r['ignored_redirections'])}"

    elif instruction == "ls":
        r = parse_ls(cmd_strip)
        if not r:
            return ("Unrecognized ls command.", "")
        if r.get("error"):
            return (r["error"], "")

        paths = _norm_list_rel(r["paths"])
        paths_disp = _fmt_list(paths)

        if r.get("stdout_redirect"):
            outp = _norm_rel(r["stdout_redirect"])
            mode = "append" if r.get("stdout_append") else "truncate"
            feedback = f"Directory listing for {paths_disp} is written to {outp} ({mode})."
        else:
            if r.get("has_lh"):
                feedback = f"Here are the file sizes for: {paths_disp}"
                note = "Consider whether chunking is needed based on the file size. (do not need to chunk if <= 16384 bytes (16 KiB))"
            else:
                feedback = f"Here are the context files/paths you listed: {paths_disp}"

        if r.get("ignored_redirections"):
            note = (note + "\n" if note else "") + f"Ignored redirection tokens: {_fmt_list(r['ignored_redirections'])}"

    elif instruction == "split":
        r = parse_split(cmd_strip)
        if r.get("error"):
            return (r["error"], "")

        before = set(_list_dir(working_dir))

        # 注意：如果 split 的执行不在这里发生，这里 before/after 就不会变化
        after = set(_list_dir(working_dir))
        created = sorted(list(after - before))

        prefix = r.get("prefix", "x")
        created_by_prefix = _filter_by_prefix(created, prefix) if created else []

        feedback = r["description"]
        feedback += f" Input: {_norm_rel(r['input_file'])!r}. Output prefix: {prefix!r}."
        if created:
            feedback += "\nCreated files: " + _fmt_list(created_by_prefix or created)
        else:
            feedback += "\nCurrent directory files:\n" + "\n".join(sorted(list(after)))

        note = "NOTICE: You should make an LLM query plan and an aggregation strategy for the chunked context files."

        if r.get("ignored_redirections"):
            note += "\n" + f"Ignored redirection tokens: {_fmt_list(r['ignored_redirections'])}"

    elif instruction == "wc":
        r = parse_wc(cmd_strip)
        if not r:
            return ("Unrecognized wc command.", "")
        if r.get("error"):
            return (r["error"], "")

        files = _norm_list_rel(r["files"])
        files_disp = _fmt_list(files)
        opts_disp = _fmt_list(r.get("options", [])) or "(default counts)"

        if r.get("stdout_redirect"):
            outp = _norm_rel(r["stdout_redirect"])
            mode = "append" if r.get("stdout_append") else "truncate"
            feedback = f"the results of ‘wc {opts_disp} results’ are below:"
        else:
            feedback = f"the results of ‘wc {opts_disp} results’ are below:"

        if r.get("ignored_redirections"):
            note = f"Ignored redirection tokens: {_fmt_list(r['ignored_redirections'])}"

    elif instruction == "cat":
        r = parse_cat(cmd_strip)
        if not r:
            return ("Unrecognized cat command.", "")
        if r.get("error"):
            return (r["error"], "")

        files = _norm_list_rel(r["files"])
        files_disp = _fmt_list(files)

        if r.get("stdout_redirect"):
            outp = _norm_rel(r["stdout_redirect"])
            mode = "append" if r.get("stdout_append") else "truncate"
            feedback = f"The output of {files_disp} is written to {outp} ({mode})."
        else:
            feedback = f"Here are the content of file:"

        if r.get("warning"):
            note = r["warning"]

        if r.get("ignored_redirections"):
            note = (note + "\n" if note else "") + f"Ignored redirection tokens: {_fmt_list(r['ignored_redirections'])}"

    else:
        feedback = f""

    return feedback, (note or "")


@register_tool("bash")
class BashTool(BaseTool):
    """
    Execute bash commands in a persistent bash session.

    IMPORTANT:
    When running commands like grep, tail, or head on context.txt, 
    you MUST write the output to an intermediate file first. Only after that intermediate file becomes small enough can you run grep/tail/head directly on it.

    """

    name = "bash"
    description = __doc__.strip()

    parameters = {
        "type": "object",
        "properties": {
            "command": {
                "type": "string",
                "description": "The bash command to execute. Use 'C-c' to send Ctrl+C. Leave empty to fetch more logs.",
                "default": ""
            }
        },
        "required": ["command"],
        "additionalProperties": False
    }

    def __init__(self, working_dir: Optional[str] = None, timeout: int = _DEFAULT_TIMEOUT):
        self.working_dir = workspace if working_dir is None else working_dir
        self.timeout = timeout

        self._proc: Optional[subprocess.Popen] = None
        self._last_activity_ts: float = 0.0

        self._terminal_tool = None
        self._use_terminal_tool = False

    # ---------- process management ----------

    def _ensure_proc(self):
        if self._proc is not None and self._proc.poll() is None:
            return

        self._proc = subprocess.Popen(
            ["/bin/bash"],  # non-interactive
            cwd=self.working_dir,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=False,          # IMPORTANT: read bytes, decode ourselves
            bufsize=0,           # unbuffered in python side
        )
        self._last_activity_ts = time.time()

        # set stdout non-blocking
        if self._proc.stdout is not None:
            fd = self._proc.stdout.fileno()
            flags = fcntl.fcntl(fd, fcntl.F_GETFL)
            fcntl.fcntl(fd, fcntl.F_SETFL, flags | os.O_NONBLOCK)

        # init bash
        try:
            self._send("set +m\n")  # disable job control messages
            self._drain_output(max_wait=0.2)
        except Exception:
            pass

    def _drain_output(self, max_wait: float = 0.2) -> str:
        """
        Non-blocking-ish drain: read available bytes from stdout.
        Works with progress bars / no-newline outputs (fixes readline hang).
        """
        if not self._proc or not self._proc.stdout:
            return ""

        fd = self._proc.stdout.fileno()
        out = []
        end = time.time() + max_wait

        while time.time() < end:
            r, _, _ = select.select([fd], [], [], 0.05)
            if not r:
                break
            try:
                data = os.read(fd, 65536)
                if not data:
                    break
                out.append(data.decode("utf-8", errors="replace"))
                self._last_activity_ts = time.time()
            except BlockingIOError:
                break

        return "".join(out)

    def _send(self, s: str):
        self._ensure_proc()
        assert self._proc and self._proc.stdin
        if isinstance(s, str):
            b = s.encode("utf-8", errors="replace")
        else:
            b = s
        self._proc.stdin.write(b)
        self._proc.stdin.flush()
        self._last_activity_ts = time.time()

    def _interrupt(self):
        if self._proc and self._proc.poll() is None:
            try:
                self._proc.send_signal(signal.SIGINT)
            except Exception:
                try:
                    self._send(b"\x03")
                except Exception:
                    pass

    def _reset(self):
        if self._proc:
            try:
                self._proc.terminate()
                try:
                    self._proc.wait(timeout=1)
                except Exception:
                    self._proc.kill()
            except Exception:
                pass
        self._proc = None
        self._ensure_proc()

    # ---------- stdin-hang guard ----------

    def _stdin_hang_guard(self, cmd_strip: str) -> Optional[str]:
        """
        Return an error message if command likely waits for stdin indefinitely.
        """
        try:
            argv = shlex.split(cmd_strip)
        except Exception:
            argv = cmd_strip.split()

        if not argv:
            return None

        ins = argv[0]

        # cat: any cat with files == ["-"] will wait for stdin
        if ins == "cat" and "<<" in cmd_strip:
            return None
        
        if ins == "cat" and "<<" in cmd_strip:
            return None
        elif ins == "cat":
            r = parse_cat(cmd_strip)
            if r and r.get("files") == ["-"]:
                # your original special-case message still valid:
                if r.get("redirect_out"):
                    return ("Do not use commands like `cat > filename.txt` (it waits for stdin). "
                            "Use `cat file > filename.txt` or `printf/echo '...' > filename.txt` instead.")
                return ("`cat` without input files will wait for stdin and may hang. "
                        "Please provide files, or use `< file` redirection.")

        # grep: grep PATTERN (no files) waits stdin
        if ins == "grep":
            r = parse_grep(cmd_strip)
            if r and r.get("files") == ["-"] and not r.get("stdin_redirect"):
                return ("`grep` without input files will wait for stdin and may hang. "
                        "Please provide files, or use `< file` redirection.")

        # wc: wc (no files) waits stdin
        if ins == "wc":
            r = parse_wc(cmd_strip)
            if r and r.get("files") == ["-"] and not r.get("stdin_redirect"):
                return ("`wc` without input files will wait for stdin and may hang. "
                        "Please provide files, or use `< file` redirection.")

        # common interactive/never-ending commands (simple heuristic)
        HANGY = {"top", "watch", "less", "more", "vim", "vi", "ssh", "sudo", "passwd"}
        if ins in HANGY:
            return f"Interactive command `{ins}` is not supported in this tool (may hang)."

        # python/node without args -> REPL
        if ins in {"python", "python3", "node"} and len(argv) == 1:
            return f"`{ins}` without script/args enters REPL and will hang. Provide a script or use `-c`."

        return None

    # ---------- public ----------

    def call(self, params: Union[str, dict], **kwargs) -> str:
        if isinstance(params, str):
            try:
                params = json.loads(params)
            except Exception:
                params = {"command": params}

        command = params.get("command")
        command = "" if command is None else str(command)
        cmd_strip = command.strip()

        lines = cmd_strip.splitlines()
        header = (lines[0].strip() if lines else "")

        if self._use_terminal_tool and self._terminal_tool is not None:
            return self._terminal_tool.call({"command": command})

        self._ensure_proc()

        # special commands
        if cmd_strip.lower() == "reset":
            self._reset()
            return "Terminal session reset.\n"

        if cmd_strip == "C-c":
            self._interrupt()
            time.sleep(0.05)
            return self._drain_output(max_wait=0.8) or "^C\n"

        if cmd_strip == "":
            return self._drain_output(max_wait=0.8)

        # guard stdin-hanging commands
        guard_msg = self._stdin_hang_guard(header)
        if guard_msg:
            return guard_msg + "\n"

        # prepare feedback/note (keep your original ACI improvements)
        header = cmd_strip.splitlines()[0].strip()
        try:
            cmd_arr = shlex.split(header)
        except Exception:
            cmd_arr = header.split()

        instruction = cmd_arr[0] if cmd_arr else ""
        feedback = ""
        note = ""

        """
        if instruction == "cat" and "<<" in header:
            hd = parse_cat_heredoc(header)   # 注意：传 header，不要传整段
            if hd and hd.get("stdout_redirect"):
                outp = _norm_rel(hd["stdout_redirect"])
                mode = "append" if hd.get("stdout_append") else "truncate"
                feedback = f"Here-doc content is written to {outp} ({mode})."
            else:
                feedback = "Here-doc provided to cat (output to stdout)."
        elif instruction == "cat":
            r = parse_cat(header)            # 也只传 header
            if r is not None:
                file_names = only_file(r.get("files", []))
                feedback = f"Here are the content of the file: {file_names}:"
        """

        # sentinel wrapper
        sentinel = f"__SKYRL_BASH_DONE_{int(time.time()*1000)}__"
        wrapped = (
            f"{command}\n"
            "rc=$?\n"
            f"echo {sentinel}:$rc\n"
        )
        self._send(wrapped)

        output_chunks = []
        buf = ""  # IMPORTANT: cumulative buffer for sentinel detection
        start = time.time()

        while True:
            if (time.time() - start) > self.timeout:
                output_chunks.append(f"\n[timeout after {self.timeout}s]\n")
                break

            chunk = self._drain_output(max_wait=0.2)
            if chunk:
                output_chunks.append(chunk)
                buf += chunk
                if sentinel in buf:
                    break
            else:
                time.sleep(0.03)

            if self._proc and self._proc.poll() is not None:
                break

        out_text = "".join(output_chunks)

        # remove sentinel line(s)
        lines = out_text.splitlines(True)
        cleaned_lines = []
        for ln in lines:
            if sentinel in ln:
                continue
            cleaned_lines.append(ln)

        feedback, note = handle_instruction(instruction, cmd_strip, workspace)
        note = note or ""
        feedback = feedback or ""

        if is_too_big(cleaned_lines):
            note = f"the result of '{command}' is too big (over 200kb), if you want see the result, please store the result of '{command}' to the middle file"
            return note

        return feedback + "\n" + ("".join(cleaned_lines)).rstrip("\n") + "\n" + note
