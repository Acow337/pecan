import os
import socket
import subprocess
import sys
import tempfile
import time
import unittest
import uuid
import warnings
from pathlib import Path
from unittest import mock

from pecan_lite import run, sandbox
from pecan_lite.env import EnvConfig, PlanEnv
from pecan_lite.mock import HeuristicChat
from pecan_lite.sandbox import (OUTPUT_CAP, Sandbox, SandboxUnavailable, Workspace, bwrap_args, bwrap_mounts,
                                command_env, format_output, probe_verdict, resolve_sandbox, sandbox_available)


def _kind() -> str | None:
    box = sandbox._detect()[0]
    return box.kind if box else None


def _running(marker: str) -> list[str]:
    """Processes on this machine whose command line holds `marker` (Linux)."""
    found = []
    for p in Path("/proc").iterdir():
        if p.name.isdigit():
            try:
                if marker.encode() in (p / "cmdline").read_bytes():
                    found.append(p.name)
            except OSError:
                pass
    return found


class WorkspaceTest(unittest.TestCase):
    def setUp(self):
        self.parent = tempfile.mkdtemp(prefix="pecan_test_")
        self.ws = Workspace.create(self.parent)

    def tearDown(self):
        self.ws.cleanup()
        os.rmdir(self.parent)

    def test_runs_in_the_working_directory(self):
        out, code = self.ws.bash("echo hi > a.txt && cat a.txt && ls")
        self.assertEqual(code, 0)
        self.assertEqual(out.split(), ["hi", "a.txt"])  # HOME and TMPDIR are hidden
        self.assertTrue((self.ws.root / "a.txt").exists())

    def test_exit_code_and_timeout(self):
        self.assertEqual(self.ws.bash("exit 3")[1], 3)
        start = time.monotonic()
        out, code = self.ws.bash("sleep 5", timeout=0.5)
        self.assertIsNone(code)
        self.assertLess(time.monotonic() - start, 3)
        self.assertIn("[timed out]", format_output(out, code, 100))

    def test_a_timeout_does_not_wait_for_processes_that_left(self):
        # Without the output cap's pipe, a process in its own session keeps the output open after the
        # kill. bash() stops reading after KILL_GRACE; under bubblewrap the process dies at once.
        marker = f"pecan-{uuid.uuid4().hex}"
        command = f"python3 -c 'import os, time; os.setsid(); time.sleep(4)' {marker} & sleep 5"
        with mock.patch.object(sandbox, "_WRAPPER", 'bash -c "$1"'), mock.patch.object(sandbox, "KILL_GRACE", 0.5):
            start = time.monotonic()
            out, code = self.ws.bash(command, timeout=0.5)
        self.assertIsNone(code)
        self.assertLess(time.monotonic() - start, 3)
        if _kind() == "bwrap":
            self.assertEqual(_running(marker), [])

    def test_environment_is_scrubbed(self):
        os.environ["PECAN_TEST_SECRET"] = "s3cret"
        try:
            out, _ = self.ws.bash("echo ${PECAN_TEST_SECRET:-unset}; env")
        finally:
            del os.environ["PECAN_TEST_SECRET"]
        self.assertTrue(out.startswith("unset"))
        self.assertNotIn("s3cret", out)
        self.assertNotIn("API_KEY", out)

    def test_output_is_capped_and_cut(self):
        out, code = self.ws.bash(f"yes | head -c {2 * OUTPUT_CAP}")
        self.assertLessEqual(len(out), OUTPUT_CAP)
        shown = format_output(out, code, 1000)
        self.assertLess(len(shown), 1300)
        self.assertIn("characters cut", shown)
        self.assertIn("[output exceeded 1 MB and was cut]", shown)

    def test_paths_cannot_escape(self):
        with self.assertRaises(ValueError):
            self.ws.path("../outside.txt")
        with self.assertRaises(ValueError):
            self.ws.path("/etc/passwd")
        self.assertEqual(self.ws.path("sub/../a.txt"), self.ws.root / "a.txt")

    def test_cleanup_removes_the_directory(self):
        root = self.ws.root
        self.ws.cleanup()
        self.assertFalse(root.exists())


class BubblewrapCommandLine(unittest.TestCase):
    ARITY = {"--unshare-all": 0, "--die-with-parent": 0, "--new-session": 0, "--cap-drop": 1, "--proc": 1,
             "--dev": 1, "--tmpfs": 1, "--chdir": 1, "--ro-bind": 2, "--symlink": 2, "--bind": 2}

    def options(self, args: list[str]) -> list[tuple]:
        self.assertEqual(args[-1], "--")
        found, i = [], 1
        while args[i] != "--":
            n = self.ARITY[args[i]]  # an option this test does not know fails here
            found.append(tuple(args[i:i + 1 + n]))
            i += 1 + n
        return found

    def test_options(self):
        root = Path("/tmp/pecan_ws_x")
        mounts = (("/usr", None), ("/bin", "usr/bin"), ("/opt/py", None))
        args = bwrap_args("/usr/bin/bwrap", root, mounts)
        self.assertEqual(args[0], "/usr/bin/bwrap")
        found = self.options(args)
        for flag in ("--unshare-all", "--die-with-parent", "--new-session"):
            self.assertIn((flag,), found)
        self.assertIn(("--cap-drop", "ALL"), found)
        self.assertEqual([o for o in found if o[0] == "--bind"], [("--bind", str(root), str(root))])  # the only rw path
        self.assertEqual([o for o in found if o[0] == "--ro-bind"], [("--ro-bind", "/usr", "/usr"), ("--ro-bind", "/opt/py", "/opt/py")])
        self.assertIn(("--symlink", "usr/bin", "/bin"), found)
        self.assertLess(found.index(("--tmpfs", "/tmp")), found.index(("--bind", str(root), str(root))))
        self.assertEqual(found[-1], ("--chdir", str(root)))
        box = Sandbox("bwrap", "/usr/bin/bwrap", mounts)
        self.assertEqual(box.wrap(["/bin/bash", "-c", "ls"], root), [*args, "/bin/bash", "-c", "ls"])

    def test_mounts_follow_the_machine(self):
        with tempfile.TemporaryDirectory() as d:
            base = Path(d).resolve()
            (base / "usr" / "local").mkdir(parents=True)
            (base / "etc").mkdir()
            (base / "bin").symlink_to("usr/bin")
            (base / "py").mkdir()
            dirs = tuple(str(base / name) for name in ("usr", "bin", "lib", "etc"))
            prefixes = (str(base / "py"), str(base / "usr" / "local"), str(base / "py"), str(base / "gone"))
            mounts = bwrap_mounts(dirs, prefixes)
        self.assertEqual(mounts, ((str(base / "usr"), None), (str(base / "bin"), "usr/bin"), (str(base / "etc"), None),
                                  (str(base / "py"), None)))

    def test_linux_environment(self):
        root = Path("/w")
        with mock.patch.object(sandbox.sys, "platform", "linux"):
            env = command_env(root)
        self.assertEqual((env["LANG"], env["LC_ALL"]), ("C.UTF-8", "C.UTF-8"))
        self.assertIn(os.path.dirname(sys.executable), env["PATH"].split(":"))
        self.assertEqual((env["HOME"], env["TMPDIR"]), ("/w/.home", "/w/.tmp"))
        self.assertEqual(set(env), {"PATH", "HOME", "TMPDIR", "LANG", "LC_ALL"})


class SelfCheck(unittest.TestCase):
    OWN = {"net": "net:[1]", "pid": "pid:[1]", "mnt": "mnt:[1]"}
    SOUND = ("inside=ok\nusr=read-only\noutside=hidden\nnet=net:[2]\npid=pid:[2]\nmnt=mnt:[2]\n"
             "CapPrm=0000000000000000\nCapEff=0000000000000000\nNoNewPrivs=1\n")

    def test_a_sound_sandbox_passes(self):
        self.assertIsNone(probe_verdict(0, self.SOUND, self.OWN))

    def test_leaks_are_named(self):
        leaky = (self.SOUND.replace("usr=read-only", "usr=writable").replace("net:[2]", "net:[1]")
                 .replace("outside=hidden", "outside=visible").replace("CapEff=0000000000000000", "CapEff=000001ffffffffff")
                 .replace("NoNewPrivs=1", "NoNewPrivs=0"))
        verdict = probe_verdict(0, leaky, self.OWN)
        for part in ("/usr is writable", "outside the working directory is visible", "net namespace",
                     "CapEff is 000001ffffffffff", "no_new_privs"):
            self.assertIn(part, verdict)
        self.assertNotIn("pid namespace", verdict)
        self.assertIn("CapPrm is unknown", probe_verdict(0, self.SOUND.replace("CapPrm", "Other"), self.OWN))

    def test_failures_come_with_a_hint(self):
        verdict = probe_verdict(1, "bwrap: setting up uid map: Permission denied\n", self.OWN)
        self.assertIn("exit code 1", verdict)
        self.assertIn("setting up uid map", verdict)
        self.assertIn("apparmor_restrict_unprivileged_userns", verdict)
        self.assertIn("too old", probe_verdict(1, "bwrap: Unknown option --cap-drop\n", self.OWN))
        self.assertIn("no output", probe_verdict(0, "", self.OWN))


class Switch(unittest.TestCase):
    def setUp(self):
        self.parent = tempfile.mkdtemp(prefix="pecan_test_")

    def tearDown(self):
        self.assertEqual(os.listdir(self.parent), [])
        os.rmdir(self.parent)

    def test_off_runs_without_a_sandbox_and_says_so(self):
        for value in ("off", "OFF", "0", "false", "no"):
            with mock.patch.dict(os.environ, {"PECAN_SANDBOX": value}):
                with self.assertWarnsRegex(RuntimeWarning, "without a sandbox"):
                    self.assertIsNone(resolve_sandbox())
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    ws = Workspace.create(self.parent)
                self.assertFalse(ws.sandboxed)
                ws.cleanup()
        with mock.patch.dict(os.environ, {"PECAN_SANDBOX": "on"}):
            if sandbox_available():
                self.assertIsNotNone(resolve_sandbox())
            else:
                self.assertRaises(SandboxUnavailable, resolve_sandbox)

    def test_no_sandbox_is_an_error(self):
        missing = (None, "bubblewrap (bwrap) is not installed.")
        out = Path(self.parent) / "run"
        with mock.patch.object(sandbox, "_detect", return_value=missing), mock.patch.dict(os.environ, {"PECAN_SANDBOX": ""}):
            with self.assertRaises(SandboxUnavailable) as caught:
                Workspace.create(self.parent)  # leaves no directory behind
            self.assertIn("not installed", str(caught.exception))
            self.assertIn("PECAN_SANDBOX=off", str(caught.exception))
            self.assertFalse(sandbox_available())
            Workspace.create(self.parent, sandbox=False).cleanup()  # not wanted: nothing to check
            with self.assertRaises(SandboxUnavailable):
                PlanEnv(HeuristicChat())  # at once, not in every rollout
            PlanEnv(HeuristicChat(), config=EnvConfig(sandbox=False))
            with self.assertRaises(SystemExit) as caught:
                run.main(["--mock", "--synthetic", "1", "--out", str(out)])
            self.assertIn("Cannot sandbox", str(caught.exception.code))
            self.assertFalse(out.exists())  # stopped before anything ran


@unittest.skipUnless(sandbox_available(), "no sandbox on this machine")
class SandboxTest(unittest.TestCase):
    def setUp(self):
        self.parent = tempfile.mkdtemp(prefix="pecan_test_")
        self.ws = Workspace.create(self.parent)
        self.assertTrue(self.ws.sandboxed)

    def tearDown(self):
        self.ws.cleanup()
        for p in Path(self.parent).iterdir():
            p.unlink()
        os.rmdir(self.parent)

    def test_writes_outside_never_reach_the_machine(self):
        target = Path(self.parent) / "outside.txt"
        out, code = self.ws.bash(f"echo x > {target}")
        self.assertFalse(target.exists())
        if _kind() == "sandbox-exec":  # under bubblewrap the write lands in the sandbox's own /tmp
            self.assertNotEqual(code, 0)
            self.assertIn("Operation not permitted", out)

    def test_no_network(self):
        # A listener on this machine, so the control case never leaves it.
        server = socket.socket()
        server.bind(("127.0.0.1", 0))
        server.listen(1)
        port = server.getsockname()[1]
        probe = f"python3 -c \"import socket; socket.create_connection(('127.0.0.1', {port}), timeout=3); print('connected')\""
        try:
            out, _ = self.ws.bash(probe, timeout=20)
            self.assertNotIn("connected", out)
            free = Workspace.create(self.parent, sandbox=False)
            try:
                out, _ = free.bash(probe, timeout=20)
            finally:
                free.cleanup()
            self.assertIn("connected", out)  # the probe itself works
        finally:
            server.close()

    def test_cli_reports_the_sandbox(self):
        done = subprocess.run([sys.executable, "-m", "pecan_lite.sandbox"], capture_output=True, text=True,
                              env={**os.environ, "PECAN_SANDBOX": ""})
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assertIn(f"Sandbox: {_kind()}", done.stdout)


@unittest.skipUnless(_kind() == "bwrap", "bubblewrap is the Linux sandbox")
class BubblewrapTest(unittest.TestCase):
    def setUp(self):
        self.parent = tempfile.mkdtemp(prefix="pecan_test_")
        self.ws = Workspace.create(self.parent)

    def tearDown(self):
        self.ws.cleanup()
        os.rmdir(self.parent)

    def test_only_the_system_and_the_working_directory_are_there(self):
        box = self.ws.box
        tops = {"proc", "dev", "tmp"} | {Path(p).parts[1] for p, _ in box.mounts} | {self.ws.root.parts[1]}
        out, code = self.ws.bash("ls -A /")
        self.assertEqual(code, 0, out)
        self.assertLessEqual(set(out.split()), tops)
        hidden = [Path(__file__).resolve(), Path(self.parent)]  # the project, and the directory around this one
        cache = Path.home() / ".cache"
        if cache.exists() and not any(Path(p) in (cache, *cache.parents) or cache in Path(p).parents for p, _ in box.mounts):
            hidden.append(cache)  # where the dataset cache usually is
        for path in hidden:
            out, _ = self.ws.bash(f"ls -A {path} | head -3; test -e {path}/outside.txt && echo LEAK")
            self.assertNotIn("LEAK", out)
        out, _ = self.ws.bash(f"test -e {hidden[0]} && echo LEAK || echo hidden")
        self.assertEqual(out.strip(), "hidden")

    def test_other_processes_are_out_of_sight(self):
        holder = subprocess.Popen(["sleep", "30"], env={"PATH": "/usr/bin:/bin", "PECAN_TEST_SECRET": "s3cret"})
        probe = "cat /proc/[0-9]*/environ 2>/dev/null | tr '\\0' '\\n' | grep -c PECAN_TEST_SECRET"
        try:
            inside, _ = self.ws.bash(probe)
            free = Workspace.create(self.parent, sandbox=False)
            try:
                outside, _ = free.bash(probe)
            finally:
                free.cleanup()
        finally:
            holder.kill()
            holder.wait()
        self.assertEqual(inside.strip(), "0")
        self.assertNotEqual(outside.strip(), "0")  # the probe finds it without the sandbox

    def test_tmp_is_private(self):
        with tempfile.NamedTemporaryFile(dir="/tmp", prefix="pecan_host_") as f:
            marker = f"pecan_inside_{uuid.uuid4().hex}"
            out, code = self.ws.bash(f"test -e {f.name} && echo visible; echo x > /tmp/{marker} && echo wrote")
        self.assertEqual(out.split(), ["wrote"])
        self.assertFalse(Path("/tmp", marker).exists())

    def test_system_is_read_only_and_powerless(self):
        out, _ = self.ws.bash("touch /usr/pecan_x; touch /etc/pecan_x; grep -E '^(CapPrm|CapEff|NoNewPrivs):' /proc/self/status")
        self.assertEqual(out.count("Read-only file system"), 2, out)
        status = dict(line.split(":") for line in out.splitlines() if line.startswith(("Cap", "NoNew")))
        self.assertEqual({k: v.strip() for k, v in status.items()},
                         {"CapPrm": "0" * 16, "CapEff": "0" * 16, "NoNewPrivs": "1"})

    def test_the_tools_plans_use(self):
        command = ("printf 'b\\na\\nb\\n' > x.txt && sort x.txt | uniq -c | sort -rn | awk '{print $2, $1}' && "
                   "split -l 2 x.txt part_ && ls part_* | wc -l && cut -c1 x.txt | tr -d '\\n' && echo && "
                   "grep -c b x.txt && sed -n 2p x.txt && python3 -c 'print(6 * 7)'")
        out, code = self.ws.bash(command)
        self.assertEqual(code, 0, out)
        self.assertEqual(out.splitlines(), ["b 2", "a 1", "2", "bab", "2", "a", "42"])

    def test_a_timeout_kills_everything(self):
        marker = f"pecan-{uuid.uuid4().hex}"
        command = f"python3 -c 'import os, time; os.setsid(); time.sleep(60)' {marker} & sleep 60"
        out, code = self.ws.bash(command, timeout=0.5)
        self.assertIsNone(code)
        time.sleep(0.2)
        self.assertEqual(_running(marker), [])


if __name__ == "__main__":
    unittest.main()
