"""End-to-end runs with the rule-based mock model: no network, no cost."""
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from pecan_lite import run, stats
from pecan_lite.methods import METHODS, Config, Models, interpret, run_method
from pecan_lite.mock import HeuristicChat, synthetic_items
from pecan_lite.oolong import score
from pecan_lite.sandbox import Workspace
from pecan_lite.tools import CallBudget, SubModel, Toolbox, ToolSettings
from pecan_lite.llm import UsageMeter


class Methods(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.items = synthetic_items(n_docs=2, n_records=120, seed=3)
        cls.models = Models.same(HeuristicChat())

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.cfg = Config(workspace_dir=self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_every_method_answers_correctly(self):
        for name in METHODS:
            for item in self.items:
                with self.subTest(method=name, item=item.id):
                    out = run_method(name, item.question, item.context, self.models, self.cfg)
                    self.assertEqual(out.status, "ok", out.error)
                    self.assertEqual(score(out.answer, item)["score"], 1.0, out.answer)
        self.assertEqual(list(Path(self.tmp.name).iterdir()), [])  # workspaces are removed

    def test_pecan_records_plan_usage_and_tools(self):
        item = self.items[0]
        out = run_method("pecan", item.question, item.context, self.models, self.cfg)
        self.assertEqual(out.stops, {"planner": "finished", "executor": "finished"})
        self.assertEqual([s["type"] for s in out.plan["steps"]], ["bash", "llm_map", "bash"])
        self.assertEqual(out.sub_calls, 3)  # 120 records in chunks of 40
        self.assertEqual(set(out.usage), {"planner", "executor", "sub"})
        self.assertEqual(out.tool_counts, {"bash": 3, "llm_query": 0, "llm_map": 1})
        self.assertIn("Plan:\n1. bash: mkdir -p chunks", out.transcripts["executor"][0]["content"])

    def test_pecan_interp_runs_the_plan_without_a_model(self):
        item = self.items[1]
        out = run_method("pecan_interp", item.question, item.context, self.models, self.cfg)
        self.assertEqual(set(out.usage), {"planner", "sub", "finalizer"})
        self.assertIn("## Step 3.", out.transcripts["finalizer"][1]["content"])

    def test_sub_call_budget_is_enforced(self):
        item = self.items[1]
        cfg = Config(workspace_dir=self.tmp.name, max_sub_calls=2)
        out = run_method("pecan", item.question, item.context, self.models, cfg)
        self.assertEqual(out.sub_calls, 0)
        observations = [m["content"] for m in out.transcripts["executor"] if m["role"] == "tool"]
        self.assertTrue(any("needs 3 sub-model calls but only 2 of 2 are left" in o for o in observations))
        self.assertLess(score(out.answer, item)["score"], 1.0)

    def test_direct_marks_truncation(self):
        item = self.items[0]
        out = run_method("direct", item.question, item.context, self.models, Config(direct_max_chars=2000))
        self.assertTrue(out.truncated)
        self.assertIn("characters>", out.transcripts["direct"][1]["content"])  # the document is not stored

    def test_failures_become_records(self):
        out = run_method("pecan", "q", "text", Models.same(_Broken()), self.cfg)
        self.assertEqual(out.status, "no_answer")
        self.assertTrue(out.stops["planner"].startswith("error: RuntimeError"))

    def test_interpreter_logs_failing_steps(self):
        ws = Workspace.create(self.tmp.name)
        try:
            ws.write("context.txt", "x")
            sub = SubModel(HeuristicChat(), UsageMeter(), CallBudget(5), 100, 100)
            tools = Toolbox(ws, sub, ToolSettings())
            plan = {"notes": "", "steps": [
                {"type": "llm_query", "input": "missing.txt", "question": "q", "output": "o.txt"},
                {"type": "bash", "command": "echo still running"},
            ]}
            log = interpret(plan, tools)
        finally:
            ws.cleanup()
        self.assertIn("ERROR: missing.txt does not exist", log)
        self.assertIn("still running", log)


class _Broken:
    model = "broken"

    def complete(self, *args, **kwargs):
        raise RuntimeError("no service")


class Runner(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.out = Path(self.tmp.name) / "run"

    def tearDown(self):
        self.tmp.cleanup()

    def invoke(self, *extra):
        argv = ["--mock", "--synthetic", "2", "--methods", "direct,solo,pecan,pecan_interp", "--workers", "3",
                "--out", str(self.out), *extra]
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            code = run.main(argv)
        return code, buffer.getvalue()

    def test_run_resume_and_settings_guard(self):
        code, printed = self.invoke()
        self.assertEqual(code, 0)
        records = [json.loads(line) for line in (self.out / "results.jsonl").read_text().splitlines()]
        self.assertEqual(len(records), 16)
        self.assertTrue(all(r["score"] == 1.0 and r["status"] == "ok" for r in records))
        self.assertEqual(len(list((self.out / "transcripts").glob("*/*.json"))), 16)
        manifest = json.loads((self.out / "manifest.json").read_text())
        self.assertEqual(manifest["fingerprint"]["models"]["sub"], "mock-heuristic")
        self.assertIn("Score, official OOLONG scorer", printed)

        code, printed = self.invoke()  # nothing left to do
        self.assertIn("0 to run, 16 already in", printed)
        self.assertEqual(len((self.out / "results.jsonl").read_text().splitlines()), 16)

        with self.assertRaises(SystemExit) as stop, contextlib.redirect_stdout(io.StringIO()):
            run.main(["--mock", "--synthetic", "2", "--max-sub-calls", "5", "--out", str(self.out)])
        self.assertIn("config.max_sub_calls", str(stop.exception))

    def test_stats(self):
        self.invoke()
        records = stats.load([self.out / "results.jsonl"])
        table = stats.score_table(records, methods=["pecan", "direct"])
        self.assertTrue(table.startswith("| context_len | pecan | direct |"))
        p = stats.paired(records, "pecan", "direct", n_boot=200)
        self.assertEqual((p["n"], p["windows"], p["mean_diff"], p["ci95"]), (4, 2, 0, (0, 0)))
        self.assertIn("pecan - direct", stats.format_paired(p))


if __name__ == "__main__":
    unittest.main()
