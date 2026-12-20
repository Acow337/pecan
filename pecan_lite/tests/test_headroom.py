"""Tests for headroom.py (task T4) and the mock planner it runs on: the best-of-k formula, the summary,
the command line, and generator, environment and headroom end to end (task T5)."""
from __future__ import annotations

import contextlib
import io
import itertools
import json
import math
import random
import tempfile
import unittest
from pathlib import Path
from statistics import mean

from pecan_lite import headroom, run, synth
from pecan_lite.env import EnvConfig, PlanEnv
from pecan_lite.headroom import expected_max, per_question, report, throughput_stats
from pecan_lite.mock import HeuristicChat, plan_reply, synthetic_items


def brute_force(scores, k):
    return mean(max(subset) for subset in itertools.combinations(scores, k))


class ExpectedMax(unittest.TestCase):
    def test_matches_brute_force(self):
        rng = random.Random(0)
        for _ in range(300):
            n = rng.randint(1, 9)
            pool = rng.choice([[0.0, 1.0], [0.0, 0.25, 0.5, 1.0], None])  # ties, and scores between 0 and 1
            scores = [rng.choice(pool) if pool else rng.random() for _ in range(n)]
            for k in range(1, n + 1):
                self.assertAlmostEqual(expected_max(scores, k), brute_force(scores, k), places=12, msg=(scores, k))

    def test_zero_one_rewards_give_the_unbiased_pass_at_k(self):
        for n in range(1, 17):
            for c in range(n + 1):  # c right out of n: pass@k = 1 - C(n - c, k) / C(n, k)
                scores = [1.0] * c + [0.0] * (n - c)
                for k in range(1, n + 1):
                    self.assertAlmostEqual(expected_max(scores, k), 1 - math.comb(n - c, k) / math.comb(n, k), places=12)

    def test_ends(self):
        scores = [0.2, 0.9, 0.4, 0.4]
        self.assertAlmostEqual(expected_max(scores, 1), mean(scores))
        self.assertEqual(expected_max(scores, 4), 0.9)
        for k in (0, 5):
            with self.assertRaises(ValueError):
                expected_max(scores, k)


def fake(qid, n, reward, status="ok", *, arm="plan", budget=4):
    return {"arm": arm, "id": qid, "budget": budget, "sample": n, "dataset": "spam", "context_len": 8192,
            "answer_type": "ANSWER_TYPE.LABEL", "status": status, "reward": reward, "sub_calls": 4, "llm_rounds": 3,
            "tokens": {"policy_completion": 100, "total": 1000}, "seconds": 1.0}


class Summary(unittest.TestCase):
    def setUp(self):
        statuses = ["ok", "no_json", "budget_exceeded", "ok"]
        self.records = [fake("q1", n, r, s) for n, (r, s) in enumerate(zip([1.0, 0.0, 0.0, 0.0], statuses))]
        self.records += [fake("q2", n, 0.5) for n in range(2)]  # fewer samples

    def test_per_question(self):
        rows = {r["id"]: r for r in per_question(self.records, [1, 2, 4])}
        q1, q2 = rows["q1"], rows["q2"]
        self.assertEqual((q1["pass@1"], q1["best@2"], q1["best@4"]), (0.25, 0.5, 1.0))
        self.assertEqual((q1["valid"], q1["over_budget"], q1["samples"]), (0.75, 0.25, 4))
        self.assertEqual((q2["pass@1"], q2["best@2"], q2["answer_type"]), (0.5, 0.5, "LABEL"))
        self.assertNotIn("best@4", q2)

    def test_report(self):
        text = report(self.records, [1, 2, 4, 8], "Models.")
        self.assertIn("Models. 6 samples of 2 combinations of arm, question and budget (4 samples for 1, 2 samples for 1).", text)
        # best@4 only from q1, so marked; best@8 from no one, so left out
        self.assertIn("| all | plan | 2 | 0.375 | 0.500 | 1.000* | +0.750* | 0.217 | 88% | 12% |", text)
        self.assertNotIn("best@8", text)
        self.assertIn("| 4 | plan | 2 |", text)
        self.assertIn("| 8K | plan | 2 |", text)
        self.assertIn("| plan | 67% | 17% | 17% | 6 |", text)
        self.assertIn("## Throughput and caching", text)
        self.assertEqual(report([], [1]), "# Headroom\n\nNo samples yet.\n")

    def test_throughput_and_cache_rates(self):
        rich = [
            {
                **fake("q1", 0, 1.0),
                "seconds": 2.0,
                "sub_calls": 4,
                "sub_calls_physical": 4,
                "cache_hits": 0,
                "usage": {
                    "planner": {"calls": 1, "prompt_tokens": 1000, "cached_tokens": 600, "completion_tokens": 120},
                    "sub": {"calls": 4, "prompt_tokens": 8000, "cached_tokens": 2000, "completion_tokens": 400},
                    "finalizer": {"calls": 1, "prompt_tokens": 1000, "cached_tokens": 400, "completion_tokens": 30},
                },
            },
            {
                **fake("q1", 1, 1.0),
                "seconds": 0.4,
                "sub_calls": 4,
                "sub_calls_physical": 0,
                "cache_hits": 5,  # 4 sub + 1 finalizer from local ChatCache
                "usage": {
                    "planner": {"calls": 1, "prompt_tokens": 1000, "cached_tokens": 900, "completion_tokens": 110},
                },
            },
        ]
        arm_rows, role_rows = throughput_stats(rich)
        self.assertEqual(len(arm_rows), 1)
        a = arm_rows[0]
        self.assertEqual((a["sub_calls_logical"], a["sub_calls_physical"], a["cache_hits"]), (8, 4, 5))
        # 5 physical cached-role calls (4 sub + 1 finalizer) + 5 cache hits => 50% local cache hit rate
        self.assertAlmostEqual(a["local_cache_rate"], 0.5)
        # prompt tokens = 11000, cached tokens = 3900
        self.assertAlmostEqual(a["prefix_cache_rate"], 3900 / 11000)
        roles = {r["role"]: r for r in role_rows}
        self.assertAlmostEqual(roles["planner"]["prefix_cache_rate"], 1500 / 2000)
        self.assertAlmostEqual(roles["sub"]["prefix_cache_rate"], 2000 / 8000)
        md = report(rich, [1, 2])
        self.assertIn("| plan | 2 | 1.20 | 1.20 | 2.00 | 8 / 4 | 50% | 35% | 11,000 | 3,900 | 660 |", md)
        self.assertIn("| planner | 2 | 2,000 | 1,500 | 75% | 230 |", md)


class MockPlanner(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.items = synthetic_items(n_docs=1, n_records=120, seed=3)  # a LABEL and a NUMERIC question
        cls.numeric = next(i for i in cls.items if i.answer_type.endswith("NUMERIC"))

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.env = PlanEnv(HeuristicChat(), config=EnvConfig(workspace_dir=self.tmp.name))

    def tearDown(self):
        self.tmp.cleanup()

    def test_at_temperature_zero_every_budget_gets_a_right_plan(self):
        for budget in (0, 1, 2, 7, 500):
            for item in self.items:
                out = self.env.rollout(item, budget, HeuristicChat())
                self.assertEqual((out.status, out.reward), ("ok", 1.0), (budget, out.problems, out.error))
                self.assertEqual(out.sub_calls, min(budget, 120))  # as many calls as the budget allows

    def test_each_mistake_goes_wrong_its_own_way(self):
        expected = {"over_budget": "budget_exceeded", "prose": "no_json", "unknown_step": "invalid_plan"}
        for mistake, status in expected.items():
            for budget, seed in itertools.product((1, 3, 8), range(3)):
                reply = plan_reply(120, budget, random.Random(seed), mistake=mistake)
                out = self.env.evaluate(self.numeric, budget, reply)
                self.assertEqual((out.status, out.reward), (status, 0.0), (mistake, budget, seed))
        out = self.env.evaluate(self.numeric, 4, plan_reply(120, 4, mistake="records_left_out"))
        self.assertEqual(out.status, "ok")
        self.assertLess(out.reward, 1.0)

    def test_mistakes_that_cannot_happen(self):
        self.assertEqual(plan_reply(120, 0, mistake="over_budget"), plan_reply(120, 0))  # counts by keywords
        self.assertEqual(plan_reply(120, 0, mistake="records_left_out"), plan_reply(120, 0))
        self.assertEqual(plan_reply(5, 10, mistake="over_budget"), plan_reply(5, 10))  # a record per call fits
        with self.assertRaises(ValueError):
            plan_reply(120, 4, mistake="typo")

    def test_samples_vary_above_temperature_zero_and_repeat_with_the_same_seed(self):
        messages = self.env.messages(self.items[0], 4)

        def replies(seed):
            return [HeuristicChat(temperature=1.0, seed=f"{seed}/{n}").complete(messages).content for n in range(40)]

        self.assertEqual(replies(0), replies(0))
        self.assertGreater(len(set(replies(0))), 3)
        self.assertNotEqual(replies(0), replies(1))
        # one client answers the same prompt with a fixed series
        series = [HeuristicChat(temperature=1.0, seed=7) for _ in range(2)]
        self.assertEqual(*[[c.complete(messages).content for _ in range(10)] for c in series])
        self.assertEqual(len({HeuristicChat().complete(messages).content for _ in range(5)}), 1)


class CommandLine(unittest.TestCase):
    """`python -m pecan_lite.headroom --mock` on synthetic documents: 2 documents, 2 questions each."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def cli(self, *argv):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = headroom.main(["--mock", "--synthetic", "2", "--budgets", "0,3", "--arms", "plan,solo", *argv])
        self.assertEqual(code, 0)
        return out.getvalue()

    def samples(self, name):
        return {(r["arm"], r["id"], r["budget"], r["sample"]): r for r in headroom.load_samples(self.root / name / "samples.jsonl")}

    def test_a_run_resumes_to_the_samples_of_one_long_run(self):
        a = str(self.root / "a")
        self.assertIn("48 to run, 0 already", self.cli("--samples", "3", "--out", a))  # 4 x 2 budgets x 2 arms x 3
        self.assertIn("32 to run, 48 already", self.cli("--samples", "5", "--out", a))
        self.assertIn("0 to run, 80 already", self.cli("--samples", "5", "--out", a))
        self.cli("--samples", "5", "--out", str(self.root / "b"))
        split, whole = self.samples("a"), self.samples("b")
        self.assertEqual(len(split), 80)
        self.assertEqual(split.keys(), whole.keys())
        fields = ("status", "reward", "answer", "completion", "sub_calls")
        for key, r in split.items():
            self.assertEqual([r.get(f) for f in fields], [whole[key].get(f) for f in fields], key)
        plan = [r for r in split.values() if r["arm"] == "plan"]
        self.assertGreater(len({r["status"] for r in plan}), 2)  # sampled plans go wrong in several ways
        self.assertFalse(any(r["status"] == "error" for r in split.values()))
        self.assertTrue(all(r["gold"] and r["question"] and "context" not in r for r in split.values()))

        summary = (self.root / "a" / "summary.md").read_text()
        for part in ("Sampled model mock-heuristic at temperature 1.0", "## By budget", "## By context length",
                     "## By answer type", "best@4 - pass@1", "| 0 | plan | 4 |", "| 3 | solo | 4 |"):
            self.assertIn(part, summary)
        self.assertEqual(self.cli("--summary-only", "--out", a), summary)
        self.assertEqual(len((self.root / "a" / "invocations.jsonl").read_text().splitlines()), 3)
        self.assertEqual(json.loads((self.root / "a" / "manifest.json").read_text())["fingerprint"]["temperature"], 1.0)

    def test_other_settings_need_a_new_out(self):
        a = str(self.root / "a")
        self.cli("--samples", "1", "--out", a)
        for change in (["--temperature", "0.5"], ["--records-per-chunk", "100"], ["--plan-max-steps", "5"]):
            with self.assertRaises(SystemExit) as caught, contextlib.redirect_stdout(io.StringIO()):
                self.cli("--samples", "1", "--out", a, *change)
            self.assertIn("use a new --out", str(caught.exception.code))
        # settings that cannot change a sample
        self.assertIn("0 to run", self.cli("--samples", "1", "--out", a, "--workers", "1", "--map-workers", "2", "--no-cache"))

    def test_no_headroom_at_temperature_zero(self):
        out = self.root / "cold"
        self.cli("--samples", "4", "--temperature", "0", "--arms", "plan", "--out", str(out))
        rows = per_question(headroom.load_samples(out / "samples.jsonl"), [1, 2, 4])
        self.assertEqual(len(rows), 8)
        for row in rows:
            self.assertEqual((row["pass@1"], row["best@4"], row["sd"], row["valid"]), (1.0, 1.0, 0.0, 1.0), row["id"])

    def test_list_and_bad_options(self):
        text = self.cli("--list", "--out", str(self.root / "x"))
        self.assertIn("4 questions in 2 context windows", text)
        self.assertFalse((self.root / "x").exists())
        for bad in (["--arms", "plan,best"], ["--budgets", "4,x"], ["--budgets", "-1"], ["--samples", "0"], ["--ks", "0"]):
            with self.assertRaises(SystemExit), contextlib.redirect_stdout(io.StringIO()):
                self.cli("--out", str(self.root / "x"), *bad)
        self.assertFalse((self.root / "x").exists())


class FromGeneratedQuestions(unittest.TestCase):
    """Generator, environment and headroom end to end (task T5). Needs OOLONG-synth's validation split in
    the local Hugging Face cache."""

    @classmethod
    def setUpClass(cls):
        try:
            synth.load_split("validation")
        except Exception as exc:  # not downloaded
            raise unittest.SkipTest(f"OOLONG-synth is not in the local cache ({type(exc).__name__})")
        cls.tmp = tempfile.TemporaryDirectory()
        cls.made = Path(cls.tmp.name) / "synth"
        with contextlib.redirect_stdout(io.StringIO()):
            synth.main(["make", "--lengths", "4k", "--windows", "2", "--questions", "4", "--datasets", "trec_coarse",
                        "--out", str(cls.made)])

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_selecting_generated_questions(self):
        everything = run.select_items(run.parse_args(["--generated", str(self.made)]))
        self.assertEqual(len(everything), 8)
        self.assertEqual({(i.dataset, i.context_len) for i in everything}, {("synth/trec_coarse", 4096)})
        for name in ("trec_coarse", "synth/trec_coarse"):
            chosen = run.select_items(run.parse_args(["--generated", str(self.made), "--datasets", name, "--lengths", "4k"]))
            self.assertEqual(len(chosen), 8)
        self.assertEqual(run.select_items(run.parse_args(["--generated", str(self.made), "--datasets", "spam"])), [])
        two = run.select_items(run.parse_args(["--generated", str(self.made), "--per-cell", "2"]))
        self.assertEqual(len(two), 2)
        kind = everything[0].answer_type.replace("ANSWER_TYPE.", "")
        same = run.select_items(run.parse_args(["--generated", str(self.made), "--answer-types", kind.lower()]))
        self.assertTrue(same and all(i.answer_type == everything[0].answer_type for i in same))

    def test_headroom_on_generated_questions(self):
        out = Path(self.tmp.name) / "headroom"
        with contextlib.redirect_stdout(io.StringIO()):
            code = headroom.main(["--mock", "--generated", str(self.made), "--budgets", "1,4", "--samples", "2",
                                  "--out", str(out)])
        self.assertEqual(code, 0)
        records = headroom.load_samples(out / "samples.jsonl")
        self.assertEqual(len(records), 8 * 2 * 2)
        statuses = {"ok", "exec_error", "no_answer", "budget_exceeded", "no_json", "invalid_plan"}
        self.assertTrue(all(r["status"] in statuses for r in records))
        self.assertTrue(any(r["sub_calls"] == 4 for r in records if r["budget"] == 4))  # plans read the records
        self.assertIn("## By answer type", (out / "summary.md").read_text())


if __name__ == "__main__":
    unittest.main()
