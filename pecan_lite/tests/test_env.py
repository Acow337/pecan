"""The single-turn plan environment, with the rule-based mock models: no network, no cost."""
import json
import tempfile
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from pecan_lite.env import CachedChat, ChatCache, EnvConfig, PlanEnv, extract_plan, line_shape, llm_rounds, recon
from pecan_lite.llm import ChatResponse, UsageMeter
from pecan_lite.methods import StepResult, run_steps
from pecan_lite.mock import HeuristicChat, ScriptedChat, standard_steps, synthetic_items, text_response
from pecan_lite.sandbox import Workspace
from pecan_lite.tools import BudgetExceeded, CallBudget, SubModel, Toolbox, ToolSettings

BASH = {"type": "bash", "command": "echo hi"}
# Counts the labels with awk alone, by the keywords that define them in the synthetic documents.
COUNT_WITH_AWK = {"type": "bash", "command": (
    "awk '/^Date:/ {l = tolower($0); if (l ~ /apple|anchor|acorn/) c[\"alpha\"]++; "
    "else if (l ~ /butter|bridge|button/) c[\"beta\"]++; else if (l ~ /garden|guitar|galaxy/) c[\"gamma\"]++} "
    "END {for (k in c) print c[k], k}' context.txt")}


def reply(steps, *, prose: str = "") -> str:
    return f"{prose}```json\n{json.dumps({'steps': steps}, indent=1)}\n```"


class ExtractPlan(unittest.TestCase):
    def test_plain_fenced_and_with_prose(self):
        for text in (json.dumps({"steps": [BASH]}), reply([BASH]), reply([BASH], prose="Here is the plan:\n")):
            plan, status, problems = extract_plan(text)
            self.assertEqual((status, problems), ("ok", []))
            self.assertEqual(plan["steps"], [{"type": "bash", "command": "echo hi"}])

    def test_thinking_is_ignored(self):
        decoy = json.dumps({"steps": [{"type": "bash", "command": "echo decoy"}]})
        real = json.dumps({"steps": [BASH]})
        for text in (f"<think>{decoy}</think>{real}", f"{real}<think>{decoy}</think>", f"{decoy}</think>\n{real}"):
            plan, status, _ = extract_plan(text)
            self.assertEqual((status, plan["steps"][0]["command"]), ("ok", "echo hi"), text)
        self.assertEqual(extract_plan(f"<think>{real}")[1], "no_json")  # the thinking never ended

    def test_the_last_object_with_steps_wins(self):
        awk = {"type": "bash", "command": "awk '{print $1}' context.txt | sort | uniq -c"}
        text = f'{{"steps": [{json.dumps(BASH)}]}} then {{"steps": [{json.dumps(awk)}]}} and {{"note": "done"}}'
        plan, status, _ = extract_plan(text)
        self.assertEqual((status, plan["steps"][0]["command"]), ("ok", awk["command"]))

    def test_steps_may_be_a_json_string(self):
        plan, status, _ = extract_plan(json.dumps({"steps": json.dumps([BASH])}))
        self.assertEqual((status, len(plan["steps"])), ("ok", 1))

    def test_failures(self):
        self.assertEqual(extract_plan("I would split the file {first} and then count.")[:2], (None, "no_json"))
        self.assertEqual(extract_plan("")[:2], (None, "no_json"))
        plan, status, problems = extract_plan('{"steps": [{"type": "python", "code": "print(1)"}]}')
        self.assertEqual((plan, status), (None, "invalid_plan"))
        self.assertIn("type must be bash, llm_query or llm_map", problems[0])
        self.assertEqual(extract_plan('{"plan": []}')[1], "invalid_plan")
        self.assertEqual(extract_plan('{"steps": [{"type": "llm_map", "input": "chunks/*"}]}')[1], "invalid_plan")
        plan, status, problems = extract_plan(json.dumps({"steps": [BASH] * 21}))
        self.assertEqual(status, "invalid_plan")
        self.assertIn("at most 20", problems[0])


class Recon(unittest.TestCase):
    def setUp(self):
        self.doc = synthetic_items(n_docs=1, n_records=120, seed=3)[0].context

    def test_summary(self):
        text = recon(self.doc)
        self.assertLessEqual(len(text), 3000)
        self.assertTrue(text.startswith(f"context.txt: {len(self.doc):,} characters, 122 lines (0 blank)."))
        self.assertIn('- "Date:": 120 lines (lines 2-121, contiguous)', text)
        self.assertIn("     1| The following lines contain 120 short messages", text)
        self.assertIn("   122| The following lines contain 120 short messages", text)
        self.assertEqual(text, recon(self.doc))

    def test_numbers_lines_like_grep(self):
        text = "head\n\n" + "\n".join(f"Date: {i}" for i in range(1, 101)) + "\n\ntail\n"
        summary = recon(text)
        self.assertIn("104 lines (2 blank)", summary)  # the final newline does not start a line
        for line in summary.splitlines():
            if "| Date: " in line:
                number, shown = line.split("| ", 1)
                self.assertEqual(shown, f"Date: {int(number) - 2}")
        self.assertIn("   104| tail", summary)

    def test_stays_within_the_limit(self):
        long_lines = "\n".join(f"Date: {i} || " + "x" * 2000 for i in range(20_000))
        for text in (long_lines, "y" * 1_000_000, "", "\n\n\n"):
            for limit in (3000, 1200):
                self.assertLessEqual(len(recon(text, limit)), limit)
        self.assertIn("1 line (0 blank)", recon("y" * 1_000_000))
        self.assertIn("more characters]", recon(long_lines))  # long lines are cut, with a note

    def test_line_shape(self):
        self.assertEqual(line_shape("Date: Jun 04, 2025 || User: 1"), "Date:")
        self.assertEqual(line_shape("  2024-01-05 something"), "9-9-9")
        self.assertEqual(line_shape("   "), "")


class Steps(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.ws = Workspace.create(self.tmp.name)
        self.ws.write("context.txt", "line one\nline two\n")
        self.ws.write("parts/a.txt", "alpha apple\n")
        self.ws.write("parts/b.txt", "beta bridge\n")

    def tearDown(self):
        self.ws.cleanup()
        self.tmp.cleanup()

    def tools(self, budget: int) -> Toolbox:
        return Toolbox(self.ws, SubModel(HeuristicChat(), UsageMeter(), CallBudget(budget), 1000, 100), ToolSettings())

    def test_results_record_what_happened(self):
        plan = {"steps": [
            {"type": "bash", "command": "false"},
            {"type": "llm_query", "input": "missing.txt", "question": "q", "output": "o.txt"},
            {"type": "llm_query", "input": "parts/a.txt", "question": "q", "output": "o.txt"},
            {"type": "llm_map", "input": "parts/*.txt", "question": "q", "output": "out"},
            BASH,
        ]}
        results = run_steps(plan, self.tools(10))
        self.assertEqual([r.exit_code for r in results], [1, None, None, None, 0])
        self.assertEqual([r.error for r in results], [None, "ValueError", None, None, None])
        self.assertEqual([r.calls for r in results], [0, 0, 1, 2, 0])
        self.assertEqual([r.failed for r in results], [True, True, False, False, False])
        self.assertEqual(results[1].observation, "ERROR: missing.txt does not exist")

    def test_a_budget_error_can_end_the_run(self):
        plan = {"steps": [{"type": "llm_map", "input": "parts/*.txt", "question": "q", "output": "out"}, BASH]}
        results = run_steps(plan, self.tools(1), stop_on=(BudgetExceeded,))
        self.assertEqual(len(results), 1)
        self.assertEqual((results[0].error, results[0].calls), ("BudgetExceeded", 0))
        self.assertEqual(len(run_steps(plan, self.tools(1))), 2)  # without stop_on the run goes on

    def test_llm_rounds(self):
        def step(kind, calls=0):
            return StepResult({"type": kind}, "", calls=calls)

        steps = [step("bash"), step("llm_map", 12), step("bash"), step("llm_query", 1), step("llm_map", 0)]
        self.assertEqual(llm_rounds(steps), 4)  # planner, the map (its 12 calls run in parallel), the query, finalizer
        self.assertEqual(llm_rounds(steps, finalizer=False), 3)
        self.assertEqual(llm_rounds([step("bash")]), 2)
        self.assertEqual(llm_rounds([], planner=3), 4)


class _Slow:
    """Answers after a pause, counting the requests that reach it."""

    def __init__(self, temperature=0.0, fail_first=False):
        self.model, self.temperature, self.fail_first = "slow", temperature, fail_first
        self.calls = 0
        self._lock = threading.Lock()

    def complete(self, messages, tools=None, *, max_tokens=None):
        with self._lock:
            self.calls += 1
            fail = self.fail_first and self.calls == 1
        time.sleep(0.05)
        if fail:
            raise RuntimeError("endpoint down")
        return ChatResponse(content=f"answer to {messages[-1]['content']}", prompt_tokens=100, completion_tokens=5)


class Cache(unittest.TestCase):
    def test_hits_cost_no_tokens(self):
        cache, client = ChatCache(), _Slow()
        first, second = CachedChat(client, cache), CachedChat(client, cache)
        messages = [{"role": "user", "content": "q"}]
        a = first.complete(messages, max_tokens=10)
        b = second.complete(messages, max_tokens=10)
        second.complete(messages, max_tokens=20)  # another key
        self.assertEqual((a.content, a.prompt_tokens), ("answer to q", 100))
        self.assertEqual((b.content, b.prompt_tokens, b.completion_tokens), ("answer to q", 0, 0))
        self.assertEqual((first.counts["miss"], second.counts["hit"], second.counts["miss"]), (1, 1, 1))
        self.assertEqual((client.calls, len(cache)), (2, 2))

    def test_identical_requests_in_flight_are_sent_once(self):
        cache, client = ChatCache(), _Slow()
        wrappers = [CachedChat(client, cache) for _ in range(6)]
        start = threading.Barrier(6)

        def ask(wrapper):
            start.wait()
            return wrapper.complete([{"role": "user", "content": "same"}]).content

        with ThreadPoolExecutor(6) as pool:
            answers = list(pool.map(ask, wrappers))
        self.assertEqual(set(answers), {"answer to same"})
        self.assertEqual(client.calls, 1)
        self.assertEqual(sum(w.counts["miss"] for w in wrappers), 1)
        self.assertEqual(sum(w.counts["joined"] + w.counts["hit"] for w in wrappers), 5)

    def test_failures_are_not_kept(self):
        cache, client = ChatCache(), _Slow(fail_first=True)
        wrapper = CachedChat(client, cache)
        with self.assertRaises(RuntimeError):
            wrapper.complete([{"role": "user", "content": "q"}])
        self.assertEqual(wrapper.complete([{"role": "user", "content": "q"}]).content, "answer to q")
        self.assertEqual((wrapper.counts["error"], wrapper.counts["miss"]), (1, 1))

    def test_only_at_temperature_zero(self):
        for temperature in (0.7, None):
            with self.assertRaises(ValueError):
                CachedChat(_Slow(temperature=temperature), ChatCache())
            with self.assertRaises(ValueError):
                PlanEnv(_Slow(temperature=temperature))
        CachedChat(_Slow(temperature=0.7))  # no cache: just counting
        PlanEnv(_Slow(temperature=0.7), config=EnvConfig(cache=False))


class Environment(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.items = synthetic_items(n_docs=1, n_records=120, seed=3)  # two questions about one document

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.env = PlanEnv(HeuristicChat(), config=EnvConfig(workspace_dir=self.tmp.name))

    def tearDown(self):
        self.assertEqual(list(Path(self.tmp.name).iterdir()), [])  # every workspace was removed
        self.tmp.cleanup()

    def test_a_correct_plan_scores_one(self):
        out = self.env.evaluate(self.items[0], 3, reply(standard_steps(), prose="<think>3 chunks of 40</think>"))
        self.assertEqual((out.status, out.reward, out.score), ("ok", 1.0, 1.0), out.log)
        self.assertEqual((out.sub_calls, out.sub_calls_physical, out.cache_hits), (3, 3, 0))
        self.assertEqual(out.llm_rounds, 3)  # planner, one llm_map, finalizer
        self.assertEqual(out.plan_stats, {"steps": 3, "bash": 2, "llm_query": 0, "llm_map": 1, "uses_sub_model": True})
        self.assertEqual([s["calls"] for s in out.steps], [0, 3, 0])
        self.assertEqual(set(out.usage), {"sub", "finalizer"})
        record = out.record()
        self.assertNotIn("log", record)
        json.dumps(record)
        self.assertIn("## Step 3. bash: cat labels/*", out.record(keep_log=True)["log"])

    def test_bad_replies_score_zero(self):
        cases = {
            "no_json": "Split the records into chunks, then count the labels.",
            "invalid_plan": reply([{"type": "llm_map", "input": "chunks/*", "output": "labels"}]),
            "budget_exceeded": reply(standard_steps()),
        }
        for status, text in cases.items():
            out = self.env.evaluate(self.items[0], 2, text)
            self.assertEqual((out.status, out.reward, out.answer), (status, 0.0, None))
            self.assertNotIn("finalizer", out.usage)
            if status == "budget_exceeded":
                self.assertEqual(out.sub_calls, 0)  # the llm_map was stopped before its 3 calls
                self.assertEqual([s["error"] for s in out.steps], [None, "BudgetExceeded"])
                self.assertEqual(out.llm_rounds, 1)
            else:
                self.assertTrue(out.problems)
                self.assertEqual((out.llm_rounds, out.steps), (1, []))

    def test_a_failing_step_still_gets_scored(self):
        steps = [{"type": "llm_query", "input": "nothing.txt", "question": "q", "output": "x.txt"}, *standard_steps()]
        out = self.env.evaluate(self.items[1], 3, reply(steps))
        self.assertEqual((out.status, out.reward), ("exec_error", 1.0))
        self.assertEqual(out.steps[0]["error"], "ValueError")

    def test_a_plan_without_the_sub_model_fits_a_zero_budget(self):
        for item in self.items:
            out = self.env.evaluate(item, 0, reply([COUNT_WITH_AWK]))
            self.assertEqual((out.status, out.reward, out.sub_calls), ("ok", 1.0, 0), out.log)
            self.assertEqual(out.llm_rounds, 2)

    def test_repeated_rollouts_share_sub_model_answers(self):
        text = reply(standard_steps())
        first = self.env.evaluate(self.items[0], 3, text)
        again = self.env.evaluate(self.items[0], 3, text)
        other = self.env.evaluate(self.items[1], 3, text)  # same document and chunks, another question
        self.assertEqual((first.sub_calls_physical, first.cache_hits), (3, 0))
        self.assertEqual((again.sub_calls, again.sub_calls_physical, again.cache_hits), (3, 0, 4))
        self.assertEqual(again.usage["sub"]["prompt_tokens"], 0)
        self.assertEqual((other.sub_calls_physical, other.cache_hits, other.reward), (0, 3, 1.0))
        self.assertEqual(first.reward, again.reward)

    def test_parallel_group(self):
        text = reply(standard_steps())
        with ThreadPoolExecutor(8) as pool:
            outs = list(pool.map(lambda _: self.env.evaluate(self.items[0], 4, text), range(8)))
        self.assertTrue(all(o.status == "ok" and o.reward == 1.0 for o in outs))
        self.assertEqual(sum(o.sub_calls_physical for o in outs), 3)
        self.assertEqual(sum(o.sub_calls for o in outs), 24)

    def test_endpoint_failures_are_marked(self):
        env = PlanEnv(_Broken(), finalizer=HeuristicChat(), config=EnvConfig(workspace_dir=self.tmp.name))
        out = env.evaluate(self.items[0], 3, reply(standard_steps()))
        self.assertEqual((out.status, out.reward), ("error", 0.0))
        self.assertIn("3 model call(s) failed", out.error)

    def test_rollout_calls_the_planner(self):
        planner = ScriptedChat([text_response(reply(standard_steps()))])
        out = self.env.rollout(self.items[0], 5, planner)
        self.assertEqual((out.status, out.reward), ("ok", 1.0))
        self.assertEqual(set(out.usage), {"planner", "sub", "finalizer"})
        system, user = (m["content"] for m in planner.seen[0])
        self.assertEqual(system, self.env.system)
        self.assertTrue(user.startswith("Summary of context.txt:\ncontext.txt: "))
        self.assertTrue(user.endswith("Budget: at most 5 sub-model calls."))
        self.assertLess(user.index("Summary"), user.index("Question: "))
        self.assertEqual(self.env.messages(self.items[0], 9)[0], self.env.messages(self.items[1], 2)[0])
        broken = self.env.rollout(self.items[0], 5, _Broken())
        self.assertEqual((broken.status, broken.reward), ("error", 0.0))

    def test_budget_must_be_a_count(self):
        for budget in (-1, 2.5):
            with self.assertRaises(ValueError):
                self.env.evaluate(self.items[0], budget, reply([BASH]))


class _Broken:
    model = "broken"

    def complete(self, *args, **kwargs):
        raise RuntimeError("no service")


if __name__ == "__main__":
    unittest.main()
