import json
import unittest

from pecan_lite import prompts as P
from pecan_lite.agent import run_agent
from pecan_lite.llm import ChatResponse, ToolCall, UsageMeter, parse_text_tool_calls
from pecan_lite.mock import ScriptedChat, text_response, tool_response
from pecan_lite.plan import parse_plan, plan_stats, render_plan
from pecan_lite.tools import BASH, FINISH


def run(script, handlers=None, validate=None, **kw):
    client = ScriptedChat(script)
    meter = UsageMeter()
    handlers = handlers if handlers is not None else {"bash": lambda a: f"ran {a['command']}"}
    res = run_agent(client, meter, "executor", "system", "user", [BASH, FINISH], handlers, "finish", validate, **kw)
    return res, client, meter


class AgentLoop(unittest.TestCase):
    def test_tool_then_finish(self):
        res, _, meter = run([tool_response("bash", command="ls"), tool_response("finish", answer="42")])
        self.assertEqual((res.stop_reason, res.final, res.steps), ("finished", {"answer": "42"}, 2))
        tool_msgs = [m for m in res.messages if m["role"] == "tool"]
        self.assertEqual(tool_msgs[0]["content"], "ran ls")
        self.assertEqual(meter.as_dict()["executor"]["calls"], 2)

    def test_nudges_then_gives_up(self):
        res, _, _ = run([text_response("hmm"), tool_response("finish", answer="x")])
        self.assertEqual(res.stop_reason, "finished")
        self.assertIn(P.NUDGE.format(terminal="finish"), [m["content"] for m in res.messages])
        res, _, _ = run([text_response("a"), text_response("b"), text_response("c")], max_nudges=2)
        self.assertEqual((res.stop_reason, res.final), ("no_tool_call", None))

    def test_bad_arguments_unknown_tools_and_handler_errors(self):
        broken = ChatResponse(
            content="",
            tool_calls=[ToolCall("c1", "bash", {}, error="Expecting value")],
            message={"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "bash", "arguments": "{"}}]},
        )

        def fail(_):
            raise ValueError("boom")

        res, _, _ = run(
            [broken, tool_response("nope"), tool_response("bash", command="x"), tool_response("finish", answer="ok")],
            handlers={"bash": fail},
        )
        observations = [m["content"] for m in res.messages if m["role"] == "tool"]
        self.assertTrue(observations[0].startswith("ERROR: the arguments of bash are not valid JSON"))
        self.assertIn("no tool named 'nope'", observations[1])
        self.assertEqual(observations[2], "ERROR: boom")
        self.assertEqual(res.final, {"answer": "ok"})

    def test_terminal_call_can_be_rejected(self):
        validate = lambda a: None if a.get("answer") else "empty answer"  # noqa: E731
        res, _, _ = run([tool_response("finish", answer=""), tool_response("finish", answer="7")], validate=validate)
        self.assertEqual(res.final, {"answer": "7"})
        self.assertIn("ERROR: empty answer", [m["content"] for m in res.messages if m["role"] == "tool"])

    def test_step_limit_and_warning(self):
        res, _, _ = run([tool_response("bash", command="ls") for _ in range(3)], max_steps=3)
        self.assertEqual((res.stop_reason, res.steps, res.final), ("max_steps", 3, None))
        self.assertTrue(any("model turn(s) left" in str(m["content"]) for m in res.messages if m["role"] == "tool"))

    def test_api_error_is_recorded(self):
        def explode(_):
            raise ConnectionError("down")

        res, _, _ = run([explode])
        self.assertTrue(res.stop_reason.startswith("error: ConnectionError"))

    def test_text_tool_calls_get_results_as_a_user_message(self):
        text = "I will look.\n<function=bash>\n<parameter=command>\nls -l\n</parameter>\n</function>"
        calls = parse_text_tool_calls(text)
        self.assertEqual([(c.name, c.arguments, c.native) for c in calls], [("bash", {"command": "ls -l"}, False)])
        json_call = parse_text_tool_calls('<tool_call>{"name": "finish", "arguments": {"answer": "1"}}</tool_call>')
        self.assertEqual((json_call[0].name, json_call[0].arguments), ("finish", {"answer": "1"}))
        textual = ChatResponse(content=text, tool_calls=calls, message={"role": "assistant", "content": text})
        res, _, _ = run([textual, tool_response("finish", answer="done")])
        self.assertEqual(res.messages[3], {"role": "user", "content": "[bash result]\nran ls -l"})


class PlanParsing(unittest.TestCase):
    STEPS = [
        {"type": "bash", "command": "split -l 100 data.txt chunks/c_", "purpose": "chunk"},
        {"type": "llm_map", "input": "chunks/c_*", "question": "Label each line.", "output": "labels"},
        {"type": "llm_query", "input": "summary.txt", "question": "Which is largest?", "output": "answer.txt"},
    ]

    def test_valid_plan(self):
        plan, problems = parse_plan({"notes": " 3 columns ", "steps": self.STEPS})
        self.assertEqual(problems, [])
        self.assertEqual(plan["notes"], "3 columns")
        self.assertEqual(plan_stats(plan), {"steps": 3, "bash": 1, "llm_query": 1, "llm_map": 1, "uses_sub_model": True})
        text = render_plan(plan)
        self.assertIn("1. bash: split -l 100 data.txt chunks/c_\n   purpose: chunk", text)
        self.assertIn("2. llm_map: input_glob=chunks/c_* output_dir=labels\n   question: Label each line.", text)

    def test_steps_may_arrive_as_a_json_string(self):
        plan, problems = parse_plan({"steps": json.dumps(self.STEPS)})
        self.assertEqual((len(plan["steps"]), problems), (3, []))

    def test_problems_are_reported(self):
        self.assertEqual(parse_plan({"steps": []}), (None, ["the plan has no steps"]))
        plan, problems = parse_plan({"steps": [{"type": "python", "code": "x"}, {"type": "llm_query", "input": "a"}, "nope"]})
        self.assertIsNone(plan)
        self.assertEqual(len(problems), 3)
        self.assertIn("step 2 (llm_query) is missing question, output", problems)


if __name__ == "__main__":
    unittest.main()
