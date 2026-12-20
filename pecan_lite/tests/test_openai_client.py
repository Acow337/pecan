"""OpenAIChat against a fake OpenAI-compatible server on 127.0.0.1: checks what is sent and what is parsed."""
import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from pecan_lite.agent import run_agent
from pecan_lite.llm import OpenAIChat, UsageMeter
from pecan_lite.tools import BASH, FINISH


def completion(message, usage=None, finish_reason="stop"):
    return {
        "id": "x", "object": "chat.completion", "created": 0, "model": "fake",
        "choices": [{"index": 0, "message": message, "finish_reason": finish_reason}],
        "usage": usage or {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
    }


class FakeServer:
    """Answers each POST with the next canned response and keeps the request bodies."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.requests = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                outer.requests.append({"path": self.path, "auth": self.headers.get("Authorization"), "body": body})
                data = json.dumps(outer.responses.pop(0)).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *args):
                pass

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}/v1"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


class OpenAIChatTest(unittest.TestCase):
    def client(self, server, **kw):
        return OpenAIChat("fake-model", base_url=server.url, api_key="test-key", max_retries=0, timeout=10, **kw)

    def test_native_tool_calls_round_trip(self):
        server = FakeServer([
            completion(
                {"role": "assistant", "content": None, "reasoning_content": "think first",
                 "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "bash", "arguments": "{\"command\": \"wc -c context.txt\"}"}}]},
                usage={"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120, "prompt_cache_hit_tokens": 64},
                finish_reason="tool_calls",
            ),
            completion({"role": "assistant", "content": None,
                        "tool_calls": [{"id": "call_2", "type": "function", "function": {"name": "finish", "arguments": "{\"answer\": \"Answer: 3\"}"}}]}),
        ])
        try:
            meter = UsageMeter()
            res = run_agent(
                self.client(server, extra_body={"enable_thinking": False}), meter, "executor", "sys", "Question: q",
                [BASH, FINISH], {"bash": lambda a: "  42 context.txt"}, "finish",
            )
        finally:
            server.close()
        self.assertEqual((res.stop_reason, res.final), ("finished", {"answer": "Answer: 3"}))
        first, second = (r["body"] for r in server.requests)
        self.assertEqual(server.requests[0]["path"], "/v1/chat/completions")
        self.assertEqual(server.requests[0]["auth"], "Bearer test-key")
        self.assertEqual(first["model"], "fake-model")
        self.assertEqual(first["enable_thinking"], False)  # extra_body is merged into the request
        self.assertEqual([t["function"]["name"] for t in first["tools"]], ["bash", "finish"])
        assistant, tool = second["messages"][2], second["messages"][3]
        self.assertEqual(assistant["tool_calls"][0]["id"], "call_1")
        self.assertEqual(assistant["reasoning_content"], "think first")
        self.assertEqual(tool, {"role": "tool", "tool_call_id": "call_1", "content": "  42 context.txt"})
        self.assertEqual(meter.as_dict()["executor"], {"calls": 2, "prompt_tokens": 110, "completion_tokens": 25, "cached_tokens": 64})

    def test_text_tool_calls_and_dropping_reasoning(self):
        text = "<function=finish>\n<parameter=answer>\nLabel: spam\n</parameter>\n</function>"
        server = FakeServer([completion({"role": "assistant", "content": text, "reasoning_content": "hidden"},
                                        usage={"prompt_tokens": 9, "completion_tokens": 3, "total_tokens": 12,
                                               "prompt_tokens_details": {"cached_tokens": 4}})])
        try:
            resp = self.client(server, keep_reasoning=False).complete([{"role": "user", "content": "q"}], [FINISH], max_tokens=50)
        finally:
            server.close()
        self.assertEqual(server.requests[0]["body"]["max_tokens"], 50)
        self.assertEqual([(c.name, c.arguments, c.native) for c in resp.tool_calls], [("finish", {"answer": "Label: spam"}, False)])
        self.assertNotIn("reasoning_content", resp.message)
        self.assertEqual(resp.cached_tokens, 4)

    def test_plain_completion(self):
        server = FakeServer([completion({"role": "assistant", "content": "Answer: 7"})])
        try:
            resp = self.client(server).complete([{"role": "user", "content": "q"}])
        finally:
            server.close()
        self.assertNotIn("tools", server.requests[0]["body"])
        self.assertEqual((resp.content, resp.tool_calls, resp.prompt_tokens), ("Answer: 7", [], 10))


if __name__ == "__main__":
    unittest.main()
