"""Check that the judge refuses cut prompts and bad answers, and never caches them."""

import json
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from scribe_eval.config import load_experiment
from scribe_eval.judge import Judge, JudgeConfig

SCHEMA = {
    "type": "object",
    "properties": {"label": {"type": "string", "enum": ["yes", "no"]}},
    "required": ["label"],
}


class _Server(BaseHTTPRequestHandler):
    """Answer every request with the class's payload, like a chat server."""

    payload: object = {}
    requests = 0

    def log_message(self, *args) -> None:
        """Stay quiet."""

    def do_POST(self) -> None:
        """Reply with the payload, counting requests."""
        self.rfile.read(int(self.headers["Content-Length"]))
        type(self).requests += 1
        body = json.dumps(self.payload).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def payload(content: object = '{"label": "yes"}', usage: object = None) -> dict:
    """A chat completion with the given content and usage."""
    reply = {"choices": [{"message": {"content": content}}]}
    if usage is not None:
        reply["usage"] = usage
    return reply


class JudgeTests(unittest.TestCase):
    def setUp(self):
        """Serve canned answers on a free local port."""
        self.server = HTTPServer(("127.0.0.1", 0), _Server)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server.server_port}/v1"
        self.directory = tempfile.TemporaryDirectory()
        self.cache = Path(self.directory.name) / "cache.jsonl"
        _Server.requests = 0

    def tearDown(self):
        """Stop the server."""
        self.server.shutdown()
        self.server.server_close()
        self.directory.cleanup()

    def ask(self, reply: object, context_tokens: int | None = 4096) -> dict:
        """Ask once, sharing the test's cache, with the server sending `reply`."""
        _Server.payload = reply
        config = JudgeConfig(self.url, "m", context_tokens=context_tokens)
        return Judge(config, self.cache).ask("q", SCHEMA)

    def test_a_prompt_that_filled_the_context_fails_and_is_not_cached(self):
        with self.assertRaisesRegex(ValueError, "4096 of the judge's 4096"):
            self.ask(payload(usage={"prompt_tokens": 4096}))
        self.assertFalse(self.cache.exists())

    def test_shorter_prompts_pass_and_no_limit_means_no_check(self):
        self.assertEqual(
            self.ask(payload(usage={"prompt_tokens": 4095})), {"label": "yes"}
        )
        self.assertEqual(self.ask(payload(), context_tokens=None), {"label": "yes"})

    def test_missing_or_null_fields_fail_cleanly(self):
        replies = (
            payload(),
            payload(usage={"prompt_tokens": None}),
            {"choices": [{"message": {"content": '{"label": "yes"}'}}], "usage": None},
            payload(content=None, usage={"prompt_tokens": 10}),
            {"choices": None, "usage": {"prompt_tokens": 10}},
            {"error": {"message": "context length exceeded"}},
            ["not", "an", "object"],
        )
        for reply in replies:
            with self.subTest(reply=reply), self.assertRaises(ValueError):
                self.ask(reply)
        self.assertFalse(self.cache.exists())

    def test_an_answer_that_breaks_the_schema_is_not_cached(self):
        for content in ('{"other": "yes"}', '{"label": "maybe"}', '{"label": true}'):
            with self.subTest(content=content), self.assertRaises(ValueError):
                self.ask(payload(content, {"prompt_tokens": 10}))
        healthy = payload(usage={"prompt_tokens": 10})
        self.assertEqual(self.ask(healthy), {"label": "yes"})
        self.assertEqual(_Server.requests, 4)

    def test_the_context_is_part_of_the_question(self):
        reply = payload(usage={"prompt_tokens": 10})
        self.ask(reply, context_tokens=4096)
        self.ask(reply, context_tokens=4096)
        self.ask(reply, context_tokens=32768)
        self.assertEqual(_Server.requests, 2)

    def experiment(self, judge_table: str) -> Path:
        """Write an experiment with the given [judge] table."""
        text = f"""
        name = "e"
        [pipeline]
        type = "x"
        [judge]
        {judge_table}
        [[datasets]]
        name = "d"
        split = "all"
        input = "audio"
        metrics = []
        """
        path = Path(self.directory.name) / "e.toml"
        path.write_text(text, encoding="utf-8")
        return path

    def test_experiments_must_set_the_context(self):
        table = 'base_url = "http://127.0.0.1:11435/v1"\nmodel = "medgemma:27b"'
        with self.assertRaisesRegex(ValueError, "context_tokens"):
            load_experiment(self.experiment(table))
        path = self.experiment(table + "\ncontext_tokens = 4096")
        self.assertEqual(load_experiment(path).judge.context_tokens, 4096)
