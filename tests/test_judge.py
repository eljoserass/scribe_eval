"""Check that the judge refuses answers to prompts the server may have cut.

Measured on the local Ollama with medgemma:27b, a prompt of N words read as at least
N + 9 tokens, in English, Spanish, Arabic, digits, and repeated short words.
"""

import json
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from scribe_eval.config import load_experiment
from scribe_eval.judge import Judge, JudgeConfig


class _Server(BaseHTTPRequestHandler):
    """Answer every request with the class's payload, like a chat server."""

    payload: dict = {}

    def log_message(self, *args) -> None:
        """Stay quiet."""

    def do_POST(self) -> None:
        """Reply with the payload."""
        self.rfile.read(int(self.headers["Content-Length"]))
        body = json.dumps(self.payload).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


class JudgeContextTests(unittest.TestCase):
    def setUp(self):
        """Serve canned answers on a free local port."""
        self.server = HTTPServer(("127.0.0.1", 0), _Server)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server.server_port}/v1"
        self.directory = tempfile.TemporaryDirectory()
        self.asked = 0

    def tearDown(self):
        """Stop the server."""
        self.server.shutdown()
        self.server.server_close()
        self.directory.cleanup()

    def ask(
        self, usage: dict | None, context_tokens: int | None, prompt: str = "q"
    ) -> dict:
        """Ask once, with the server reporting the given usage."""
        payload = {"choices": [{"message": {"content": '{"ok": true}'}}]}
        if usage is not None:
            payload["usage"] = usage
        _Server.payload = payload
        config = JudgeConfig(self.url, "m", context_tokens=context_tokens)
        self.asked += 1
        return Judge(config, self.cache(self.asked)).ask(prompt, {})

    def cache(self, number: int) -> Path:
        """Give each question its own cache, so none is answered from another."""
        return Path(self.directory.name) / f"cache-{number}.jsonl"

    def test_a_prompt_that_filled_the_context_fails_and_is_not_cached(self):
        with self.assertRaisesRegex(ValueError, "4096 of the judge's 4096"):
            self.ask({"prompt_tokens": 4096}, 4096)
        self.assertFalse(self.cache(1).exists())

    def test_shorter_prompts_pass_and_no_limit_means_no_check(self):
        self.assertEqual(self.ask({"prompt_tokens": 4095}, 4096), {"ok": True})
        self.assertEqual(self.ask(None, None), {"ok": True})

    def test_fewer_tokens_than_words_means_the_prompt_was_cut(self):
        prompt = "Patient denies chest pain. " * 2000
        with self.assertRaisesRegex(ValueError, "4096 tokens of a 8000-word"):
            self.ask({"prompt_tokens": 4096}, None, prompt)
        self.assertEqual(self.ask({"prompt_tokens": 8009}, None, prompt), {"ok": True})

    def test_a_limit_without_a_reported_length_fails(self):
        with self.assertRaisesRegex(ValueError, "no prompt length"):
            self.ask(None, 4096)

    def test_experiments_can_set_the_context(self):
        text = """
        name = "e"
        [pipeline]
        type = "x"
        [judge]
        base_url = "http://127.0.0.1:11435/v1"
        model = "medgemma:27b"
        context_tokens = 4096
        [[datasets]]
        name = "d"
        split = "all"
        input = "audio"
        metrics = []
        """
        path = Path(self.directory.name) / "e.toml"
        path.write_text(text, encoding="utf-8")
        self.assertEqual(load_experiment(path).judge.context_tokens, 4096)
