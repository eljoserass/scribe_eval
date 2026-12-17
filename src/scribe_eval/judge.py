"""Ask a language model for structured answers, and remember them.

Any OpenAI-compatible server works. Answers are cached in the run, so rescoring costs
nothing and a run can be scored again after an interruption.
"""

import hashlib
import json
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol
from urllib.parse import urlparse

from .storage import append_jsonl, read_jsonl

_LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}
_TIMEOUT_SECONDS = 900


class Asker(Protocol):
    """Answer a prompt with JSON matching a schema."""

    def ask(self, prompt: str, schema: dict) -> dict:
        """Return the parsed answer.

        Raises:
            ValueError: If there is no valid answer. A judge that failed must never
                read as a judgement.
        """
        ...


@dataclass(frozen=True)
class JudgeConfig:
    """Where the judge runs. Clinical text only leaves the machine if allowed.

    Attributes:
        context_tokens: The server's context window. Ollama cuts a prompt that
            doesn't fit without any error, so an answer whose prompt reached it
            fails instead of counting. Experiments must set it; None checks nothing.
    """

    base_url: str
    model: str
    allow_remote: bool = False
    options: dict[str, object] = field(default_factory=dict)
    context_tokens: int | None = None

    def __post_init__(self) -> None:
        """Refuse to send text to another machine by accident."""
        host = urlparse(self.base_url).hostname
        if host not in _LOCAL_HOSTS and not self.allow_remote:
            raise ValueError(
                f"Judge at {host} is not local, and prompts contain clinical text. "
                "Set allow_remote = true if that is acceptable."
            )


class Judge:
    """A model behind an HTTP endpoint, with answers cached on disk."""

    def __init__(self, config: JudgeConfig, cache_path: Path) -> None:
        """Keep the settings. The cache is read on first use."""
        self.config = config
        self.cache_path = cache_path
        self._answers: dict[str, dict] | None = None

    def _cached(self) -> dict[str, dict]:
        """Load earlier answers once."""
        if self._answers is None:
            rows = read_jsonl(self.cache_path)
            self._answers = {row["key"]: row["answer"] for row in rows}
        return self._answers

    def _key(self, prompt: str, schema: dict) -> str:
        """Identify a question, including who is asked and how much it can read."""
        config = self.config
        data = [config.model, config.options, config.context_tokens, prompt, schema]
        text = json.dumps(data, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    def _check_context(self, payload: dict) -> None:
        """Refuse an answer to a prompt the server may have cut to fit its context.

        A server that cuts a prompt reads exactly as many tokens as its context
        holds, so a prompt that reached `context_tokens` fails. Without that setting
        nothing is checked.

        Raises:
            ValueError: If the prompt reached `context_tokens`, or the server didn't
                say how long it was.
        """
        limit = self.config.context_tokens
        if limit is None:
            return
        usage = payload.get("usage") or {}
        used = usage.get("prompt_tokens")
        if not isinstance(used, int):
            raise ValueError("The judge reported no prompt length to check.")
        if used >= limit:
            raise ValueError(
                f"The prompt took {used} of the judge's {limit} context tokens, so "
                "the server may have cut it. Give the judge a larger context."
            )

    def _request(self, prompt: str, schema: dict) -> dict:
        """Call the model, asking the server to enforce the schema."""
        body = {
            "model": self.config.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0,
            "seed": 42,
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "answer", "schema": schema},
            },
            **self.config.options,
        }
        request = urllib.request.Request(
            self.config.base_url.rstrip("/") + "/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(request, timeout=_TIMEOUT_SECONDS) as response:
                payload = json.load(response)
            content = payload["choices"][0]["message"]["content"]
            answer = json.loads(content)
            self._check_context(payload)
        except (
            OSError,
            KeyError,
            IndexError,
            TypeError,
            AttributeError,
            json.JSONDecodeError,
        ) as error:
            raise ValueError(f"The judge gave no valid answer: {error}") from error
        return answer

    def ask(self, prompt: str, schema: dict) -> dict:
        """Answer from the cache, or ask the model and remember a valid result.

        Raises:
            ValueError: If the model fails or its answer breaks the schema. Such an
                answer isn't cached, so asking again can succeed.
        """
        key = self._key(prompt, schema)
        answers = self._cached()
        if key not in answers:
            answer = self._request(prompt, schema)
            check_answer(answer, schema)
            answers[key] = answer
            append_jsonl(self.cache_path, {"key": key, "answer": answer})
        return answers[key]


def check_answer(answer: object, schema: dict) -> None:
    """Check the parts of a JSON schema judges here use: required keys and enums.

    Servers are asked to enforce the schema, but not all do.

    Raises:
        ValueError: If a required key is missing or a value isn't in its enum.
    """
    if not isinstance(answer, dict):
        raise ValueError(f"The judge's answer isn't an object: {answer!r}")
    missing = [key for key in schema.get("required", ()) if key not in answer]
    if missing:
        raise ValueError(f"The judge's answer lacks {missing}: {answer!r}")
    for key, rules in schema.get("properties", {}).items():
        allowed = rules.get("enum")
        if key not in answer or allowed is None:
            continue
        value = answer[key]
        # True == 1 in Python, so a boolean must not pass for an integer label.
        if isinstance(value, bool) or value not in allowed:
            raise ValueError(f"The judge's {key} is {value!r}, not one of {allowed}.")
