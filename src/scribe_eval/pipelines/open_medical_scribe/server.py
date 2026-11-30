"""Open Medical Scribe's Node server, as the pipeline starts, calls, and stops it."""

import json
import secrets
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import IO

# Shared with the Berta pipeline until both use a common module.
from ..berta.processes import _free_port, _log_tail, _stop


class ScribeRequestError(RuntimeError):
    """Open Medical Scribe answered a request with an error, or not at all."""


class ScribeServer:
    """One Open Medical Scribe server process, owned until `close`.

    It runs the checkout's `src/index.js` with Node, in a working directory the
    pipeline owns, so the server reads no `.env` file and writes no state into the
    checkout. Its output goes to `log_path`. The server listens on a free port on
    every interface, which Open Medical Scribe doesn't let callers change, so each
    start makes a new bearer token: requests without it are refused.
    """

    def __init__(
        self,
        command: list[str],
        *,
        directory: Path,
        environment: dict[str, str],
        log_path: Path,
        startup_timeout_seconds: float = 60.0,
    ) -> None:
        """Keep the command without starting anything.

        Args:
            command: Node and the server script.
            directory: The working directory, where relative state files land.
            environment: The complete environment except `PORT` and
                `API_BEARER_TOKEN`, which `start` adds.
            log_path: Where the server's output goes; overwritten on start.
            startup_timeout_seconds: How long to wait for `/health` to answer.
        """
        self.command = command
        self.directory = directory
        self.environment = environment
        self.log_path = log_path
        self.startup_timeout_seconds = startup_timeout_seconds
        self.process: subprocess.Popen | None = None
        self.url = ""
        self._token = ""
        self._log: IO[str] | None = None

    def start(self) -> None:
        """Start the server and wait until it answers.

        Raises:
            RuntimeError: If the server exits or doesn't answer in time. The process
                is stopped before raising.
        """
        port = _free_port()
        self.url = f"http://127.0.0.1:{port}"
        self._token = secrets.token_hex(16)
        environment = self.environment | {
            "PORT": str(port),
            "API_BEARER_TOKEN": self._token,
        }
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log = self.log_path.open("w", encoding="utf-8")
        try:
            self.process = subprocess.Popen(
                self.command,
                cwd=self.directory,
                env=environment,
                stdin=subprocess.DEVNULL,
                stdout=self._log,
                stderr=subprocess.STDOUT,
            )
            self._wait_until_ready()
        except BaseException:
            self.close()
            raise

    def _wait_until_ready(self) -> None:
        """Poll `/health` until the server answers.

        Raises:
            RuntimeError: If the process exits or the timeout passes.
        """
        deadline = time.monotonic() + self.startup_timeout_seconds
        while time.monotonic() < deadline:
            if self.process.poll() is not None:
                raise RuntimeError(
                    "Open Medical Scribe exited during startup:\n"
                    f"{_log_tail(self.log_path)}"
                )
            try:
                if self.get("/health", timeout_seconds=1).get("ok"):
                    return
            except ScribeRequestError:
                pass
            time.sleep(0.2)
        raise RuntimeError(
            f"Open Medical Scribe wasn't ready in time. See {self.log_path}"
        )

    def get(self, path: str, *, timeout_seconds: float = 10.0) -> dict:
        """Read a JSON route with the server's token.

        Raises:
            ScribeRequestError: If the server refuses, fails, or doesn't answer.
        """
        return self._call(path, None, timeout_seconds)

    def post(self, path: str, body: dict, *, timeout_seconds: float) -> dict:
        """Send a JSON body to a route with the server's token.

        Args:
            path: The route, such as `/v1/encounters/scribe`.
            body: The request, serialized as JSON.
            timeout_seconds: How long to wait for the answer.

        Raises:
            ScribeRequestError: If the server refuses, fails, or doesn't answer.
        """
        return self._call(path, json.dumps(body).encode("utf-8"), timeout_seconds)

    def _call(self, path: str, data: bytes | None, timeout_seconds: float) -> dict:
        """Send one request, POST when it has a body, and decode the JSON answer.

        Raises:
            ScribeRequestError: If the answer is an HTTP error, isn't JSON, or never
                arrives. An error answer's message is kept.
        """
        request = urllib.request.Request(
            self.url + path,
            data=data,
            headers={
                "Authorization": f"Bearer {self._token}",
                "Content-Type": "application/json",
            },
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout_seconds) as response:
                return json.load(response)
        except urllib.error.HTTPError as error:
            raise ScribeRequestError(
                f"{path} answered {error.code}: {_error_message(error)}"
            ) from error
        except (OSError, ValueError) as error:
            raise ScribeRequestError(f"{path} failed: {error}") from error

    def running(self) -> bool:
        """Tell whether the process is alive."""
        return self.process is not None and self.process.poll() is None

    def close(self) -> None:
        """Stop the process and close its log. Safe to call more than once."""
        try:
            _stop(self.process)
        finally:
            if self._log is not None:
                self._log.close()
                self._log = None


def _error_message(error: urllib.error.HTTPError) -> str:
    """Read the `error` field Open Medical Scribe puts in failed answers."""
    try:
        body = error.read().decode("utf-8", errors="replace")
    except OSError:
        return error.reason
    try:
        return str(json.loads(body).get("error", body))
    except (ValueError, AttributeError):
        return body
