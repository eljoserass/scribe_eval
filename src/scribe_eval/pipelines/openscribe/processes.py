"""The OpenScribe processes this pipeline starts, owns, and stops.

OpenScribe's Whisper server and the Node bridge are specific to OpenScribe. The
note model's llama-server is the one the Berta pipeline also runs, so that class
comes from there. Every process writes its output to a log file, never to a pipe
nobody reads, so none can block on a full buffer.
"""

import json
import socket
import subprocess
import time
import urllib.request
from pathlib import Path
from typing import IO

_STOP_SECONDS = 10.0
_KILL_SECONDS = 5.0
_LOG_TAIL_CHARACTERS = 2000


def _free_port() -> int:
    """Pick a free loopback TCP port for a server this pipeline owns."""
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        return listener.getsockname()[1]


def _log_tail(path: Path) -> str:
    """Read the end of a process log, for an error message."""
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""
    return text[-_LOG_TAIL_CHARACTERS:]


def _stop(process: subprocess.Popen | None) -> None:
    """Terminate a process if it still runs, killing it if it won't stop."""
    if process is None or process.poll() is not None:
        return
    process.terminate()
    try:
        process.wait(timeout=_STOP_SECONDS)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=_KILL_SECONDS)


class WhisperServer:
    """OpenScribe's Whisper server, `scripts/whisper_server.py`, owned until `close`.

    It listens on a free loopback port. The server binds its port at once and loads
    the model on a thread, answering `/health` with 503 until the model is ready.
    """

    def __init__(
        self,
        command: list[str],
        *,
        directory: Path,
        environment: dict[str, str],
        log_path: Path,
        startup_timeout_seconds: float = 300.0,
    ) -> None:
        """Keep the command without starting anything.

        Args:
            command: OpenScribe's backend Python, the server script, and its
                options, without `--host` or `--port`.
            directory: OpenScribe's checkout, where its `pnpm whisper:server` runs.
            environment: The complete environment for the server.
            log_path: Where the server's output goes; overwritten on start.
            startup_timeout_seconds: How long to wait for the model to load.
        """
        self.command = command
        self.directory = directory
        self.environment = environment
        self.log_path = log_path
        self.startup_timeout_seconds = startup_timeout_seconds
        self.process: subprocess.Popen | None = None
        self.url = ""
        self._log: IO[str] | None = None

    @property
    def transcriptions_url(self) -> str:
        """The OpenAI-style endpoint OpenScribe's `whisper_local` provider calls."""
        return f"{self.url}/v1/audio/transcriptions"

    def start(self) -> None:
        """Start the server and wait until its model is loaded.

        Raises:
            RuntimeError: If the server exits, reports a failed load, or doesn't
                get ready in time. The process is stopped before raising.
        """
        port = _free_port()
        self.url = f"http://127.0.0.1:{port}"
        command = [*self.command, "--host", "127.0.0.1", "--port", str(port)]
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log = self.log_path.open("w", encoding="utf-8")
        try:
            self.process = subprocess.Popen(
                command,
                cwd=self.directory,
                env=self.environment,
                stdin=subprocess.DEVNULL,
                stdout=self._log,
                stderr=subprocess.STDOUT,
            )
            self._wait_until_ready()
        except BaseException:
            self.close()
            raise

    def _wait_until_ready(self) -> None:
        """Poll `/health` until the model is loaded.

        Raises:
            RuntimeError: If the process exits, the load fails, or the timeout
                passes.
        """
        deadline = time.monotonic() + self.startup_timeout_seconds
        while time.monotonic() < deadline:
            if self.process.poll() is not None:
                raise RuntimeError(
                    "OpenScribe's Whisper server exited during startup:\n"
                    f"{_log_tail(self.log_path)}"
                )
            stage = self._stage()
            if stage == "ready":
                return
            if stage == "failed":
                raise RuntimeError(
                    "OpenScribe's Whisper server failed to load its model:\n"
                    f"{_log_tail(self.log_path)}"
                )
            time.sleep(0.2)
        raise RuntimeError(
            f"OpenScribe's Whisper server wasn't ready in time. See {self.log_path}"
        )

    def _stage(self) -> str | None:
        """Read the server's load stage from `/status`, or None if it can't answer."""
        try:
            with urllib.request.urlopen(f"{self.url}/status", timeout=1) as response:
                return json.load(response).get("stage")
        except (OSError, ValueError):
            return None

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


class BridgeExited(RuntimeError):
    """The Node bridge stopped answering because its process ended."""


class NodeBridge:
    """The Node process that runs OpenScribe's own TypeScript, owned until `close`.

    It speaks one JSON object per line over stdin and stdout; its stderr goes to
    `log_path`. Requests are sequential, so at most one reply is ever pending.
    """

    def __init__(
        self,
        command: list[str],
        *,
        directory: Path,
        environment: dict[str, str],
        log_path: Path,
    ) -> None:
        """Keep the command without starting anything.

        Args:
            command: Node, the bridge script, and OpenScribe's build directory.
            directory: The working directory, OpenScribe's checkout.
            environment: The complete environment, including OpenScribe's settings.
            log_path: Where the bridge's stderr goes; overwritten on start.
        """
        self.command = command
        self.directory = directory
        self.environment = environment
        self.log_path = log_path
        self.process: subprocess.Popen | None = None
        self._log: IO[str] | None = None

    def start(self) -> dict[str, object]:
        """Start the bridge and wait while it loads OpenScribe's modules.

        Returns:
            The bridge's ready message: load time, versions, and resolved providers.

        Raises:
            RuntimeError: If OpenScribe fails to load or its configuration isn't
                local. The process is stopped first.
        """
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log = self.log_path.open("w", encoding="utf-8")
        try:
            self.process = subprocess.Popen(
                self.command,
                cwd=self.directory,
                env=self.environment,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=self._log,
                text=True,
                encoding="utf-8",
                bufsize=1,
            )
            message = self._receive()
            if message.get("status") != "ready":
                raise RuntimeError(f"OpenScribe failed to load: {message.get('error')}")
            return message
        except BridgeExited as error:
            self.close()
            raise RuntimeError(f"{error}\n{_log_tail(self.log_path)}") from error
        except BaseException:
            self.close()
            raise

    def request(self, message: dict[str, object]) -> dict[str, object]:
        """Send one request and wait for its reply.

        Raises:
            BridgeExited: If the process ends before replying.
        """
        try:
            self.process.stdin.write(json.dumps(message) + "\n")
            self.process.stdin.flush()
        except (BrokenPipeError, OSError) as error:
            raise BridgeExited(self._exit_message()) from error
        return self._receive()

    def _receive(self) -> dict[str, object]:
        """Read one reply line.

        Raises:
            BridgeExited: If stdout closes first.
        """
        line = self.process.stdout.readline()
        if not line:
            try:
                self.process.wait(timeout=_STOP_SECONDS)
            except subprocess.TimeoutExpired:
                pass
            raise BridgeExited(self._exit_message())
        return json.loads(line)

    def _exit_message(self) -> str:
        """Explain that the bridge ended, pointing to its log."""
        code = self.process.poll()
        return f"OpenScribe's Node bridge exited with code {code}. See {self.log_path}"

    def running(self) -> bool:
        """Tell whether the process is alive."""
        return self.process is not None and self.process.poll() is None

    def close(self) -> None:
        """Let the bridge finish by closing stdin, then make sure it ends.

        Safe to call more than once.
        """
        try:
            if self.process is not None and self.process.stdin is not None:
                try:
                    self.process.stdin.close()
                except OSError:
                    pass
                try:
                    self.process.wait(timeout=_STOP_SECONDS)
                except subprocess.TimeoutExpired:
                    _stop(self.process)
            if self.process is not None and self.process.stdout is not None:
                self.process.stdout.close()
        finally:
            if self._log is not None:
                self._log.close()
                self._log = None
