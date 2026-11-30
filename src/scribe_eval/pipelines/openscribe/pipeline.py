"""Run OpenScribe behind the `Pipeline` interface.

OpenScribe's transcription client and note generator are TypeScript, and its
Whisper server is a Python script with dependencies of its own. So this pipeline
starts OpenScribe's Whisper server, serves the note model with llama-server, and
runs OpenScribe's compiled packages in a Node bridge that talks to both.
"""

import os
import platform
import shutil
import subprocess
import time
from collections.abc import Iterable, Iterator
from contextlib import ExitStack, contextmanager
from pathlib import Path
from uuid import uuid4

from ...artifacts import (
    Artifact,
    ArtifactKind,
    AudioFile,
    DiarizedTranscript,
    Note,
    Transcript,
)
from ...storage import write_json
from ...telemetry import SampleTelemetry
from ..base import PipelineResult, Timeline
from ..berta.processes import LlamaServer
from ..berta.sampling import ProcessSampler
from .processes import BridgeExited, NodeBridge, WhisperServer
from .telemetry import Devices, read_timeline, sample_telemetry, save_timeline

BRIDGE_SCRIPT = Path(__file__).with_name("bridge.cjs")

# Where OpenScribe's `pnpm build:test` puts its compiled packages, and the module
# the bridge needs most.
_BUILD_DIRECTORY = Path("build") / "tests-dist"
_NOTE_GENERATOR = Path("pipeline") / "note-core" / "src" / "note-generator.js"
_WHISPER_SERVER = Path("scripts") / "whisper_server.py"
_BACKEND_PYTHON = (
    Path("local-only") / "openscribe-backend" / ".venv-backend" / "bin" / "python"
)

# llama-server runs as in Scribnic's `llama_cpp_prism` runtime and English workflow,
# so the note model is served as in the Berta experiments: one slot, 8192 tokens of
# context, six threads, accelerator offload on macOS only, no prompt cache across
# requests, and Bonsai's thinking turned off. OpenScribe sends no sampling settings,
# so the server's defaults apply; the fixed seed, Scribnic's, keeps them repeatable
# across runs on the same build.
_CONTEXT_TOKENS = 8192
_THREADS = 6
_SEED = 42
_SERVER_OPTIONS = (
    "--metrics",
    "--perf",
    "--cache-ram",
    "0",
    "--chat-template-kwargs",
    '{"enable_thinking": false}',
)

# Fixed in OpenScribe's OpenAI-compatible transport for every note request.
_OPENSCRIBE_MAX_TOKENS = 4096

# The visit types of OpenScribe's new-encounter form; `problem_visit` picks SOAP.
_VISIT_TYPES = ("history_physical", "problem_visit", "consult_note")
_NOTE_LENGTHS = ("long", "short")

_PRODUCES: dict[ArtifactKind, set[ArtifactKind]] = {
    "audio": {"transcript", "note"},
    "transcript": {"note"},
    "diarized_transcript": {"note"},
}


def _git_commit(directory: Path) -> str | None:
    """Return the checked-out commit of a directory, or None if it has none."""
    try:
        result = subprocess.run(
            ["git", "-C", str(directory), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    return result.stdout.strip() or None


def _command_output(command: list[str]) -> str | None:
    """Run a short version query and return its first output line, or None."""
    try:
        result = subprocess.run(
            command, capture_output=True, text=True, timeout=30, check=False
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    lines = (result.stdout + result.stderr).strip().splitlines()
    return lines[0].strip() if lines else None


def _llama_server_version(binary: Path) -> str | None:
    """Ask llama-server for its version line, such as `version: 1 (build 2, ...)`."""
    try:
        result = subprocess.run(
            [str(binary), "--version"],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    for line in (result.stdout + result.stderr).splitlines():
        if line.startswith("version:"):
            return line.removeprefix("version:").strip()
    return None


def _existing(path: Path, description: str) -> Path:
    """Resolve a path that must exist.

    Raises:
        ValueError: If it doesn't.
    """
    if not path.exists():
        raise ValueError(f"{description} not found: {path}")
    return path.resolve()


def _existing_python(path: Path) -> Path:
    """Make an interpreter path absolute, keeping a virtual environment's symlink.

    Resolving the symlink would run the base interpreter, outside the environment.

    Raises:
        ValueError: If the interpreter doesn't exist.
    """
    if not path.exists():
        raise ValueError(f"OpenScribe's backend Python not found: {path}")
    return Path(os.path.abspath(path))


def _executable(name: str, base_directory: Path) -> Path:
    """Find Node by path, relative to the experiment, or on PATH.

    Raises:
        ValueError: If it isn't found.
    """
    candidate = base_directory / name
    if os.sep in name and candidate.exists():
        return Path(os.path.abspath(candidate))
    found = shutil.which(name)
    if found is None:
        raise ValueError(f"Node not found: {name}. Install Node or set `node`.")
    return Path(found)


def _choice(value: str, allowed: tuple[str, ...], setting: str) -> str:
    """Check that a setting is one of OpenScribe's options.

    Raises:
        ValueError: If it isn't.
    """
    if value not in allowed:
        raise ValueError(f"{setting} must be one of {', '.join(allowed)}: {value!r}")
    return value


class OpenScribePipeline:
    """OpenScribe: its own Whisper server, transcription client, and note generator.

    Constructing it checks paths and settings and reads OpenScribe's commit.
    `prepare` starts llama-server, OpenScribe's Whisper server, and the Node bridge;
    all three belong to the current `open` and stop when it ends, so
    `isolate_samples` leaves nothing behind. Logs go to the telemetry directory.
    """

    def __init__(
        self,
        *,
        base_directory: Path,
        openscribe_directory: str,
        llama_server: str,
        note_model: str,
        whisper_models_directory: str,
        whisper_model: str = "small-q8_0",
        transcription_language: str = "en",
        whisper_gpu: bool = True,
        visit_type: str = "history_physical",
        note_length: str = "long",
        transcription_timeout_seconds: float = 1800.0,
        note_timeout_seconds: float = 600.0,
        node: str = "node",
        python: str | None = None,
    ) -> None:
        """Check the configuration without starting anything.

        Relative paths are resolved from the experiment's directory.

        Args:
            base_directory: The experiment's directory.
            openscribe_directory: OpenScribe's checkout, with its Node packages
                installed and compiled by `scripts/setup_openscribe.sh`.
            llama_server: The llama-server binary that serves the note model.
            note_model: The GGUF file of the note model.
            whisper_models_directory: The directory holding
                `ggml-<whisper_model>.bin`. OpenScribe's server looks there first,
                so it downloads nothing.
            whisper_model: The whisper.cpp model name; OpenScribe's default is
                `tiny.en`.
            transcription_language: OpenScribe's `WHISPER_LANGUAGE`, a language
                code or `auto`.
            whisper_gpu: Pass `--gpu` to the Whisper server, as OpenScribe's
                `pnpm whisper:server` does. It has an effect only where the
                pywhispercpp build supports an accelerator.
            visit_type: The note type of OpenScribe's new-encounter form:
                `history_physical` (its default), `problem_visit` (SOAP), or
                `consult_note`.
            note_length: OpenScribe's note length preference, `long` (its default)
                or `short`.
            transcription_timeout_seconds: OpenScribe's `WHISPER_LOCAL_TIMEOUT_MS`,
                in seconds. Its own default, 15 seconds, is meant for `tiny.en`.
            note_timeout_seconds: OpenScribe's `NOTE_MODEL_TIMEOUT_MS`, in seconds.
                Its own default, 45 seconds, is meant for a hosted model.
            node: The Node executable, by path or name on PATH.
            python: OpenScribe's backend Python, which runs its Whisper server;
                `.venv-backend` in `local-only/openscribe-backend` by default.

        Raises:
            ValueError: If a path doesn't exist, OpenScribe isn't compiled, the
                Whisper model file is missing, or a setting isn't an OpenScribe
                option.
        """
        self.openscribe_directory = _existing(
            base_directory / openscribe_directory, "OpenScribe's checkout"
        )
        self.build_directory = _existing(
            self.openscribe_directory / _BUILD_DIRECTORY,
            "OpenScribe's compiled packages (run scripts/setup_openscribe.sh)",
        )
        _existing(self.build_directory / _NOTE_GENERATOR, "OpenScribe's note-core")
        self.whisper_server_script = _existing(
            self.openscribe_directory / _WHISPER_SERVER, "OpenScribe's Whisper server"
        )
        default_python = self.openscribe_directory / _BACKEND_PYTHON
        self.python = _existing_python(
            base_directory / python if python else default_python
        )
        self.node = _executable(node, base_directory)
        self.llama_server = _existing(base_directory / llama_server, "llama-server")
        self.note_model = _existing(base_directory / note_model, "The note model")
        self.whisper_models_directory = _existing(
            base_directory / whisper_models_directory, "The Whisper models directory"
        )
        _existing(
            self.whisper_models_directory / f"ggml-{whisper_model}.bin",
            "The Whisper model",
        )
        self.whisper_model = whisper_model
        self.transcription_language = transcription_language
        self.whisper_gpu = whisper_gpu
        self.visit_type = _choice(visit_type, _VISIT_TYPES, "visit_type")
        self.note_length = _choice(note_length, _NOTE_LENGTHS, "note_length")
        self.transcription_timeout_seconds = transcription_timeout_seconds
        self.note_timeout_seconds = note_timeout_seconds
        self.commit = _git_commit(self.openscribe_directory)
        self._telemetry_directory: Path | None = None
        self._server: LlamaServer | None = None
        self._whisper: WhisperServer | None = None
        self._bridge: NodeBridge | None = None

    @property
    def _served_model(self) -> str:
        """The name llama-server serves the note model under."""
        return self.note_model.stem

    @property
    def _gpu_layers(self) -> str:
        """Offload every layer on macOS and none elsewhere, as Scribnic does."""
        return "all" if platform.system() == "Darwin" else "0"

    def _server_arguments(self) -> list[str]:
        """Build llama-server's command, without host and port."""
        return [
            str(self.llama_server),
            "-m",
            str(self.note_model),
            "--alias",
            self._served_model,
            "-c",
            str(_CONTEXT_TOKENS),
            "-np",
            "1",
            "-ngl",
            self._gpu_layers,
            "-t",
            str(_THREADS),
            "-tb",
            str(_THREADS),
            "--seed",
            str(_SEED),
            *_SERVER_OPTIONS,
        ]

    def _whisper_arguments(self) -> list[str]:
        """Build the Whisper server's command, as `pnpm whisper:server` runs it."""
        arguments = [
            str(self.python),
            str(self.whisper_server_script),
            "--model",
            self.whisper_model,
            "--backend",
            "cpp",
        ]
        if self.whisper_gpu:
            arguments.append("--gpu")
        return arguments

    def describe(self) -> dict[str, object]:
        """Return OpenScribe's effective configuration, with both models."""
        return {
            "name": "openscribe",
            "openscribe_directory": str(self.openscribe_directory),
            "openscribe_commit": self.commit,
            "node": str(self.node),
            "transcription": {
                "service": "whisper_local",
                "server": self._whisper_arguments(),
                "model": self.whisper_model,
                "models_directory": str(self.whisper_models_directory),
                "language": self.transcription_language,
                "timeout_seconds": self.transcription_timeout_seconds,
            },
            "note": {
                "service": "openai-compatible",
                "visit_type": self.visit_type,
                "note_length": self.note_length,
                "max_tokens": _OPENSCRIBE_MAX_TOKENS,
                "sampling": "llama-server defaults",
                "timeout_seconds": self.note_timeout_seconds,
                "model": self._served_model,
                "llama_server": self._server_arguments(),
            },
        }

    def produces(self, input_kind: ArtifactKind) -> set[ArtifactKind]:
        """Make a transcript and a note from audio, or a note from a transcript.

        Raises:
            ValueError: For a note as input.
        """
        if input_kind not in _PRODUCES:
            raise ValueError(f"OpenScribe does not accept {input_kind!r} as input.")
        return set(_PRODUCES[input_kind])

    @contextmanager
    def open(self, telemetry_directory: Path) -> Iterator[None]:
        """Own the processes `prepare` starts, and stop them on exit."""
        with ExitStack() as stack:
            self._telemetry_directory = telemetry_directory
            stack.callback(self._release)
            yield

    def _release(self) -> None:
        """Stop the bridge first, then the servers it uses."""
        try:
            if self._bridge is not None:
                self._bridge.close()
        finally:
            self._bridge = None
            try:
                if self._whisper is not None:
                    self._whisper.close()
            finally:
                self._whisper = None
                if self._server is not None:
                    self._server.close()
                self._server = None

    def _inherited_environment(self) -> dict[str, str]:
        """Copy the environment without credentials or settings of any provider.

        Nothing configures a cloud service, and no key reaches OpenScribe, so a
        misconfiguration fails instead of sending a transcript away.
        """
        dropped_prefixes = ("ANTHROPIC_", "OPENAI_", "NOTE_MODEL_", "WHISPER_")
        return {
            name: value
            for name, value in os.environ.items()
            if not name.startswith(dropped_prefixes)
            and not name.endswith("_API_KEY")
            and name not in ("NODE_ENV", "TRANSCRIPTION_PROVIDER")
        }

    def _whisper_environment(self) -> dict[str, str]:
        """Point OpenScribe's model lookup at the given directory."""
        return self._inherited_environment() | {
            "OPENSCRIBE_WHISPER_MODELS_DIR": str(self.whisper_models_directory),
        }

    def _bridge_environment(self, whisper_url: str, server_url: str) -> dict[str, str]:
        """Configure OpenScribe as its web app reads its settings."""
        transcription_ms = round(self.transcription_timeout_seconds * 1000)
        note_ms = round(self.note_timeout_seconds * 1000)
        return self._inherited_environment() | {
            "TRANSCRIPTION_PROVIDER": "whisper_local",
            "WHISPER_LOCAL_URL": whisper_url,
            "WHISPER_LOCAL_MODEL": self.whisper_model,
            "WHISPER_LANGUAGE": self.transcription_language,
            "WHISPER_LOCAL_TIMEOUT_MS": str(transcription_ms),
            "NOTE_MODEL_PROVIDER": "llamacpp",
            "NOTE_MODEL_BASE_URL": f"{server_url}/v1",
            "NOTE_MODEL_NAME": self._served_model,
            # OpenScribe requires a key for any non-Anthropic provider;
            # llama-server ignores it.
            "NOTE_MODEL_API_KEY": uuid4().hex,
            "NOTE_MODEL_TIMEOUT_MS": str(note_ms),
            "SCRIBE_EVAL_VISIT_TYPE": self.visit_type,
            "SCRIBE_EVAL_NOTE_LENGTH": self.note_length,
        }

    def prepare(self, input_kind: ArtifactKind) -> dict[str, object]:
        """Start llama-server, the Whisper server, and the bridge, unless running.

        Returns:
            Load times, OpenScribe's versions and providers, and llama-server's
            version.

        Raises:
            RuntimeError: If a process fails to start.
        """
        if self._bridge is not None:
            return {"elapsed_seconds": 0.0, "already_loaded": True}
        # Each process is kept only once it started, so a failure leaves nothing
        # half-open; a server started before a failing one stops with `open`.
        started = time.perf_counter()
        server = LlamaServer(
            self._server_arguments(),
            log_path=self._telemetry_directory / "llama-server.log",
        )
        server.start()
        self._server = server
        server_seconds = time.perf_counter() - started

        whisper_started = time.perf_counter()
        whisper = WhisperServer(
            self._whisper_arguments(),
            directory=self.openscribe_directory,
            environment=self._whisper_environment(),
            log_path=self._telemetry_directory / "whisper-server.log",
        )
        whisper.start()
        self._whisper = whisper
        whisper_seconds = time.perf_counter() - whisper_started

        bridge = NodeBridge(
            [str(self.node), str(BRIDGE_SCRIPT), str(self.build_directory)],
            directory=self.openscribe_directory,
            environment=self._bridge_environment(
                whisper.transcriptions_url, server.url
            ),
            log_path=self._telemetry_directory / "openscribe-bridge.log",
        )
        ready = bridge.start()
        self._bridge = bridge
        loaded = {k: v for k, v in ready.items() if k not in ("status", "load_seconds")}
        return {
            "elapsed_seconds": time.perf_counter() - started,
            "llama_server_seconds": server_seconds,
            "whisper_server_seconds": whisper_seconds,
            "bridge_seconds": ready["load_seconds"],
            "llama_server_version": _llama_server_version(self.llama_server),
            "pywhispercpp_version": self._pywhispercpp_version(),
            **loaded,
        }

    def _pywhispercpp_version(self) -> str | None:
        """Read the installed pywhispercpp version from OpenScribe's backend."""
        return _command_output(
            [
                str(self.python),
                "-c",
                "from importlib.metadata import version; print(version('pywhispercpp'))",
            ]
        )

    def _devices(self) -> Devices:
        """Tell where each task runs, from the settings each runtime received.

        On macOS, whether `--gpu` reaches Metal depends on the pywhispercpp build,
        so transcription is reported as unknown there.
        """
        transcription = "cpu"
        if self.whisper_gpu and platform.system() == "Darwin":
            transcription = None
        note = "cpu" if self._gpu_layers == "0" else "accelerator"
        return Devices(transcription, note)

    def _running(self) -> bool:
        """Tell whether every owned process is alive."""
        processes = (self._bridge, self._whisper, self._server)
        return all(process.running() for process in processes)

    def run(self, source: Artifact, output_directory: Path) -> PipelineResult:
        """Run one input through OpenScribe. A failed task is a result.

        The bridge's reply, with timings, token counts, and the note model's finish
        reason, is kept as `openscribe.json` in `output_directory`.

        Raises:
            RuntimeError: If a process stopped before this sample, which would make
                every remaining sample fail. Reopening the pipeline restarts them.
        """
        if self._bridge is None:
            raise RuntimeError("Call prepare before run.")
        if not self._running():
            raise RuntimeError(
                f"OpenScribe's processes stopped. See {self._telemetry_directory}"
            )
        request = _request(source)
        run_id = uuid4().hex
        started_at = time.time()
        process_ids = {
            "llama-server": self._server.process.pid,
            "whisper-server": self._whisper.process.pid,
            "openscribe-bridge": self._bridge.process.pid,
        }
        with ProcessSampler(process_ids) as sampler:
            try:
                reply = self._bridge.request(request)
            except BridgeExited as error:
                reply = {"status": "error", "error": str(error)}
        output_directory.mkdir(parents=True, exist_ok=True)
        write_json(output_directory / "openscribe.json", reply)
        save_timeline(
            self._telemetry_directory,
            reply,
            sampler=sampler,
            run_id=run_id,
            started_at=started_at,
        )
        telemetry = sample_telemetry(
            reply, sampler=sampler, devices=self._devices(), run_id=run_id
        )
        return PipelineResult(
            status="success" if reply["status"] == "success" else "error",
            artifacts=_artifacts(reply),
            error=reply.get("error"),
            telemetry=telemetry,
        )

    def timeline(
        self, telemetry_directories: Iterable[Path], telemetry: SampleTelemetry
    ) -> Timeline:
        """Read the sample's memory and task windows saved during the run."""
        return read_timeline(telemetry_directories, telemetry)


def _request(source: Artifact) -> dict[str, str]:
    """Build the bridge's request; OpenScribe's transcripts carry no speakers.

    Audio paths are made absolute because the bridge runs in OpenScribe's checkout,
    where a path relative to the harness would not exist.
    """
    if isinstance(source, AudioFile):
        return {"audio": str(Path(source.path).resolve())}
    if isinstance(source, DiarizedTranscript):
        return {"transcript": source.without_speakers().text}
    if isinstance(source, Transcript):
        return {"transcript": source.text}
    raise ValueError(f"OpenScribe does not accept {source.kind!r} as input.")


def _artifacts(reply: dict) -> dict[ArtifactKind, Artifact]:
    """Keep what OpenScribe produced, never its input."""
    artifacts = {}
    if reply.get("transcript") is not None:
        artifacts["transcript"] = Transcript.from_text(reply["transcript"])
    if reply.get("note") is not None:
        artifacts["note"] = Note(reply["note"])
    return artifacts
