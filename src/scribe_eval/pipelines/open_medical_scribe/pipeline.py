"""Run Open Medical Scribe behind the `Pipeline` interface.

Open Medical Scribe is a Node.js server, so it runs as its own process. The pipeline
starts it with every provider set explicitly: whisper.cpp for speech, through
`whisper_command.py`, and its OpenAI-compatible provider for notes, pointed at a
llama-server this pipeline owns. A sample is two of the server's routes,
`/v1/transcribe` and then `/v1/encounters/scribe`, so the two phases are timed
apart. Nothing leaves the machine.
"""

import base64
import os
import platform
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterable, Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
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

# Shared with the Berta pipeline until both use a common module.
from ..berta.pipeline import _existing, _git_commit, _llama_server_version
from ..berta.processes import LlamaServer
from ..berta.sampling import ProcessSampler
from ..berta.telemetry import Devices, note_timings
from . import whisper_command
from .replies import (
    NOTE_PROVIDER,
    TRANSCRIPTION_PROVIDER,
    RejectedOutput,
    note_from,
    transcript_from,
)
from .server import ScribeRequestError, ScribeServer
from .telemetry import (
    RequestTimes,
    generated_tokens,
    read_timeline,
    sample_telemetry,
    save_timeline,
)

WHISPER_SCRIPT = Path(whisper_command.__file__)
AUDIT_LOG = "open-medical-scribe-audit.jsonl"
REPLY_FILE = "open-medical-scribe.json"

NOTE_STYLES = ("soap", "hp", "progress", "dap", "procedure", "journal")
PHI_REDACTION_MODES = ("basic", "off")
MINIMUM_NODE_MAJOR = 22

# llama-server runs as in Scribnic's `llama_cpp_prism` runtime and English workflow:
# one slot, 8192 tokens of context, six threads, accelerator offload on macOS only,
# no prompt cache across requests, and Bonsai's thinking turned off.
_CONTEXT_TOKENS = 8192
_THREADS = 6
_SERVER_OPTIONS = (
    "--metrics",
    "--perf",
    "--cache-ram",
    "0",
    "--chat-template-kwargs",
    '{"enable_thinking": false}',
)

# whisper.cpp decodes as Scribnic's transcription step asks its server to: six
# threads, beam size 5, best of 5, Metal on macOS only.
_WHISPER_OPTIONS = ("-t", str(_THREADS), "-bs", "5", "-bo", "5")

# Fixed in Open Medical Scribe's OpenAI provider for every note request. It sets no
# token limit, so llama-server's own applies.
_APP_TEMPERATURE = 0.2
_APP_RESPONSE_FORMAT = "json_object"
_APP_NOTE_TIMEOUT_SECONDS = 60

# How long to wait for the server beyond its own limits before giving up on it.
_REQUEST_MARGIN_SECONDS = 60
_NOTE_REQUEST_TIMEOUT_SECONDS = 300
# How long llama-server may take to drop a request the server abandoned.
_IDLE_TIMEOUT_SECONDS = 30.0

_PRODUCES: dict[ArtifactKind, set[ArtifactKind]] = {
    "audio": {"transcript", "note"},
    "transcript": {"note"},
    "diarized_transcript": {"note"},
}


def _node_version(node: Path) -> str:
    """Ask Node for its version, such as `v22.11.0`.

    Raises:
        ValueError: If Node doesn't run or is older than Open Medical Scribe needs.
    """
    try:
        result = subprocess.run(
            [str(node), "--version"],
            capture_output=True,
            text=True,
            timeout=30,
            check=True,
        )
    except (OSError, subprocess.SubprocessError) as error:
        raise ValueError(f"Can't run Node at {node}: {error}") from error
    version = result.stdout.strip()
    try:
        major = int(version.removeprefix("v").split(".")[0])
    except ValueError as error:
        raise ValueError(f"Unexpected Node version {version!r}") from error
    if major < MINIMUM_NODE_MAJOR:
        raise ValueError(
            f"Open Medical Scribe needs Node {MINIMUM_NODE_MAJOR} or newer; "
            f"{node} is {version}."
        )
    return version


def _resolve_node(base_directory: Path, node: str) -> Path:
    """Find Node: a path relative to the experiment, or a command on PATH.

    Raises:
        ValueError: If it can't be found.
    """
    if os.sep in node or (os.altsep and os.altsep in node):
        return _existing(base_directory / node, "Node")
    found = shutil.which(node)
    if found is None:
        raise ValueError(
            f"Node ({node!r}) is not on PATH. Install Node {MINIMUM_NODE_MAJOR} or "
            "newer, or set `node` in the experiment."
        )
    return Path(found).resolve()


def idle_counters(server: LlamaServer) -> dict[str, float]:
    """Read llama-server's counters once no request is in progress.

    When Open Medical Scribe abandons a note at its 60 s limit, llama-server keeps
    generating until it notices the closed connection. Its tokens would otherwise
    count in the next sample, whose note would also wait for the only slot. After
    `_IDLE_TIMEOUT_SECONDS`, the counters are read anyway.

    Returns:
        The counters, or nothing if the server doesn't report them.
    """
    deadline = time.monotonic() + _IDLE_TIMEOUT_SECONDS
    counters = server.counters()
    while counters.get("requests_processing", 0) > 0 and time.monotonic() < deadline:
        time.sleep(0.2)
        counters = server.counters()
    return counters


@dataclass(frozen=True)
class _Outcome:
    """What one sample produced: the server's answers and what was accepted."""

    replies: dict[str, dict]
    times: RequestTimes
    transcript: str | None = None
    note: str | None = None
    error: str | None = None


class OpenMedicalScribePipeline:
    """Open Medical Scribe: its server, note prompt, note style, and fallbacks.

    Constructing it checks paths and Node, and reads the checkout's commit.
    `prepare` starts llama-server and Open Medical Scribe's server; both belong to
    the current `open` and stop when it ends, so `isolate_samples` leaves nothing
    behind. Logs and the server's audit log go to the telemetry directory.
    """

    def __init__(
        self,
        *,
        base_directory: Path,
        scribe_directory: str,
        llama_server: str,
        note_model: str,
        whisper_cli: str,
        whisper_model: str,
        node: str = "node",
        language: str = "en",
        note_style: str = "soap",
        specialty: str = "primary-care",
        phi_redaction: str = "basic",
        transcription_timeout_seconds: float = 1800.0,
    ) -> None:
        """Check the configuration without starting anything.

        Relative paths are resolved from the experiment's directory.

        Args:
            base_directory: The experiment's directory.
            scribe_directory: The Open Medical Scribe checkout, with its runtime
                dependencies installed.
            llama_server: The llama-server binary that serves the note model.
            note_model: The GGUF file of the note model.
            whisper_cli: whisper.cpp's `whisper-cli` binary.
            whisper_model: The ggml Whisper model file.
            node: Node.js, as a command on PATH or a path.
            language: Spoken language, for whisper.cpp and both requests.
            note_style: One of Open Medical Scribe's note styles; `soap` is its
                English SOAP note, `journal` its Swedish default.
            specialty: The specialty named in Open Medical Scribe's prompt.
            phi_redaction: `basic`, Open Medical Scribe's default, applies its
                regular-expression redaction to the transcript before the note
                model, as it does for any OpenAI-compatible provider; `off` sends
                the transcript unchanged.
            transcription_timeout_seconds: Open Medical Scribe's limit on the
                whisper.cpp command; its own default, 120 s, is shorter than CPU
                transcription of a long consultation.

        Raises:
            ValueError: If a path or Node is missing, or a setting is invalid.
        """
        self.scribe_directory = _existing(
            base_directory / scribe_directory, "Open Medical Scribe's checkout"
        )
        _existing(self.scribe_directory / "src" / "index.js", "Its server script")
        if not (self.scribe_directory / "node_modules" / "ws").is_dir():
            raise ValueError(
                "Open Medical Scribe's dependencies aren't installed in "
                f"{self.scribe_directory}. Run scripts/setup_open_medical_scribe.sh."
            )
        self.llama_server = _existing(base_directory / llama_server, "llama-server")
        self.note_model = _existing(base_directory / note_model, "The note model")
        self.whisper_cli = _existing(base_directory / whisper_cli, "whisper-cli")
        self.whisper_model = _existing(
            base_directory / whisper_model, "The Whisper model"
        )
        if note_style not in NOTE_STYLES:
            raise ValueError(f"note_style must be one of {', '.join(NOTE_STYLES)}.")
        if phi_redaction not in PHI_REDACTION_MODES:
            raise ValueError(
                f"phi_redaction must be one of {', '.join(PHI_REDACTION_MODES)}."
            )
        if transcription_timeout_seconds <= 0:
            raise ValueError("transcription_timeout_seconds must be positive.")
        self.node = _resolve_node(base_directory, node)
        self.node_version = _node_version(self.node)
        self.language = language
        self.note_style = note_style
        self.specialty = specialty
        self.phi_redaction = phi_redaction
        self.transcription_timeout_seconds = transcription_timeout_seconds
        self.commit = _git_commit(self.scribe_directory)
        self._telemetry_directory: Path | None = None
        self._state_directory: Path | None = None
        self._llama: LlamaServer | None = None
        self._server: ScribeServer | None = None

    @property
    def _served_model(self) -> str:
        """The name llama-server serves the note model under."""
        return self.note_model.stem

    @property
    def _on_macos(self) -> bool:
        """Accelerators are used on macOS only, as Scribnic does."""
        return platform.system() == "Darwin"

    def _llama_arguments(self) -> list[str]:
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
            "all" if self._on_macos else "0",
            "-t",
            str(_THREADS),
            "-tb",
            str(_THREADS),
            *_SERVER_OPTIONS,
        ]

    def _whisper_command(self) -> list[str]:
        """Build the transcription command Open Medical Scribe runs per request."""
        gpu = () if self._on_macos else ("-ng",)
        return [
            sys.executable,
            "-I",
            str(WHISPER_SCRIPT),
            str(self.whisper_cli),
            "-m",
            str(self.whisper_model),
            "-l",
            self.language,
            *_WHISPER_OPTIONS,
            *gpu,
            "-nt",
            "-np",
        ]

    def describe(self) -> dict[str, object]:
        """Return the effective configuration, with both models and runtimes."""
        return {
            "name": "open_medical_scribe",
            "scribe_directory": str(self.scribe_directory),
            "scribe_commit": self.commit,
            "node": str(self.node),
            "routes": ["/v1/transcribe", "/v1/encounters/scribe"],
            "language": self.language,
            "phi_redaction": self.phi_redaction,
            "transcription": {
                "provider": TRANSCRIPTION_PROVIDER,
                "command": self._whisper_command(),
                "timeout_seconds": self.transcription_timeout_seconds,
            },
            "note": {
                "provider": NOTE_PROVIDER,
                "note_style": self.note_style,
                "specialty": self.specialty,
                "temperature": _APP_TEMPERATURE,
                "response_format": _APP_RESPONSE_FORMAT,
                "max_tokens": None,
                "timeout_seconds": _APP_NOTE_TIMEOUT_SECONDS,
                "model": self._served_model,
                "llama_server": self._llama_arguments(),
            },
        }

    def produces(self, input_kind: ArtifactKind) -> set[ArtifactKind]:
        """Make a transcript and a note from audio, or a note from a transcript.

        Raises:
            ValueError: For a note as input.
        """
        if input_kind not in _PRODUCES:
            raise ValueError(
                f"Open Medical Scribe does not accept {input_kind!r} as input."
            )
        return set(_PRODUCES[input_kind])

    @contextmanager
    def open(self, telemetry_directory: Path) -> Iterator[None]:
        """Own the processes `prepare` starts, and stop them on exit.

        The server's working directory is a temporary directory, deleted on exit:
        its settings and client files land there, never in the checkout.
        """
        with ExitStack() as stack:
            self._telemetry_directory = telemetry_directory
            self._state_directory = Path(
                stack.enter_context(
                    tempfile.TemporaryDirectory(prefix="open-medical-scribe-")
                )
            )
            stack.callback(self._release)
            yield

    def _release(self) -> None:
        """Stop the server, then the note model it uses."""
        try:
            if self._server is not None:
                self._server.close()
        finally:
            self._server = None
            if self._llama is not None:
                self._llama.close()
            self._llama = None

    def _server_environment(self, llama_url: str) -> dict[str, str]:
        """Configure every provider and file Open Medical Scribe would read.

        The environment starts empty apart from the system's basics, so no API key
        or provider setting from the caller's shell reaches the server. The API key
        is a placeholder its OpenAI provider requires; llama-server ignores it.
        """
        basics = ("PATH", "HOME", "LANG", "TMPDIR", "SYSTEMROOT")
        environment = {name: os.environ[name] for name in basics if name in os.environ}
        timeout_ms = int(self.transcription_timeout_seconds * 1000)
        return environment | {
            "APP_ENV": "development",
            "SCRIBE_MODE": "local",
            "TRANSCRIPTION_PROVIDER": TRANSCRIPTION_PROVIDER,
            "WHISPER_LOCAL_COMMAND": shlex.join(self._whisper_command()),
            "LOCAL_TRANSCRIBE_TIMEOUT_MS": str(timeout_ms),
            "NOTE_PROVIDER": NOTE_PROVIDER,
            "OPENAI_BASE_URL": llama_url,
            "OPENAI_API_KEY": "local",
            "OPENAI_NOTE_MODEL": self._served_model,
            "DEFAULT_NOTE_STYLE": self.note_style,
            "DEFAULT_SPECIALTY": self.specialty,
            "PHI_REDACTION_MODE": self.phi_redaction,
            "REDACT_BEFORE_API_CALLS": "true",
            "AUDIT_LOG_FILE": str(self._telemetry_directory / AUDIT_LOG),
            "SETTINGS_FILE": str(self._state_directory / "settings.json"),
            "ENABLE_SETTINGS_WRITE": "false",
            "CLIENT_AUTH_STATE_FILE": str(self._state_directory / "clients.json"),
            "ENABLE_WEB_UI": "false",
            "ENABLE_SETTINGS_UI": "false",
        }

    def prepare(self, input_kind: ArtifactKind) -> dict[str, object]:
        """Start llama-server, then Open Medical Scribe, unless they already run.

        Returns:
            Load times, versions, and the server's effective settings, API keys
            masked.

        Raises:
            RuntimeError: If either process fails to start, or the server didn't
                take the providers it was given.
        """
        if self._server is not None:
            return {"elapsed_seconds": 0.0, "already_loaded": True}
        # Each process is kept only once it started, so a failure leaves nothing
        # half-open; a server started before a failing one stops with `open`.
        started = time.perf_counter()
        llama = LlamaServer(
            self._llama_arguments(),
            log_path=self._telemetry_directory / "llama-server.log",
        )
        llama.start()
        self._llama = llama
        llama_seconds = time.perf_counter() - started
        server = ScribeServer(
            [str(self.node), str(self.scribe_directory / "src" / "index.js")],
            directory=self._state_directory,
            environment=self._server_environment(llama.url),
            log_path=self._telemetry_directory / "open-medical-scribe.log",
        )
        server.start()
        self._server = server
        try:
            settings = server.get("/v1/settings")
        except ScribeRequestError as error:
            raise RuntimeError(f"Can't read the server's settings: {error}") from error
        self._check_settings(settings, llama_url=llama.url)
        return {
            "elapsed_seconds": time.perf_counter() - started,
            "llama_server_seconds": llama_seconds,
            "llama_server_version": _llama_server_version(self.llama_server),
            "node_version": self.node_version,
            "settings": settings,
        }

    def _check_settings(self, settings: dict, *, llama_url: str) -> None:
        """Make sure the server runs the providers and redaction it was given.

        Raises:
            RuntimeError: If a provider, the note endpoint, or redaction differs,
                such as a `mock` provider.
        """
        effective = {
            "transcriptionProvider": settings.get("transcriptionProvider"),
            "noteProvider": settings.get("noteProvider"),
            "openai.baseUrl": settings.get("openai", {}).get("baseUrl"),
            "privacy.phiRedactionMode": settings.get("privacy", {}).get(
                "phiRedactionMode"
            ),
        }
        expected = {
            "transcriptionProvider": TRANSCRIPTION_PROVIDER,
            "noteProvider": NOTE_PROVIDER,
            "openai.baseUrl": llama_url,
            "privacy.phiRedactionMode": self.phi_redaction,
        }
        wrong = [
            f"{name} is {effective[name]!r}, not {value!r}"
            for name, value in expected.items()
            if effective[name] != value
        ]
        if wrong:
            raise RuntimeError(
                "Open Medical Scribe didn't take its settings: " + "; ".join(wrong)
            )

    def _devices(self) -> Devices:
        """Tell where each task runs, from the settings each runtime received."""
        device = "accelerator" if self._on_macos else "cpu"
        return Devices(device, device)

    def run(self, source: Artifact, output_directory: Path) -> PipelineResult:
        """Run one input through Open Medical Scribe. A rejected answer is a result.

        The server's answers are kept as `open-medical-scribe.json` in
        `output_directory`.

        Raises:
            RuntimeError: If a process stopped before this sample, which would make
                every remaining sample fail. Reopening the pipeline restarts them.
        """
        if self._server is None or self._llama is None:
            raise RuntimeError("Call prepare before run.")
        if not (self._server.running() and self._llama.running()):
            raise RuntimeError(
                f"Open Medical Scribe's processes stopped. See "
                f"{self._telemetry_directory}"
            )
        run_id = uuid4().hex
        started_at = time.time()
        before = self._llama.counters()
        process_ids = {
            "llama-server": self._llama.process.pid,
            "open-medical-scribe": self._server.process.pid,
        }
        with ProcessSampler(process_ids, include_children=True) as sampler:
            outcome = self._scribe(source)
        after = idle_counters(self._llama)
        output_directory.mkdir(parents=True, exist_ok=True)
        write_json(
            output_directory / REPLY_FILE,
            {"replies": outcome.replies, "error": outcome.error},
        )
        save_timeline(
            self._telemetry_directory,
            outcome.times,
            sampler=sampler,
            run_id=run_id,
            started_at=started_at,
        )
        telemetry = sample_telemetry(
            outcome.times,
            timings=note_timings(before, after),
            completion_tokens=generated_tokens(before, after),
            sampler=sampler,
            devices=self._devices(),
            run_id=run_id,
        )
        return PipelineResult(
            status="success" if outcome.error is None else "error",
            artifacts=_artifacts(outcome),
            error=outcome.error,
            telemetry=telemetry,
        )

    def _scribe(self, source: Artifact) -> _Outcome:
        """Send the sample's requests, timing each from the start of the sample.

        A refused request or a rejected answer ends the sample with an error,
        keeping the transcript if it was accepted.
        """
        origin = time.monotonic()
        replies: dict[str, dict] = {}
        transcription_times = note_times = None
        transcript = produced = None
        try:
            if isinstance(source, AudioFile):
                body = _transcription_request(source, language=self.language)
                start = time.monotonic() - origin
                try:
                    replies["transcribe"] = self._server.post(
                        "/v1/transcribe",
                        body,
                        timeout_seconds=self.transcription_timeout_seconds
                        + _REQUEST_MARGIN_SECONDS,
                    )
                finally:
                    transcription_times = (start, time.monotonic() - origin)
                transcript = produced = transcript_from(replies["transcribe"])
            else:
                transcript = _input_text(source)
            body = {
                "transcript": transcript,
                "noteStyle": self.note_style,
                "specialty": self.specialty,
                "language": self.language,
            }
            start = time.monotonic() - origin
            try:
                replies["scribe"] = self._server.post(
                    "/v1/encounters/scribe",
                    body,
                    timeout_seconds=_NOTE_REQUEST_TIMEOUT_SECONDS,
                )
            finally:
                note_times = (start, time.monotonic() - origin)
            note = note_from(replies["scribe"], note_style=self.note_style)
        except (ScribeRequestError, RejectedOutput) as error:
            times = RequestTimes(transcription_times, note_times)
            message = f"{type(error).__name__}: {error}"
            return _Outcome(replies, times, transcript=produced, error=message)
        times = RequestTimes(transcription_times, note_times)
        return _Outcome(replies, times, transcript=produced, note=note)

    def timeline(
        self, telemetry_directories: Iterable[Path], telemetry: SampleTelemetry
    ) -> Timeline:
        """Read the sample's memory and request windows saved during the run."""
        return read_timeline(telemetry_directories, telemetry)


def _transcription_request(source: AudioFile, *, language: str) -> dict[str, str]:
    """Send the recording as base64 JSON, as Open Medical Scribe's web app does."""
    audio = Path(source.path).read_bytes()
    return {
        "audioBase64": base64.b64encode(audio).decode("ascii"),
        "audioMimeType": "audio/wav",
        "language": language,
    }


def _input_text(source: Artifact) -> str:
    """Take a transcript input's text; Open Medical Scribe reads no speakers.

    Raises:
        ValueError: For an input it doesn't accept.
    """
    if isinstance(source, DiarizedTranscript):
        return source.without_speakers().text
    if isinstance(source, Transcript):
        return source.text
    raise ValueError(f"Open Medical Scribe does not accept {source.kind!r} as input.")


def _artifacts(outcome: _Outcome) -> dict[ArtifactKind, Artifact]:
    """Keep what Open Medical Scribe produced and the pipeline accepted."""
    artifacts = {}
    if outcome.transcript is not None:
        artifacts["transcript"] = Transcript.from_text(outcome.transcript)
    if outcome.note is not None:
        artifacts["note"] = Note(outcome.note)
    return artifacts
