"""Check the Open Medical Scribe pipeline with fake Node, llama-server, and whisper.

The fakes run as real processes, so these tests cover process ownership, the two
routes, the transcription command, rejected answers, and telemetry without Node,
models, or a network. The checks against a real checkout skip when
`vendor/open-medical-scribe` is missing, which
`scripts/setup_open_medical_scribe.sh` creates.
"""

import json
import os
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import psutil

from scribe_eval import run_experiment
from scribe_eval.artifacts import AudioFile, Transcript
from scribe_eval.pipelines import create_pipeline
from scribe_eval.pipelines.berta.sampling import _children_rss
from scribe_eval.pipelines.open_medical_scribe import OpenMedicalScribePipeline
from scribe_eval.pipelines.open_medical_scribe import replies as replies_module
from scribe_eval.pipelines.open_medical_scribe.pipeline import (
    REPLY_FILE,
    WHISPER_SCRIPT,
    idle_counters,
)
from scribe_eval.pipelines.open_medical_scribe.replies import keyword_soap_note
from scribe_eval.pipelines.open_medical_scribe.whisper_command import audio_suffix
from scribe_eval.storage import read_jsonl

from .helpers import write_tiny_dataset

REAL_CHECKOUT = (
    Path(__file__).resolve().parents[1]
    / "vendor"
    / "open-medical-scribe"
    / "open-medical-scribe"
)

# Answers like Open Medical Scribe's server, reading its configuration from the
# environment, running WHISPER_LOCAL_COMMAND for /v1/transcribe, and asking the
# OpenAI-compatible endpoint for notes, with the same fallbacks. The script it is
# given, the fake checkout's `src/index.js`, holds JSON overrides. It loads the
# keyword formatter from `replies.py` by path, since importing scribe_eval is slow.
FAKE_NODE = """
import base64
import importlib.util
import json
import os
import subprocess
import sys
import urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer

spec = importlib.util.spec_from_file_location("replies", REPLIES_PATH)
replies = importlib.util.module_from_spec(spec)
spec.loader.exec_module(replies)
keyword_soap_note = replies.keyword_soap_note

arguments = sys.argv[1:]
version = arguments[1]
arguments = arguments[2:]
if "--version" in arguments:
    print(version)
    sys.exit(0)
with open(arguments[0], encoding="utf-8") as script:
    overrides = json.loads(script.read() or "{}")
env = os.environ
settings = {
    "transcriptionProvider": overrides.get(
        "transcriptionProvider", env["TRANSCRIPTION_PROVIDER"]
    ),
    "noteProvider": overrides.get("noteProvider", env["NOTE_PROVIDER"]),
    "openai": {"baseUrl": env["OPENAI_BASE_URL"]},
    "privacy": {"phiRedactionMode": env["PHI_REDACTION_MODE"]},
}
NON_JSON = "OpenAI returned non-JSON content; passed through raw text."


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def answer(self, status, body):
        data = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def authorized(self):
        expected = "Bearer " + env["API_BEARER_TOKEN"]
        return self.headers.get("Authorization") == expected

    def do_GET(self):
        if self.path == "/health":
            self.answer(200, {"ok": True})
        elif not self.authorized():
            self.answer(401, {"error": "Unauthorized"})
        else:
            self.answer(200, settings)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if not self.authorized():
            self.answer(401, {"error": "Unauthorized"})
        elif self.path == "/v1/transcribe":
            self.transcribe(body)
        else:
            self.scribe(body)

    def transcribe(self, body):
        result = subprocess.run(
            env["WHISPER_LOCAL_COMMAND"],
            shell=True,
            input=base64.b64decode(body["audioBase64"]),
            capture_output=True,
            env=dict(env, AUDIO_MIME_TYPE=body["audioMimeType"]),
        )
        if result.returncode != 0:
            self.answer(502, {"error": result.stderr.decode()})
            return
        text = result.stdout.decode().strip()
        text = text or "[local transcription command produced empty output]"
        self.answer(
            200,
            {"transcript": text, "provider": settings["transcriptionProvider"]},
        )

    def scribe(self, body):
        transcript = body["transcript"]
        if "refuse" in transcript:
            self.answer(502, {"error": "HTTP 500 from the model"})
            return
        request = urllib.request.Request(
            env["OPENAI_BASE_URL"] + "/v1/chat/completions",
            json.dumps({"messages": [{"role": "user", "content": transcript}]}).encode(),
        )
        with urllib.request.urlopen(request) as response:
            content = json.load(response)["choices"][0]["message"]["content"]
        try:
            parsed = json.loads(content)
        except ValueError:
            parsed = {"noteText": content, "warnings": [NON_JSON]}
        note = parsed.get("noteText") or ""
        if not note and body["noteStyle"] == "soap":
            note = keyword_soap_note(transcript)
        self.answer(
            200,
            {
                "providers": {
                    "transcription": settings["transcriptionProvider"],
                    "note": settings["noteProvider"],
                },
                "transcript": transcript,
                "noteDraft": note,
                "warnings": parsed.get("warnings", []),
                "meta": {"noteStyle": body["noteStyle"], "redactionApplied": False},
            },
        )


HTTPServer(("127.0.0.1", int(env["PORT"])), Handler).serve_forever()
"""

# Serves /health, /metrics, and chat completions, counting work like llama-server.
# A transcript with "empty" gets no noteText, and one with "raw" gets plain text.
FAKE_LLAMA_SERVER = """
import json
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer

if "--version" in sys.argv:
    print("version: fake (build 1)")
    sys.exit(0)
port = int(sys.argv[sys.argv.index("--port") + 1])
counters = {
    "prompt_tokens_total": 0,
    "prompt_seconds_total": 0.0,
    "tokens_predicted_total": 0,
    "tokens_predicted_seconds_total": 0.0,
}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def reply(self, body, content_type="application/json"):
        data = body.encode()
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/health":
            self.reply(json.dumps({"status": "ok"}))
        else:
            lines = [f"llamacpp:{name} {value}" for name, value in counters.items()]
            self.reply("\\n".join(["# HELP fake", *lines]), "text/plain")

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        transcript = body["messages"][-1]["content"]
        counters["prompt_tokens_total"] += 80
        counters["prompt_seconds_total"] += 2.0
        counters["tokens_predicted_total"] += 20
        counters["tokens_predicted_seconds_total"] += 1.0
        if "empty" in transcript:
            content = json.dumps({"noteText": ""})
        elif "raw" in transcript:
            content = "S: cut off"
        else:
            content = json.dumps({"noteText": "S: a\\nO: b\\nA: c\\nP: d"})
        answer = {"choices": [{"message": {"content": content}}]}
        self.reply(json.dumps(answer))


HTTPServer(("127.0.0.1", port), Handler).serve_forever()
"""

# Prints what whisper-cli was given: the language and the audio file's size.
FAKE_WHISPER = """
import sys
from pathlib import Path

arguments = sys.argv[1:]
audio = Path(arguments[arguments.index("-f") + 1])
language = arguments[arguments.index("-l") + 1]
print(f"hello {language} {audio.stat().st_size} {audio.suffix}")
"""

EXPERIMENT = """
name = "tiny-open-medical-scribe"

[pipeline]
type = "open_medical_scribe"
scribe_directory = "scribe"
llama_server = "bin/llama-server"
note_model = "models/Fake-Note-Q8_0.gguf"
whisper_cli = "bin/whisper-cli"
whisper_model = "models/ggml-fake.bin"
node = "bin/node"

[[datasets]]
name = "tiny"
split = "all"
input = "audio"
metrics = ["transcription", "note_format", "resources"]
"""


def _launcher(path: Path, script: Path, *arguments: str) -> None:
    """Write an executable that runs a Python script with fixed arguments first."""
    fixed = " ".join(f'"{argument}"' for argument in arguments)
    path.write_text(
        f'#!/bin/sh\nexec "{sys.executable}" "{script}" {fixed} "$@"\n',
        encoding="utf-8",
    )
    path.chmod(path.stat().st_mode | stat.S_IXUSR)


def write_fakes(directory: Path, *, overrides: str = "{}") -> None:
    """Write the fake checkout, Node, llama-server, whisper-cli, and models."""
    scripts = directory / "bin"
    scripts.mkdir()
    fake_node = FAKE_NODE.replace("REPLIES_PATH", repr(replies_module.__file__))
    for name, source in [
        ("fake_node.py", fake_node),
        ("fake_llama_server.py", FAKE_LLAMA_SERVER),
        ("fake_whisper.py", FAKE_WHISPER),
    ]:
        (scripts / name).write_text(source, encoding="utf-8")
    _launcher(scripts / "node", scripts / "fake_node.py", "--fake-version", "v22.11.0")
    _launcher(
        scripts / "old-node", scripts / "fake_node.py", "--fake-version", "v20.1.0"
    )
    _launcher(scripts / "llama-server", scripts / "fake_llama_server.py")
    _launcher(scripts / "whisper-cli", scripts / "fake_whisper.py")
    checkout = directory / "scribe"
    (checkout / "src").mkdir(parents=True)
    (checkout / "src" / "index.js").write_text(overrides, encoding="utf-8")
    (checkout / "node_modules" / "ws").mkdir(parents=True)
    models = directory / "models"
    models.mkdir()
    (models / "Fake-Note-Q8_0.gguf").write_bytes(b"GGUF")
    (models / "ggml-fake.bin").write_bytes(b"ggml")


class PipelineTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        write_fakes(self.directory)
        write_tiny_dataset(self.directory / "data" / "tiny", ["a", "b"])
        self.experiment = self.directory / "experiment.toml"
        self.experiment.write_text(EXPERIMENT, encoding="utf-8")
        self.run_directory = self.directory / "run"

    def settings(self, **changes: object) -> dict[str, object]:
        """Point every path at the fakes, as an experiment's table would."""
        return {
            "scribe_directory": "scribe",
            "llama_server": "bin/llama-server",
            "note_model": "models/Fake-Note-Q8_0.gguf",
            "whisper_cli": "bin/whisper-cli",
            "whisper_model": "models/ggml-fake.bin",
            "node": "bin/node",
            **changes,
        }

    def pipeline(self, **changes: object) -> OpenMedicalScribePipeline:
        """Build the real pipeline on the fakes."""
        return OpenMedicalScribePipeline(
            base_directory=self.directory, **self.settings(**changes)
        )

    def run_transcript(self, text: str):
        """Run one transcript input through an opened pipeline."""
        pipeline = self.pipeline()
        with pipeline.open(self.directory / "telemetry"):
            pipeline.prepare("transcript")
            return pipeline.run(Transcript.from_text(text), self.directory / "out")

    def test_is_a_built_in_pipeline(self):
        pipeline = create_pipeline(
            "open_medical_scribe", self.settings(), base_directory=self.directory
        )
        self.assertIsInstance(pipeline, OpenMedicalScribePipeline)

    def test_invalid_configuration_fails_before_anything_starts(self):
        with self.assertRaisesRegex(ValueError, "not found"):
            self.pipeline(whisper_model="models/missing.bin")
        with self.assertRaisesRegex(ValueError, "note_style"):
            self.pipeline(note_style="markdown")
        with self.assertRaisesRegex(ValueError, "Node 22"):
            self.pipeline(node="bin/old-node")
        (self.directory / "scribe" / "node_modules" / "ws").rmdir()
        with self.assertRaisesRegex(ValueError, "setup_open_medical_scribe"):
            self.pipeline()

    def test_produces_excludes_the_input(self):
        pipeline = self.pipeline()
        self.assertEqual(pipeline.produces("audio"), {"transcript", "note"})
        self.assertEqual(pipeline.produces("diarized_transcript"), {"note"})
        with self.assertRaises(ValueError):
            pipeline.produces("note")

    def test_describe_reports_both_models_and_no_port(self):
        description = self.pipeline(language="sv").describe()
        command = description["transcription"]["command"]
        self.assertEqual(command[command.index("-l") + 1], "sv")
        self.assertEqual(description["note"]["model"], "Fake-Note-Q8_0")
        self.assertEqual(description["note"]["temperature"], 0.2)
        self.assertNotIn("--port", description["note"]["llama_server"])

    def test_the_server_gets_no_keys_or_providers_from_the_shell(self):
        pipeline = self.pipeline()
        pipeline._telemetry_directory = self.directory / "telemetry"
        pipeline._state_directory = self.directory / "state"
        leaked = {"ANTHROPIC_API_KEY": "secret", "NOTE_PROVIDER": "mock"}
        with mock.patch.dict(os.environ, leaked):
            environment = pipeline._server_environment("http://127.0.0.1:1")
        self.assertNotIn("ANTHROPIC_API_KEY", environment)
        self.assertEqual(environment["NOTE_PROVIDER"], "openai")
        self.assertEqual(environment["OPENAI_BASE_URL"], "http://127.0.0.1:1")
        for name in ("SETTINGS_FILE", "CLIENT_AUTH_STATE_FILE", "AUDIT_LOG_FILE"):
            self.assertNotIn(str(pipeline.scribe_directory), environment[name])

    def test_runs_audio_through_whisper_and_the_note_route(self):
        _, results = run_experiment(
            self.experiment,
            data_directory=self.directory / "data",
            run_directory=self.run_directory,
        )
        self.assertEqual(results["datasets"]["tiny"]["n_failed"], 0)
        startup = read_jsonl(self.run_directory / "startup.jsonl")[0]
        self.assertEqual(startup["node_version"], "v22.11.0")
        self.assertEqual(startup["settings"]["noteProvider"], "openai")
        rows = read_jsonl(
            self.run_directory / "datasets" / "tiny" / "predictions.jsonl"
        )
        self.assertEqual(rows[0]["artifacts"], ["note", "transcript"])
        telemetry = rows[0]["telemetry"]
        phases = [(phase["name"], phase["parent"]) for phase in telemetry["phases"]]
        self.assertEqual(
            phases,
            [
                ("transcription", None),
                ("note", None),
                ("prefill", "note"),
                ("generation", "note"),
            ],
        )
        model = telemetry["models"][0]
        self.assertIsNone(model["prompt_tokens"])
        self.assertEqual(model["completion_tokens"], 20)
        self.assertEqual(model["prefill_tokens_per_second"], 40.0)
        names = {process["name"] for process in telemetry["processes"]}
        self.assertEqual(names, {"llama-server", "open-medical-scribe"})

    def test_the_transcript_comes_from_whisper_and_the_reply_is_kept(self):
        pipeline = self.pipeline()
        telemetry_directory = self.directory / "telemetry"
        audio = self.directory / "data" / "tiny" / "samples" / "a" / "audio.wav"
        with pipeline.open(telemetry_directory):
            pipeline.prepare("audio")
            result = pipeline.run(AudioFile(audio), self.directory / "out")
        size = audio.stat().st_size
        self.assertEqual(result.artifacts["transcript"].text, f"hello en {size} .wav")
        self.assertEqual(result.artifacts["note"].text, "S: a\nO: b\nA: c\nP: d")
        saved = json.loads((self.directory / "out" / REPLY_FILE).read_text())
        self.assertEqual(set(saved["replies"]), {"transcribe", "scribe"})
        timeline = pipeline.timeline([telemetry_directory], result.telemetry)
        self.assertEqual(
            [name for name, _, _ in timeline.windows], ["transcription", "note"]
        )

    def test_a_transcript_input_yields_only_a_note(self):
        result = self.run_transcript("hello a")
        self.assertEqual(result.status, "success")
        self.assertEqual(set(result.artifacts), {"note"})
        self.assertEqual(result.telemetry.phases[0].name, "note")

    def test_the_keyword_fallback_note_is_rejected(self):
        result = self.run_transcript("empty. The patient reports a cough.")
        self.assertEqual(result.status, "error")
        self.assertIn("keyword SOAP note", result.error)
        self.assertEqual(result.artifacts, {})
        saved = json.loads((self.directory / "out" / REPLY_FILE).read_text())
        self.assertTrue(saved["replies"]["scribe"]["noteDraft"].startswith("S: "))

    def test_raw_model_output_is_rejected(self):
        result = self.run_transcript("raw")
        self.assertEqual(result.status, "error")
        self.assertIn("wasn't JSON", result.error)

    def test_a_refused_request_is_a_failed_sample(self):
        result = self.run_transcript("refuse")
        self.assertEqual(result.status, "error")
        self.assertIn("answered 502: HTTP 500 from the model", result.error)
        self.assertEqual([phase.name for phase in result.telemetry.phases], ["note"])

    def test_a_mock_provider_stops_the_run_and_releases_both_servers(self):
        write_overrides = self.directory / "scribe" / "src" / "index.js"
        write_overrides.write_text(json.dumps({"noteProvider": "mock"}))
        pipeline = self.pipeline()
        with pipeline.open(self.directory / "telemetry"):
            with self.assertRaisesRegex(RuntimeError, "noteProvider is 'mock'"):
                pipeline.prepare("audio")
            processes = [pipeline._server.process, pipeline._llama.process]
        self.assertTrue(all(process.poll() is not None for process in processes))
        self.assertIsNone(pipeline._server)

    def test_closing_stops_every_process(self):
        pipeline = self.pipeline()
        with pipeline.open(self.directory / "telemetry"):
            pipeline.prepare("audio")
            processes = [pipeline._server.process, pipeline._llama.process]
            self.assertTrue(all(process.poll() is None for process in processes))
        self.assertTrue(all(process.poll() is not None for process in processes))


class WhisperCommandTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        write_fakes(self.directory)

    def command(self, audio: bytes, mime_type: str) -> subprocess.CompletedProcess:
        """Run the command as Open Medical Scribe does, audio on stdin."""
        return subprocess.run(
            [
                sys.executable,
                "-I",
                str(WHISPER_SCRIPT),
                str(self.directory / "bin" / "whisper-cli"),
                "-l",
                "en",
            ],
            input=audio,
            capture_output=True,
            env=dict(os.environ, AUDIO_MIME_TYPE=mime_type),
            check=False,
        )

    def test_suffixes_follow_the_mime_type(self):
        self.assertEqual(audio_suffix("audio/mpeg"), ".mp3")
        self.assertEqual(audio_suffix("audio/wav"), ".wav")
        self.assertEqual(audio_suffix("application/octet-stream"), ".wav")

    def test_the_audio_reaches_whisper_cli_as_a_file(self):
        result = self.command(b"RIFF", "audio/flac")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.decode().strip(), "hello en 4 .flac")

    def test_empty_input_fails(self):
        result = self.command(b"", "audio/wav")
        self.assertEqual(result.returncode, 2)


class ReplyTests(unittest.TestCase):
    def test_the_keyword_note_matches_the_formatter(self):
        transcript = (
            "The patient reports a cough. Vitals are normal! Likely a cold. "
            "We will follow up? Thanks."
        )
        self.assertEqual(
            keyword_soap_note(transcript),
            "S: The patient reports a cough.\n"
            "O: Vitals are normal!\n"
            "A: Likely a cold.\n"
            "P: We will follow up?",
        )
        self.assertTrue(keyword_soap_note("Hello.").endswith("clinician confirmation."))

    def test_another_transcription_provider_is_rejected(self):
        with self.assertRaisesRegex(replies_module.RejectedOutput, "mock"):
            replies_module.transcript_from({"provider": "mock", "transcript": "hi"})


class TelemetryTests(unittest.TestCase):
    def test_children_memory_is_counted(self):
        child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
        self.addCleanup(child.wait)
        self.addCleanup(child.kill)
        self.assertGreater(_children_rss(psutil.Process()), 0)

    def test_counters_wait_for_an_abandoned_request(self):
        class BusyServer:
            """Reports a request in progress for its first two reads."""

            def __init__(self):
                """Start with no reads."""
                self.reads = 0

            def counters(self):
                """Count reads, and stay busy until the third."""
                self.reads += 1
                busy = 1.0 if self.reads < 3 else 0.0
                return {"requests_processing": busy, "tokens_predicted_total": 1.0}

        server = BusyServer()
        self.assertEqual(idle_counters(server)["requests_processing"], 0.0)
        self.assertEqual(server.reads, 3)


@unittest.skipUnless(
    REAL_CHECKOUT.is_dir(), "No checkout in vendor/open-medical-scribe"
)
class CheckoutTests(unittest.TestCase):
    """Check, without running Node, the code the pipeline and its docs rely on."""

    def source(self, name: str) -> str:
        """Read one of Open Medical Scribe's source files."""
        return (REAL_CHECKOUT / name).read_text(encoding="utf-8")

    def test_every_variable_the_pipeline_sets_is_read(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        directory = Path(temporary.name)
        write_fakes(directory)
        pipeline = OpenMedicalScribePipeline(
            base_directory=directory,
            scribe_directory="scribe",
            llama_server="bin/llama-server",
            note_model="models/Fake-Note-Q8_0.gguf",
            whisper_cli="bin/whisper-cli",
            whisper_model="models/ggml-fake.bin",
            node="bin/node",
        )
        pipeline._telemetry_directory = directory / "telemetry"
        pipeline._state_directory = directory / "state"
        with mock.patch.dict(os.environ, {}, clear=True):
            environment = pipeline._server_environment("http://127.0.0.1:1")
        config = self.source("src/config.js")
        for name in environment:
            self.assertIn(f"env.{name}", config, name)

    def test_the_openai_provider_sends_the_reported_request(self):
        text = self.source("src/providers/note/openAiProvider.js")
        self.assertIn("temperature: 0.2", text)
        self.assertIn('response_format: { type: "json_object" }', text)
        self.assertNotIn("max_tokens", text)
        self.assertIn(replies_module._NON_JSON_WARNING, text)
        self.assertIn("timeoutMs = 60000", self.source("src/providers/shared/http.js"))

    def test_the_fallbacks_the_pipeline_rejects_exist(self):
        whisper = self.source("src/providers/transcription/whisperCppProvider.js")
        self.assertIn(replies_module._EMPTY_TRANSCRIPTION, whisper)
        formatter = self.source("src/services/soapFormatter.js")
        for keywords in replies_module._SOAP_KEYWORDS.values():
            listed = ", ".join(f'"{keyword}"' for keyword in keywords)
            self.assertIn(f"[{listed}]", formatter)
        for placeholder in replies_module._SOAP_PLACEHOLDERS.values():
            self.assertIn(placeholder, formatter)
        self.assertIn("/(?<=[.!?])\\s+/", formatter)
