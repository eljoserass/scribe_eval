"""Check the OpenScribe pipeline with a fake OpenScribe and a fake llama-server.

The fakes run as real processes, so these tests cover process ownership, the
bridge's protocol, the settings each process receives, and telemetry without Node,
OpenScribe, models, or a network. The checks of the real bridge against a compiled
OpenScribe checkout skip unless `vendor/openscribe/openscribe` and Node exist, which
`scripts/setup_openscribe.sh` provides.
"""

import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from scribe_eval import run_experiment
from scribe_eval.artifacts import AudioFile, Transcript
from scribe_eval.pipelines import create_pipeline
from scribe_eval.pipelines.openscribe import OpenScribePipeline
from scribe_eval.pipelines.openscribe.pipeline import BRIDGE_SCRIPT
from scribe_eval.pipelines.openscribe.telemetry import note_timings
from scribe_eval.storage import read_jsonl

from .helpers import write_tiny_dataset

REAL_OPENSCRIBE = (
    Path(__file__).resolve().parents[1] / "vendor" / "openscribe" / "openscribe"
)
NODE = shutil.which("node")

# Answers like llama-server: /health, --version, and an OpenAI chat completion with
# usage and timings. The note text echoes the request, so tests can read it.
FAKE_LLAMA_SERVER = """
import json
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer

if "--version" in sys.argv:
    print("version: fake (build 1)")
    sys.exit(0)
port = int(sys.argv[sys.argv.index("--port") + 1])


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def reply(self, body):
        data = json.dumps(body).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self.reply({"status": "ok"})

    def do_POST(self):
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        note = {
            "path": self.path,
            "authorization": self.headers.get("Authorization", ""),
            "request": request,
        }
        self.reply(
            {
                "choices": [
                    {
                        "message": {"content": json.dumps(note)},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 100, "completion_tokens": 20},
                "timings": {
                    "prompt_n": 80,
                    "prompt_ms": 2000.0,
                    "predicted_n": 20,
                    "predicted_ms": 1000.0,
                },
            }
        )


HTTPServer(("127.0.0.1", port), Handler).serve_forever()
"""

# OpenScribe's scripts/whisper_server.py, faked: the same options and endpoints.
# A model named "broken" fails to load, as a missing model file would.
FAKE_WHISPER_SERVER = """
import json
import os
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer

argv = sys.argv
port = int(argv[argv.index("--port") + 1])
model = argv[argv.index("--model") + 1]
stage = "failed" if model == "broken" else "ready"
print("models dir", os.environ["OPENSCRIBE_WHISPER_MODELS_DIR"], flush=True)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def reply(self, body):
        data = json.dumps(body).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self.reply({"stage": stage, "model_size": model})

    def body(self):
        if "Content-Length" in self.headers:
            return self.rfile.read(int(self.headers["Content-Length"]))
        chunks = []
        while size := int(self.rfile.readline().strip(), 16):
            chunks.append(self.rfile.read(size))
            self.rfile.readline()
        self.rfile.readline()
        return b"".join(chunks)

    def do_POST(self):
        body = self.body()
        name = json.loads(body)["file"] if body.startswith(b"{") else "audio"
        self.reply({"text": f"hello {name}"})


HTTPServer(("127.0.0.1", port), Handler).serve_forever()
"""

# Stands in for `node bridge.cjs BUILD`: the same protocol and environment, using
# the fake servers. A transcript ending in "b" fails its note; "crash" kills it.
FAKE_BRIDGE = """
import json
import os
import sys
import time
import urllib.request
from pathlib import Path


def post(url, body, key=""):
    request = urllib.request.Request(
        url,
        json.dumps(body).encode(),
        {"Content-Type": "application/json", "Authorization": f"Bearer {key}"},
    )
    with urllib.request.urlopen(request) as response:
        return json.load(response)


build = Path(sys.argv[-1])
if (build / "fail-load").exists():
    print(json.dumps({"status": "failed", "error": "Cannot find module"}), flush=True)
    sys.exit(1)
leaked = sorted(
    name
    for name in os.environ
    if name.endswith("_API_KEY") and name != "NOTE_MODEL_API_KEY"
)
print(
    json.dumps(
        {
            "status": "ready",
            "load_seconds": 0.1,
            "openscribe_version": "0.0.fake",
            "prompt_version": "v-fake",
            "leaked_keys": leaked,
            "environment": {
                name: os.environ.get(name)
                for name in (
                    "TRANSCRIPTION_PROVIDER",
                    "WHISPER_LOCAL_MODEL",
                    "WHISPER_LANGUAGE",
                    "WHISPER_LOCAL_TIMEOUT_MS",
                    "NOTE_MODEL_PROVIDER",
                    "NOTE_MODEL_NAME",
                    "NOTE_MODEL_TIMEOUT_MS",
                    "SCRIBE_EVAL_VISIT_TYPE",
                    "SCRIBE_EVAL_NOTE_LENGTH",
                )
            },
        }
    ),
    flush=True,
)
for line in sys.stdin:
    request = json.loads(line)
    reply = {"status": "success"}
    transcript = request.get("transcript")
    if "audio" in request:
        name = Path(request["audio"]).parent.name
        transcript = post(os.environ["WHISPER_LOCAL_URL"], {"file": name})["text"]
        reply["transcription_seconds"] = 0.5
        reply["transcript"] = transcript
    if transcript == "crash":
        os._exit(3)
    if transcript.endswith("b"):
        reply.update(status="error", error="note_generation_error: Note rejected")
    else:
        completion = post(
            os.environ["NOTE_MODEL_BASE_URL"] + "/chat/completions",
            {"model": os.environ["NOTE_MODEL_NAME"], "transcript": transcript},
            os.environ["NOTE_MODEL_API_KEY"],
        )
        reply.update(
            note="## Subjective\\n" + transcript,
            note_seconds=3.0,
            prompt_tokens=completion["usage"]["prompt_tokens"],
            completion_tokens=completion["usage"]["completion_tokens"],
            finish_reason=completion["choices"][0]["finish_reason"],
            server_timings=completion["timings"],
        )
    print(json.dumps(reply), flush=True)
"""

EXPERIMENT = """
name = "tiny-openscribe"

[pipeline]
type = "openscribe"
openscribe_directory = "openscribe"
llama_server = "bin/llama-server"
note_model = "models/Fake-Note-Q8_0.gguf"
whisper_models_directory = "whisper-models"
whisper_model = "small-q8_0"
node = "bin/node"
python = "{python}"

[[datasets]]
name = "tiny"
split = "all"
input = "audio"
metrics = ["transcription", "note_format", "resources"]
"""


def _launcher(path: Path, script: Path) -> None:
    """Write an executable that runs a Python script with every argument."""
    path.write_text(
        f'#!/bin/sh\nexec "{sys.executable}" "{script}" "$@"\n', encoding="utf-8"
    )
    path.chmod(path.stat().st_mode | stat.S_IXUSR)


def write_fake_openscribe(directory: Path) -> None:
    """Write a fake OpenScribe checkout, Node, llama-server, and model files."""
    checkout = directory / "openscribe"
    note_core = checkout / "build/tests-dist/pipeline/note-core/src"
    note_core.mkdir(parents=True)
    (note_core / "note-generator.js").write_text("// fake\n", encoding="utf-8")
    (checkout / "scripts").mkdir()
    (checkout / "scripts/whisper_server.py").write_text(
        FAKE_WHISPER_SERVER, encoding="utf-8"
    )
    bin_directory = directory / "bin"
    bin_directory.mkdir()
    (bin_directory / "fake_llama_server.py").write_text(
        FAKE_LLAMA_SERVER, encoding="utf-8"
    )
    _launcher(bin_directory / "llama-server", bin_directory / "fake_llama_server.py")
    (bin_directory / "fake_bridge.py").write_text(FAKE_BRIDGE, encoding="utf-8")
    _launcher(bin_directory / "node", bin_directory / "fake_bridge.py")
    model = directory / "models" / "Fake-Note-Q8_0.gguf"
    model.parent.mkdir()
    model.write_bytes(b"GGUF")
    whisper = directory / "whisper-models" / "ggml-small-q8_0.bin"
    whisper.parent.mkdir()
    whisper.write_bytes(b"ggml")


class PipelineTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        write_fake_openscribe(self.directory)
        write_tiny_dataset(self.directory / "data" / "tiny", ["a", "b"])
        self.experiment = self.directory / "experiment.toml"
        self.experiment.write_text(
            EXPERIMENT.format(python=sys.executable), encoding="utf-8"
        )
        self.run_directory = self.directory / "run"

    def settings(self, **changes: object) -> dict[str, object]:
        """Point every path at the fakes, as an experiment's table would."""
        return {
            "openscribe_directory": "openscribe",
            "llama_server": "bin/llama-server",
            "note_model": "models/Fake-Note-Q8_0.gguf",
            "whisper_models_directory": "whisper-models",
            "node": "bin/node",
            "python": sys.executable,
            **changes,
        }

    def pipeline(self, **changes: object) -> OpenScribePipeline:
        """Build the real pipeline on the fakes."""
        return OpenScribePipeline(
            base_directory=self.directory, **self.settings(**changes)
        )

    def run_it(self) -> dict:
        """Run the experiment through the fake OpenScribe."""
        _, results = run_experiment(
            self.experiment,
            data_directory=self.directory / "data",
            run_directory=self.run_directory,
        )
        return results

    def rows(self) -> list[dict]:
        """Read predictions."""
        path = self.run_directory / "datasets" / "tiny" / "predictions.jsonl"
        return read_jsonl(path)

    def test_is_a_built_in_pipeline(self):
        pipeline = create_pipeline(
            "openscribe", self.settings(), base_directory=self.directory
        )
        self.assertIsInstance(pipeline, OpenScribePipeline)

    def test_missing_files_fail_before_anything_starts(self):
        with self.assertRaisesRegex(ValueError, "Whisper model"):
            self.pipeline(whisper_model="medium")
        shutil.rmtree(self.directory / "openscribe" / "build")
        with self.assertRaisesRegex(ValueError, "setup_openscribe"):
            self.pipeline()

    def test_settings_must_be_openscribe_options(self):
        with self.assertRaisesRegex(ValueError, "visit_type"):
            self.pipeline(visit_type="follow_up")
        with self.assertRaisesRegex(ValueError, "note_length"):
            self.pipeline(note_length="medium")

    def test_produces_excludes_the_input(self):
        pipeline = self.pipeline()
        self.assertEqual(pipeline.produces("audio"), {"transcript", "note"})
        self.assertEqual(pipeline.produces("diarized_transcript"), {"note"})
        with self.assertRaises(ValueError):
            pipeline.produces("note")

    def test_describe_reports_both_models_and_no_port(self):
        description = self.pipeline(visit_type="problem_visit").describe()
        self.assertEqual(description["transcription"]["model"], "small-q8_0")
        self.assertEqual(description["note"]["model"], "Fake-Note-Q8_0")
        self.assertEqual(description["note"]["visit_type"], "problem_visit")
        self.assertNotIn("--port", description["note"]["llama_server"])
        self.assertNotIn("--port", description["transcription"]["server"])

    def test_runs_openscribe_with_local_settings_only(self):
        with mock.patch.dict(os.environ, {"ANTHROPIC_API_KEY": "secret"}):
            self.run_it()
        startup = read_jsonl(self.run_directory / "startup.jsonl")[0]
        self.assertEqual(startup["leaked_keys"], [])
        self.assertEqual(startup["llama_server_version"], "fake (build 1)")
        self.assertEqual(
            startup["environment"],
            {
                "TRANSCRIPTION_PROVIDER": "whisper_local",
                "WHISPER_LOCAL_MODEL": "small-q8_0",
                "WHISPER_LANGUAGE": "en",
                "WHISPER_LOCAL_TIMEOUT_MS": "1800000",
                "NOTE_MODEL_PROVIDER": "llamacpp",
                "NOTE_MODEL_NAME": "Fake-Note-Q8_0",
                "NOTE_MODEL_TIMEOUT_MS": "600000",
                "SCRIBE_EVAL_VISIT_TYPE": "history_physical",
                "SCRIBE_EVAL_NOTE_LENGTH": "long",
            },
        )
        row = self.rows()[0]
        self.assertEqual(row["status"], "success")
        self.assertEqual(row["artifacts"], ["note", "transcript"])

    def test_failure_keeps_partial_artifacts(self):
        results = self.run_it()
        self.assertEqual(results["datasets"]["tiny"]["n_failed"], 1)
        failed = self.rows()[1]
        self.assertEqual(failed["error"], "note_generation_error: Note rejected")
        self.assertEqual(failed["artifacts"], ["transcript"])
        self.assertEqual(results["datasets"]["tiny"]["metrics"]["wer"]["n"], 2)

    def test_telemetry_uses_shared_phases_and_server_timings(self):
        self.run_it()
        telemetry = self.rows()[0]["telemetry"]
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
        self.assertEqual(telemetry["phases"][2]["seconds"], 2.0)
        model = telemetry["models"][0]
        self.assertEqual(model["prompt_tokens"], 100)
        self.assertEqual(model["prefill_tokens_per_second"], 40.0)
        names = {process["name"] for process in telemetry["processes"]}
        self.assertEqual(names, {"llama-server", "whisper-server", "openscribe-bridge"})
        self.assertGreater(telemetry["peak_rss_bytes"], 0)

    def test_closing_stops_every_process(self):
        pipeline = self.pipeline()
        with pipeline.open(self.directory / "telemetry"):
            pipeline.prepare("audio")
            processes = [
                pipeline._server.process,
                pipeline._whisper.process,
                pipeline._bridge.process,
            ]
            self.assertTrue(all(process.poll() is None for process in processes))
        self.assertTrue(all(process.poll() is not None for process in processes))

    def test_timeline_is_read_back_for_the_report(self):
        pipeline = self.pipeline()
        telemetry_directory = self.directory / "telemetry"
        audio = self.directory / "data" / "tiny" / "samples" / "a" / "audio.wav"
        with pipeline.open(telemetry_directory):
            pipeline.prepare("audio")
            result = pipeline.run(AudioFile(audio), self.directory / "out")
        timeline = pipeline.timeline([telemetry_directory], result.telemetry)
        self.assertEqual(
            [name for name, _, _ in timeline.windows], ["transcription", "note"]
        )
        saved = json.loads((self.directory / "out" / "openscribe.json").read_text())
        self.assertEqual(saved["transcript"], "hello a")
        self.assertEqual(saved["finish_reason"], "stop")
        log = (telemetry_directory / "whisper-server.log").read_text()
        self.assertIn(str(self.directory / "whisper-models"), log)

    def test_a_transcript_input_yields_only_a_note(self):
        pipeline = self.pipeline()
        with pipeline.open(self.directory / "telemetry"):
            pipeline.prepare("transcript")
            result = pipeline.run(
                Transcript.from_text("hello a"), self.directory / "out"
            )
        self.assertEqual(set(result.artifacts), {"note"})
        self.assertEqual([phase.name for phase in result.telemetry.phases][0], "note")

    def test_a_dead_bridge_fails_its_sample_then_stops_the_run(self):
        pipeline = self.pipeline()
        with pipeline.open(self.directory / "telemetry"):
            pipeline.prepare("transcript")
            result = pipeline.run(Transcript.from_text("crash"), self.directory / "a")
            self.assertEqual(result.status, "error")
            self.assertIn("exited with code 3", result.error)
            with self.assertRaisesRegex(RuntimeError, "stopped"):
                pipeline.run(Transcript.from_text("hello"), self.directory / "b")

    def test_a_bridge_load_failure_releases_both_servers(self):
        build = self.directory / "openscribe" / "build" / "tests-dist"
        (build / "fail-load").write_text("", encoding="utf-8")
        pipeline = self.pipeline()
        with pipeline.open(self.directory / "telemetry"):
            with self.assertRaisesRegex(RuntimeError, "Cannot find module"):
                pipeline.prepare("audio")
            self.assertIsNone(pipeline._bridge)
        self.assertIsNone(pipeline._whisper)
        self.assertIsNone(pipeline._server)

    def test_a_whisper_load_failure_stops_the_run(self):
        whisper = self.directory / "whisper-models" / "ggml-broken.bin"
        whisper.write_bytes(b"ggml")
        pipeline = self.pipeline(whisper_model="broken")
        with pipeline.open(self.directory / "telemetry"):
            with self.assertRaisesRegex(RuntimeError, "failed to load its model"):
                pipeline.prepare("audio")
            self.assertIsNone(pipeline._whisper)
        self.assertIsNone(pipeline._server)


class TelemetryTests(unittest.TestCase):
    def test_note_timings_come_from_the_server_reply(self):
        timings = note_timings(
            {"prompt_n": 100, "prompt_ms": 2000, "predicted_n": 20, "predicted_ms": 500}
        )
        self.assertEqual(timings.prefill_seconds, 2.0)
        self.assertEqual(timings.prefill_tokens_per_second, 50.0)
        self.assertEqual(timings.generation_tokens_per_second, 40.0)
        self.assertIsNone(note_timings(None))
        self.assertIsNone(note_timings({"prompt_n": 1}))


@unittest.skipUnless(
    (REAL_OPENSCRIBE / "build" / "tests-dist").is_dir() and NODE,
    "No compiled OpenScribe in vendor/openscribe, or no Node",
)
class OpenScribeBridgeTests(unittest.TestCase):
    """Run the real bridge on OpenScribe's compiled packages, against the fakes."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        write_fake_openscribe(self.directory)
        write_tiny_dataset(self.directory / "data" / "tiny", ["a"])
        self.audio = self.directory / "data" / "tiny" / "samples" / "a" / "audio.wav"

    def pipeline(self, **changes: object) -> OpenScribePipeline:
        """Use the real checkout's build and Node, with the fake servers."""
        pipeline = OpenScribePipeline(
            base_directory=self.directory,
            openscribe_directory="openscribe",
            llama_server="bin/llama-server",
            note_model="models/Fake-Note-Q8_0.gguf",
            whisper_models_directory="whisper-models",
            node=NODE,
            python=sys.executable,
            **changes,
        )
        pipeline.openscribe_directory = REAL_OPENSCRIBE.resolve()
        pipeline.build_directory = pipeline.openscribe_directory / "build/tests-dist"
        return pipeline

    def run_audio(self, **changes: object) -> tuple[dict, dict]:
        """Transcribe and write a note; return the reply and the note request."""
        pipeline = self.pipeline(**changes)
        with pipeline.open(self.directory / "telemetry"):
            ready = pipeline.prepare("audio")
            pipeline.run(AudioFile(self.audio), self.directory / "out")
        reply = json.loads((self.directory / "out" / "openscribe.json").read_text())
        return ready, reply

    def test_openscribe_transcribes_then_writes_its_note(self):
        ready, reply = self.run_audio(visit_type="problem_visit")
        self.assertEqual(ready["transcription_provider"], "whisper_local")
        self.assertEqual(ready["template_id"], "soap")
        self.assertEqual(reply["status"], "success", reply.get("error"))
        self.assertEqual(reply["transcript"], "hello audio")
        self.assertEqual(reply["prompt_tokens"], 100)
        self.assertEqual(reply["finish_reason"], "stop")
        sent = json.loads(reply["note"])
        self.assertEqual(sent["path"], "/v1/chat/completions")
        request = sent["request"]
        self.assertEqual(request["model"], "Fake-Note-Q8_0")
        self.assertEqual(request["max_tokens"], 4096)
        self.assertNotIn("temperature", request)
        system = request["messages"][0]["content"]
        self.assertIn("# SOAP Note", system)
        self.assertIn("hello audio", request["messages"][1]["content"])

    def test_the_default_visit_type_uses_history_and_physical(self):
        _, reply = self.run_audio()
        system = json.loads(reply["note"])["request"]["messages"][0]["content"]
        self.assertIn("# History and Physical", system)
        self.assertIn("NOTE LENGTH: COMPREHENSIVE", system)

    def test_the_bridge_refuses_a_remote_note_model(self):
        environment = os.environ | {
            "TRANSCRIPTION_PROVIDER": "whisper_local",
            "WHISPER_LOCAL_URL": "http://127.0.0.1:1/v1/audio/transcriptions",
            "NOTE_MODEL_PROVIDER": "openai",
            "NOTE_MODEL_NAME": "gpt",
            "NOTE_MODEL_API_KEY": "x",
        }
        result = subprocess.run(
            [NODE, str(BRIDGE_SCRIPT), str(REAL_OPENSCRIBE / "build" / "tests-dist")],
            cwd=REAL_OPENSCRIBE,
            env=environment,
            input="",
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        message = json.loads(result.stdout.splitlines()[0])
        self.assertEqual(message["status"], "failed")
        self.assertIn("loopback", message["error"])
