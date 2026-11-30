# Adding a pipeline

A pipeline is anything that turns audio or a transcript into artifacts. To evaluate
yours, implement `Pipeline` from `scribe_eval.pipelines.base` and name it in an
experiment. Datasets, metrics, resume, and reports then work as they are.

```python
class Pipeline(Protocol):
    def describe(self) -> dict: ...                 # effective config, with a "name"
    def produces(self, input_kind) -> set: ...      # what it makes from this input
    def open(self, telemetry_directory): ...        # holds resources; may run per sample
    def prepare(self, input_kind) -> dict: ...      # load models, return load times
    def run(self, source, output_directory) -> PipelineResult: ...
    def timeline(self, telemetry_directories, telemetry) -> Timeline: ...
```

Constructing a pipeline must be cheap: validation needs it before any model loads. It
receives `base_directory` and the settings from the `[pipeline]` table as keyword
arguments.

```toml
[pipeline]
type = "my_scribe.evaluation:MyPipeline"  # or a built-in name, like "scribnic"
model = "large"                           # anything else goes to your constructor
```

## What `run` returns

```python
PipelineResult(
    status="success",
    artifacts={"transcript": transcript, "note": note},
    telemetry=SampleTelemetry(phases=(Phase("note", 12.3),)),
)
```

- Convert to and from `scribe_eval.artifacts`. Keep your own types inside your code.
- Return only what you produced, never the input.
- A failure is a result: return `status="error"` with the artifacts you have and the
  message. Exceptions are for things that should stop the whole run.
- `output_directory` is yours for anything worth keeping.

## Telemetry

Everything is optional. The harness always measures `wall_seconds` itself, so time
comparisons work with no effort. Fill in more to unlock more metrics:

| Field | Unlocks |
| --- | --- |
| `phases` | `phase_seconds` and the time chart |
| `processes`, `peak_rss_bytes` | Memory and CPU metrics |
| `models` | Tokens and tokens per second |
| `Phase.device` | Where each phase actually ran |

Use the shared phase names so runs compare: `transcription`, `note`, and `prefill` and
`generation` with `parent="note"`.

`timeline` feeds the report's memory chart. Return an empty `Timeline()` if you have
nothing. Traces and metrics written as OTLP JSONL to `telemetry_directory` also get
summarized in `results.json`, whatever exported them.

## Rules

- `open` can run once per sample, so closing must release everything. Anything left
  running would break isolation.
- Your package is imported only by your implementation. Built-ins live in
  `src/scribe_eval/pipelines/` and are optional extras.
- A resumed run must `describe` itself identically, or resuming is refused.

`pipelines/scribnic/` is a complete example, and `FakePipeline` in `tests/helpers.py`
is the minimal one.

## Berta AI Scribe

`type = "berta"` evaluates [Berta AI Scribe](https://github.com/phairlab/berta-ai-scribe)
(Apache-2.0) through its own tasks: `transcribe_audio` with its WhisperX service, and
`generate_note` with its plain-text note prompt, its default `Full Visit` note type,
and its llama.cpp adapter. Berta has no diarization, so it makes a transcript and a
note.

### Setup

Berta runs from a checkout of the [fork](https://github.com/eljoserass/berta-ai-scribe)
in its own Python 3.11 environment. The note model is the one Scribnic's English
workflow uses, so a Scribnic checkout must sit next to this repository.

```bash
scripts/setup_berta.sh               # BERTA_DIR, SCRIBNIC_DIR, BERTA_TORCH_BACKEND
uv run scribe-eval run experiments/primock57/berta_smoke.toml
```

The script needs `uv`, `ffmpeg`, and `git`, on Linux or macOS on Apple Silicon. It:

1. Clones the fork into `../berta-ai-scribe` unless `BERTA_DIR` points to one.
2. Creates `web-api/.venv` there with Python 3.11 and installs Berta's
   `requirements.txt`, with CPU PyTorch by default.
3. Downloads faster-whisper `small`.
4. Finds the Prism llama-server and `Ternary-Bonsai-2-2B-PQ2_0.gguf` in Scribnic's
   cache, running `scribnic setup --workflow bonsai_note` if they are missing.
5. Links Berta's `web-api`, llama-server, and the model in `vendor/berta/`, which
   the experiments use, and converts PriMock57 unless it already is.

### Settings

| Setting | Default | Meaning |
| --- | --- | --- |
| `berta_directory` | required | Berta's `web-api` directory |
| `llama_server` | required | llama-server binary for the note model |
| `note_model` | required | GGUF file; served under its file name |
| `python` | `.venv/bin/python` in `berta_directory` | Berta's interpreter |
| `whisper_model` | `small` | faster-whisper model for Berta's WhisperX service |
| `whisper_compute_type` | `float32` | CTranslate2 compute type; Berta's own is `float32` |
| `whisper_device` | `cpu` | Berta's `WHISPERX_DEVICE`: `cpu`, `cuda`, or `cuda:N` |
| `note_type` | `Full Visit` | One of Berta's built-in note types |

Relative paths start at the experiment's directory. `describe()` records them
resolved, with Berta's commit, both models, and llama-server's arguments.

### How it runs

Berta can't share scribe_eval's process, so it has no extra here. It configures its
services when `app.config.ai` is imported, as module globals, so a model loaded in
the harness would stay loaded after `close`. It reads prompts through paths that must
be relative to `web-api`. Its pins (`pydantic==2.9.2`, `whisperx`, `torch~=2.8`)
resolve on Python 3.12 but not on 3.15, which scribe_eval supports and CI tests.

Instead, `prepare` starts two processes, and the end of `open` stops both:

- **llama-server** on a free loopback port, with its log in the telemetry directory.
- **Berta's worker**, `pipelines/berta/worker.py`, run by Berta's Python in
  `web-api`. It sets Berta's settings through the environment, imports Berta once,
  and answers one JSON line per sample over stdin and stdout. Its stderr goes to
  `berta-worker.log` in the telemetry directory.

The worker changes one thing in Berta: its WhisperX service hardcodes `large-v3` and
`float32`, and the worker replaces those two values before the service is built. It
transcribes as Berta's web app does: the recording is converted to MP3 at Berta's
default 96 kbit/s, as on upload, then transcribed. That conversion counts in the
`transcription` phase. Berta's recordings folder and database file point to a
temporary directory, so its checkout isn't written to. Model downloads are off
(`HF_HUB_OFFLINE=1`), and no cloud service is configured; Berta still reads
`web-api/.env`, but the settings the pipeline sets take precedence.

A failed task is a result: the worker reports the error with the transcript it
already has. If a process dies, that sample fails and the next one stops the run;
`resume --retry-errors` starts them again.

Telemetry has `transcription` and `note` from the worker, and `prefill` and
`generation` from llama-server's counters before and after each sample. Tokens come
from Berta's reply. Memory and CPU of both processes are sampled every 0.25 s and
saved for the report's chart in `berta-timeline.jsonl`. Each sample's
`pipeline/berta.json` keeps the worker's reply.

### Compared with Scribnic

`experiments/primock57/berta_*.toml` borrow Scribnic's models: Whisper small for transcription,
and the same note model on the same llama-server build and options. That makes them a
hybrid. They are not Berta out of the box, whose defaults are Parakeet MLX for
transcription and `llama3.1:8b` through Ollama for notes. Nor are they a controlled
comparison: the speech runtime, sampling, and limits differ, as below.

| | Scribnic `whisper_small_bonsai_en` | Berta |
| --- | --- | --- |
| Speech runtime | whisper.cpp, `small` q8_0 | WhisperX 3.8.6, faster-whisper 1.2.1, `small` float32, Pyannote VAD, batch size 1 on CPU, 4 threads |
| Language | `en` | Detected from the first 30 s |
| Audio | WAV as prepared | MP3 at 96 kbit/s first |
| Note prompt | `soap_en.md`: four SOAP sections, at most 250 words | Plain-text system prompt and `Full Visit`: an emergency department note with chief complaint, history, exam, and impression and plan |
| Note model | Ternary-Bonsai-2-2B-PQ2_0, Prism llama-server b10787 | Same |
| Server | 8192 context, 1 slot, 6 threads, offload on macOS only, no prompt cache, no thinking | Same |
| Sampling | Temperature 0, Prism's profile (top-p 0.8, top-k 20, presence penalty 1.5, seed 42), 768 tokens | Temperature 0 and 4096 tokens, set in Berta's adapter; server defaults otherwise |
| Long input | Refused above 12,000 characters | Sent whole |
| Output checks | Truncated or thinking output fails | None |

Notes from the two pipelines don't share a template, so reference-note metrics
compare the scribes as a whole, prompt included.

### Limits

- Berta's plain-text prompt appends the context field after the transcript. Its web
  app sends none, so the prompt ends with the word `None`, as in Berta.
- Berta's built-in note types are stored as Markdown in its database. Plain text is
  a per-note-type option in Berta, and the pipeline always uses it, since Markdown
  symbols would count in overlap metrics. Nothing is stripped from the output.
- Transcripts are one string, with no segments or times. A diarized input loses its
  speakers, as Berta's own transcripts have none.
- WhisperX runs on CPU on macOS: CTranslate2 has no Metal backend.
- A worker hang has no timeout. Berta's llama.cpp adapter gives up after 300 s.
- The setup leans on Scribnic: `scripts/setup_berta.sh` takes llama-server and the
  Bonsai GGUF from Scribnic's cache, and runs `scribnic setup` when they are missing.
- The pipeline always starts its own worker and llama-server. An already running Berta
  or LLM server can't be used; it would also leave its memory out of the telemetry.

### Verified

On Linux (WSL2, x86_64, CPU), `experiments/primock57/berta_smoke.toml` ran end to end on
`day1_consultation01` and `day1_consultation03`, with Berta 0.6.0 at commit
`87fe138`, WhisperX 3.8.6, and Prism llama-server b10787. Both succeeded, and a second
run gave the same transcripts and notes. Without other load on the machine:

| Consultation | Time | Transcription | Note | WER | Note words |
| --- | --- | --- | --- | --- | --- |
| `day1_consultation01` | 138.6 s | 115.9 s | 22.6 s | 0.176 | 106 |
| `day1_consultation03` | 151.1 s | 126.6 s | 24.5 s | 0.175 | 111 |

Peak memory of both processes together was 3.0 GB.

On macOS 15.6 (Mac Studio, M3 Ultra), `experiments/primock57/berta_full.toml` ran all 57
consultations with no failed rows: 179 s per consultation, 176 s of it transcription on
CPU; global WER 0.172; peak memory 6.7 GB. Four notes ran past 1,000 words (at most
2,674), repeating plan lines until the 4,096-token limit, and one listed dialysis and
an orthopedics follow-up that the consultation doesn't mention. Berta accepts these
notes, so no failure rows flag them.

## Open Medical Scribe

`type = "open_medical_scribe"` evaluates
[Open Medical Scribe](https://github.com/BirgerMoell/open-medical-scribe) (MIT) through
its own server: `POST /v1/transcribe` with its whisper.cpp provider, then
`POST /v1/encounters/scribe` with its OpenAI-compatible note provider, its English
`soap` note style, and its `primary-care` specialty. It has no diarization in the
batch path, so it makes a transcript and a note.

### Setup

Open Medical Scribe is a Node.js server, so Node 22 or newer must be on PATH. The
models are the ones Scribnic's English workflow uses, so a Scribnic checkout must sit
next to this repository.

```bash
scripts/setup_open_medical_scribe.sh   # OPEN_MEDICAL_SCRIBE_DIR, SCRIBNIC_DIR
uv run scribe-eval run experiments/primock57/open_medical_scribe_smoke.toml
```

The script needs `uv`, `git`, `node`, `npm`, and `cmake`, on Linux or macOS on Apple
Silicon. It:

1. Clones Open Medical Scribe into `../open-medical-scribe` at the tested commit,
   `559b1e5`, unless `OPEN_MEDICAL_SCRIBE_DIR` points to a checkout.
2. Installs its runtime dependencies with `npm ci --omit=dev --ignore-scripts`. No
   Electron, and no install scripts: the pipeline never loads transformers.js, and
   ONNX Runtime's script downloads CUDA binaries on Linux.
3. Finds the Prism llama-server, `Ternary-Bonsai-2-2B-PQ2_0.gguf`, whisper.cpp, and
   `ggml-small-q8_0.bin` in Scribnic's cache, running
   `scribnic setup --workflow whisper_small_q8_0_bonsai` if any is missing.
4. Builds `whisper-cli` in Scribnic's whisper.cpp tree if it isn't there.
5. Links all of them in `vendor/open-medical-scribe/`, which the experiments use, and
   converts PriMock57 unless it already is.

### Settings

| Setting | Default | Meaning |
| --- | --- | --- |
| `scribe_directory` | required | The Open Medical Scribe checkout, with `node_modules` |
| `llama_server` | required | llama-server binary for the note model |
| `note_model` | required | GGUF file; served under its file name |
| `whisper_cli` | required | whisper.cpp's `whisper-cli` |
| `whisper_model` | required | ggml Whisper model |
| `node` | `node` | Node.js, on PATH or as a path |
| `language` | `en` | Spoken language, for whisper.cpp and both requests |
| `note_style` | `soap` | `soap`, `hp`, `progress`, `dap`, `procedure`, or `journal`; Open Medical Scribe's own default is the Swedish `journal` |
| `specialty` | `primary-care` | Named in its prompt |
| `phi_redaction` | `basic` | Its `PHI_REDACTION_MODE`: `basic` or `off` |
| `transcription_timeout_seconds` | `1800` | Its limit on the whisper.cpp command; its own default is 120 s |

Relative paths start at the experiment's directory. `describe()` records them
resolved, with the checkout's commit, the transcription command, the note request's
fixed values, and llama-server's arguments.

### How it runs

`prepare` starts two processes, and the end of `open` stops both:

- **llama-server** on a free loopback port, as for Berta, with its log in the
  telemetry directory.
- **Open Medical Scribe's server**, `node src/index.js`, in a temporary working
  directory, so it reads no `.env` and writes nothing into its checkout. Its
  environment starts empty apart from `PATH`, `HOME`, `LANG`, and `TMPDIR`: no API key
  or provider setting from the caller's shell reaches it. The pipeline sets
  `TRANSCRIPTION_PROVIDER=whisper.cpp`, `NOTE_PROVIDER=openai` with
  `OPENAI_BASE_URL` at llama-server, the note style, specialty, and redaction mode,
  turns off the web UI and settings writes, and points `AUDIT_LOG_FILE` at the
  telemetry directory. Its output goes to `open-medical-scribe.log` there.

The server's default `SCRIBE_MODE=hybrid` uses mock providers, which return canned
text. So after it starts, the pipeline reads `/v1/settings` and stops the run unless
both providers, the note endpoint, and redaction are what it set.

Each sample is two requests, so the phases are timed apart:

1. `/v1/transcribe` with the WAV as base64 JSON. The server runs its
   `WHISPER_LOCAL_COMMAND`, which is `pipelines/open_medical_scribe/whisper_command.py`
   under scribe_eval's Python. That writes the audio to a temporary file and runs
   `whisper-cli -l en -t 6 -bs 5 -bo 5 -nt -np`, with `-ng` off macOS. whisper-cli
   reading stdin itself (`-f -`) dropped the start of a recording in a check and
   printed nothing under Node; Open Medical Scribe's own `scripts/whisper-local.sh`
   also uses a file.
2. `/v1/encounters/scribe` with the transcript, `noteStyle`, `specialty`, and
   `language`. Its web app sends audio straight to this route; the note sees the
   same transcript either way.

Open Medical Scribe falls back quietly when a provider gives it nothing usable. The
pipeline fails the sample instead, keeping the answer:

- An empty transcript, which the server replaces with a bracketed placeholder.
- A model answer that isn't JSON, which the server passes through raw with a warning.
- A model answer without `noteText`, for which the server builds a SOAP note from
  transcript sentences containing keywords such as "reports" or "plan". The pipeline
  rebuilds that note from the transcript and fails the sample if they match.

A refused request is a result too: the server's error message becomes the sample's
error. If a process dies, that sample fails and the next one stops the run.

Telemetry has `transcription` and `note`, timed around each request, and `prefill`
and `generation` from llama-server's counters before and after each sample. Completion
tokens come from the same counters. Open Medical Scribe drops the model's usage, so
prompt tokens are unknown. Memory and CPU of both processes are sampled every 0.25 s,
and the server's memory includes the whisper-cli it runs; they are saved for the
report's chart in `open-medical-scribe-timeline.jsonl`. Each sample's
`pipeline/open-medical-scribe.json` keeps both answers, including the prompt the
server sent and its redaction summary.

### Compared with Scribnic

`experiments/primock57/open_medical_scribe_*.toml` borrow Scribnic's models, like the
Berta experiments: a hybrid, not Open Medical Scribe out of the box, whose defaults are
mock providers, or KB-Whisper and Swedish journal notes once configured.

| | Scribnic `whisper_small_bonsai_en` | Open Medical Scribe |
| --- | --- | --- |
| Speech runtime | whisper.cpp v1.9.5 server, `small` q8_0, beam 5, best of 5 | whisper.cpp v1.9.5 `whisper-cli`, same model and decoding, one process per request, so the model loads each time |
| Language | `en` | `en` |
| Audio | WAV as prepared | Same WAV, as base64 JSON |
| Note prompt | `soap_en.md`: four SOAP sections, at most 250 words | Its `soap` style: strict JSON with `noteText`, `sections`, `codingHints`, `followUpQuestions`, and `warnings`; `noteText` prefixed `S:`, `O:`, `A:`, `P:`; transcript inside a JSON payload |
| Note model | Ternary-Bonsai-2-2B-PQ2_0, Prism llama-server b10787 | Same |
| Server | 8192 context, 1 slot, 6 threads, offload on macOS only, no prompt cache, no thinking | Same |
| Sampling | Temperature 0, Prism's profile (top-p 0.8, top-k 20, presence penalty 1.5, seed 42), 768 tokens | Temperature 0.2 and JSON mode, set in its OpenAI provider; no token limit; server defaults otherwise |
| Long input | Refused above 12,000 characters | Sent whole |
| Note time limit | 120 s, Scribnic's `llama_cpp_prism` timeout | 60 s, fixed in its HTTP helper |
| Before the model | Nothing | Regular-expression redaction of phone numbers, SSNs, emails, dates of birth, and record numbers |
| Output checks | Truncated or thinking output fails | Raw and fallback notes fail, in this pipeline |

Notes from the two pipelines don't share a template, so reference-note metrics
compare the scribes as a whole, prompt included.

### Limits

- The server listens on every interface, which it doesn't let callers change. Each
  start makes a new bearer token, and requests without it are refused.
- whisper-cli loads Whisper for every request; that load counts in `transcription`.
- Redaction is on by default, as Open Medical Scribe applies it to any
  OpenAI-compatible provider, even a local one. It can change numbers in the
  transcript the note model sees. `phi_redaction = "off"` turns it off.
- A note request that takes longer than 60 s fails in the server. The limit isn't
  configurable, and on a loaded CPU it fails consultations; see Verified.
- The note scored is `noteDraft`, the server's draft. With Bonsai it was one
  paragraph; the SOAP sections the model also returned are kept in the answer, not
  scored.
- Only the batch routes run. The streaming route, `/v1/stream`, and the diarization
  sidecar aren't evaluated; the streaming provider stays `mock-stream`, unused.
- Its CLIs, `scribe-note` and `scribe-transcribe`, call the providers directly,
  without redaction or fallbacks, so they aren't what the app runs.
- Transcripts are one string, with no segments or times. A diarized input loses its
  speakers.
- The pipeline always starts its own server and llama-server. A running instance
  can't be used.
- `LlamaServer`, `ProcessSampler`, and a few helpers come from the Berta pipeline
  until both use a shared module.

### Verified

On Linux (WSL2, x86_64, CPU), `experiments/primock57/open_medical_scribe_smoke.toml`
ran end to end twice on `day1_consultation01` and `day1_consultation03`, with Open
Medical Scribe at commit `559b1e5`, Node v26.13.1, whisper.cpp v1.9.5, and Prism
llama-server b10787. Another job kept the machine loaded throughout (load average
about 28 on 24 threads), so these times are slower than the machine's:

| Run | Consultation | Status | Transcription | Note | Prefill | Note tokens | WER | Note words |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | `day1_consultation01` | Failed at 60 s | 292.3 s | 60.1 s | 25.3 s, 69 tokens/s | 418 | 0.178 | — |
| 1 | `day1_consultation03` | Ok | 352.6 s | 55.2 s | 25.9 s, 75 tokens/s | 355 | 0.179 | 62 |
| 2 | `day1_consultation01` | Ok | 222.9 s | 59.1 s | 27.3 s, 64 tokens/s | 373 | 0.178 | 76 |
| 2 | `day1_consultation03` | Failed at 60 s | 347.6 s | 60.0 s | 28.3 s, 68 tokens/s | 375 | 0.179 | — |

Run 1's token counts come from the llama-server log: before the pipeline waited for
llama-server to go idle, the abandoned note's tokens counted in the next sample, which
is why it waits now. Run 2 is from the telemetry. Each failed sample is the server's
own `This operation was aborted` at its 60 s limit, and keeps its transcript. Without
the other load, a short request ran at 144 prompt tokens/s and 38 generated tokens/s,
which puts these notes near 25 s; that is an estimate, not a measured run.

Peak memory of both processes together, whisper-cli included, was 2.3 GB. Both
successful notes were one paragraph, not `S:`, `O:`, `A:`, and `P:` lines: Bonsai put
the SOAP split in `sections`, which isn't scored. Neither was a keyword fallback or raw
text, and the server reported no redaction for either.

`scripts/setup_open_medical_scribe.sh` ran on the same machine, with every model and
whisper-cli already in Scribnic's cache. Not verified: its download and whisper-cli
build steps, macOS, the full run, note styles other than `soap`, and other languages.
