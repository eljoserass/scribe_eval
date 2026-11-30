// Run OpenScribe's own transcription client and note generator for scribe_eval.
//
// OpenScribePipeline starts this script with Node, in OpenScribe's checkout, and
// passes the directory of OpenScribe's compiled packages (`pnpm build:test`) as the
// only argument. OpenScribe's settings come from the environment, as its web app
// reads them: TRANSCRIPTION_PROVIDER, WHISPER_LOCAL_*, and NOTE_MODEL_*.
//
// The protocol is one JSON object per line. The first line on stdout is either
// {"status": "ready", ...} or {"status": "failed", "error": ...}. Each request on
// stdin, {"audio": path} or {"transcript": text}, gets one reply. The bridge exits
// when stdin closes. Anything OpenScribe prints goes to stderr.
//
// The bridge changes nothing in OpenScribe. It wraps `fetch` only to read the
// token counts and finish reason of the note model's reply, which OpenScribe
// discards; the request itself is sent unchanged.

"use strict"

const fs = require("node:fs")
const path = require("node:path")
const readline = require("node:readline")
const { performance } = require("node:perf_hooks")

// Keep stdout for replies: OpenScribe and its libraries log with console.*.
const protocol = process.stdout
console.log = console.error
console.info = console.error
console.debug = console.error

// The visit types of OpenScribe's new-encounter form, and the template each picks.
// Copied from apps/web/src/app/page.tsx (templateForVisitReason), which the
// compiled packages don't include.
const VISIT_TYPES = new Set(["history_physical", "problem_visit", "consult_note"])
const NOTE_LENGTHS = new Set(["long", "short"])

// Transcripts OpenScribe's final transcription route treats as no speech.
// Copied from apps/web/src/app/api/transcription/final/route.ts (isBlankTranscript).
const BLANK_TRANSCRIPTS = new Set([
  "",
  "[blank_audio]",
  "no speech detected in audio",
  "audio file too small or empty",
  "none",
])

let lastCompletion = null

function send(message) {
  protocol.write(JSON.stringify(message) + "\n")
}

function templateIdFor(visitType) {
  return visitType === "problem_visit" ? "soap" : "default"
}

function errorMessage(error) {
  if (error instanceof Error) {
    const code = typeof error.code === "string" ? `${error.code}: ` : ""
    return `${code}${error.message}`
  }
  return String(error)
}

function isLoopback(rawUrl) {
  const hostname = new URL(rawUrl).hostname.replace(/^\[/, "").replace(/\]$/, "")
  return hostname === "localhost" || hostname === "::1" || /^127\./.test(hostname)
}

// Remember the JSON body of every chat completion, without consuming the response.
function observeCompletions() {
  const originalFetch = globalThis.fetch.bind(globalThis)
  globalThis.fetch = async (input, init) => {
    const response = await originalFetch(input, init)
    const url = typeof input === "string" ? input : input.url
    if (url.endsWith("/chat/completions") && response.ok) {
      try {
        lastCompletion = await response.clone().json()
      } catch {
        lastCompletion = null
      }
    }
    return response
  }
}

function load(buildDirectory) {
  const started = performance.now()
  const requireBuilt = (name) => require(path.join(buildDirectory, name))
  const modules = {
    resolver: requireBuilt("pipeline/transcribe/src/providers/provider-resolver.js"),
    wav: requireBuilt("pipeline/transcribe/src/core/wav.js"),
    notes: requireBuilt("pipeline/note-core/src/note-generator.js"),
    templates: requireBuilt("llm/src/prompts/clinical-note/templates/index.js"),
    prompt: requireBuilt("llm/src/prompts/clinical-note/v1.js"),
    noteModel: requireBuilt("llm/src/note-model/config.js"),
  }

  const visitType = process.env.SCRIBE_EVAL_VISIT_TYPE || "history_physical"
  const noteLength = process.env.SCRIBE_EVAL_NOTE_LENGTH || "long"
  if (!VISIT_TYPES.has(visitType)) {
    throw new Error(`Unknown visit type ${visitType}`)
  }
  if (!NOTE_LENGTHS.has(noteLength)) {
    throw new Error(`Unknown note length ${noteLength}`)
  }

  // Refuse anything that could leave the machine before any transcript is sent.
  const transcription = modules.resolver.resolveTranscriptionProvider()
  const whisperUrl = process.env.WHISPER_LOCAL_URL || ""
  if (transcription.provider !== "whisper_local" || !isLoopback(whisperUrl)) {
    throw new Error("Transcription must use OpenScribe's local Whisper server")
  }
  const noteModel = modules.noteModel.resolveNoteModelConfig()
  if (noteModel.transport !== "openai-compatible" || !isLoopback(noteModel.baseUrl)) {
    throw new Error("Notes must use a loopback OpenAI-compatible server")
  }

  const packageJson = JSON.parse(
    fs.readFileSync(path.join(process.cwd(), "package.json"), "utf-8"),
  )
  const templateId = templateIdFor(visitType)
  const settings = {
    visitType,
    noteLength,
    templateId,
    template: modules.templates.resolveTemplate({ templateId }),
  }
  const ready = {
    status: "ready",
    load_seconds: (performance.now() - started) / 1000,
    openscribe_version: packageJson.version,
    prompt_version: modules.prompt.PROMPT_VERSION,
    node_version: process.version,
    transcription_provider: transcription.provider,
    transcription_model: transcription.model,
    note_provider: noteModel.provider,
    note_model: noteModel.model,
    template_id: templateId,
  }
  return { modules, settings, ready }
}

async function transcribe(modules, audioPath) {
  const buffer = fs.readFileSync(audioPath)
  const arrayBuffer = buffer.buffer.slice(
    buffer.byteOffset,
    buffer.byteOffset + buffer.byteLength,
  )
  // OpenScribe's final route accepts only what its browser recorder makes.
  const info = modules.wav.parseWavHeader(arrayBuffer)
  if (info.sampleRate !== 16000 || info.numChannels !== 1 || info.bitDepth !== 16) {
    throw new Error("OpenScribe needs 16 kHz mono 16-bit PCM WAV")
  }
  return modules.resolver.transcribeWithResolvedProvider(
    buffer,
    path.basename(audioPath),
  )
}

async function writeNote(modules, settings, transcript) {
  lastCompletion = null
  const note = await modules.notes.createClinicalNoteText({
    transcript,
    patient_name: "",
    visit_reason: settings.visitType,
    noteLength: settings.noteLength,
    template: settings.template,
  })
  const completion = lastCompletion || {}
  const usage = completion.usage || {}
  const choice = (completion.choices || [])[0] || {}
  return {
    note,
    prompt_tokens: usage.prompt_tokens ?? null,
    completion_tokens: usage.completion_tokens ?? null,
    finish_reason: choice.finish_reason ?? null,
    server_timings: completion.timings ?? null,
  }
}

async function handle(modules, settings, request) {
  const reply = { status: "success" }
  let transcript = request.transcript
  try {
    if (request.audio !== undefined) {
      const started = performance.now()
      transcript = await transcribe(modules, request.audio)
      reply.transcription_seconds = (performance.now() - started) / 1000
      reply.transcript = transcript
      if (BLANK_TRANSCRIPTS.has(transcript.trim().toLowerCase())) {
        throw new Error("blank_audio: no detectable speech in the recording")
      }
    }
    const started = performance.now()
    const result = await writeNote(modules, settings, transcript)
    reply.note_seconds = (performance.now() - started) / 1000
    Object.assign(reply, result)
  } catch (error) {
    reply.status = "error"
    reply.error = errorMessage(error)
  }
  return reply
}

async function main() {
  let loaded
  try {
    loaded = load(process.argv[2])
  } catch (error) {
    send({ status: "failed", error: errorMessage(error) })
    process.exitCode = 1
    return
  }
  observeCompletions()
  send(loaded.ready)

  const lines = readline.createInterface({ input: process.stdin, terminal: false })
  for await (const line of lines) {
    if (line.trim()) {
      send(await handle(loaded.modules, loaded.settings, JSON.parse(line)))
    }
  }
}

main()
