"""Write every experiment of the box evaluation, in the order the queue runs them.

    uv run python experiments/box/build.py

Each experiment gets its own folder in runs/box/config, because `scribe-eval score`
refuses a run when the folder of its workflow changes. The order goes to
runs/box/order.txt, one line per experiment: name, prepared dataset, what it needs first.
"""

import os
from pathlib import Path

HERE = Path(__file__).parent
ROOT = HERE.parents[1]
BOX = Path(os.getenv("BOX", ROOT / "runs/box"))
CONFIG = BOX / "config"
# A trial runs a few consultations of every experiment.
TRIAL = int(os.getenv("LIMIT", "0"))

SPEECH = {
    "nemotron": "nemotron-labs-unified-asr-0.6b.q8_0",
    "whisper_small": "whisper-small.q8_0",
    "qwen3_asr": "qwen3-asr-0.6b.q8_0",
    "whisper_turbo": "whisper-large-v3-turbo.q8_0",
}
# Whisper always processes 30 s, however short the piece. With the live page's pieces of
# 4 to 10 s, Whisper small took 1.08 s per second of audio on the box: too slow to be live.
LONG_PIECES = "min_piece_seconds = 20\nmax_piece_seconds = 28\n"
# Only these two families read a text before the audio.
PROMPTED = ("whisper_small", "qwen3_asr")
CONTEXT = {
    "en": "Medical consultation in English between a doctor and a patient: symptoms, history, medicines and doses.",
    "es": "Consulta médica en español entre un médico y un paciente: síntomas, antecedentes, medicamentos y dosis.",
}
# Common medicines, chosen without looking at the datasets.
MEDICINES = {
    "en": "paracetamol, ibuprofen, naproxen, aspirin, codeine, tramadol, amoxicillin, co-amoxiclav, azithromycin, doxycycline, omeprazole, metformin, insulin, ramipril, enalapril, losartan, amlodipine, bisoprolol, furosemide, atorvastatin, simvastatin, warfarin, apixaban, salbutamol, prednisolone, levothyroxine, sertraline, diazepam, loratadine, loperamide.",
    "es": "paracetamol, ibuprofeno, naproxeno, aspirina, metamizol, tramadol, amoxicilina, ácido clavulánico, azitromicina, doxiciclina, omeprazol, metformina, insulina, ramipril, enalapril, losartán, amlodipino, bisoprolol, furosemida, atorvastatina, simvastatina, acenocumarol, apixabán, salbutamol, prednisona, levotiroxina, sertralina, diazepam, loratadina, loperamida.",
}
NOTES = {
    "bonsai_4b": ("Ternary-Bonsai-2-4B-PQ2_0", "llama_cpp_prism"),
    "qwen_4b": ("Qwen3.5-4B-Q4_K_M", "llama_cpp"),
    "bonsai_2b": ("Ternary-Bonsai-2-2B-PQ2_0", "llama_cpp_prism"),
    "lfm3_17b": ("LFM3-1.7B-Q8_0", "llama_cpp"),
    "qwen_08b": ("Qwen3.5-0.8B-Q8_0", "llama_cpp"),
}
BEST_NOTES = ("bonsai_4b", "qwen_4b", "bonsai_2b")
# The group `resources` needs audio (scribe_eval issue 88).
NOTE_METRICS = [
    "note_format",
    "note_reference",
    "elapsed_seconds",
    "peak_rss_bytes",
    "phase_seconds",
    "prefill_tokens_per_second",
    "generation_tokens_per_second",
    "prompt_tokens",
    "completion_tokens",
]
# What a note step does besides writing the note, and the prompts it needs.
REVIEWS = {
    "facts_first": ("facts",),
    "check": ("facts", "check", "correct"),
    "revise": ("revise",),
}
# The metrics of a review that need no judge.
REVIEW_METRICS = {
    "facts_first": ["listed_facts"],
    "check": ["listed_facts", "reported_missing", "review_failed"],
    "revise": ["review_failed"],
}

order: list[str] = []


def experiment(
    name: str,
    dataset: str,
    source: str,
    metrics: list[str],
    workflow: str,
    *,
    split: str = "all",
    limit: int | None = None,
    needs: str = "-",
    prompts: dict[str, str] | None = None,
) -> None:
    """Write one experiment folder and add it to the queue.

    `prompts` gives the file in `prompts/` that each file of the folder copies.
    """
    limit = TRIAL or limit
    folder = CONFIG / name
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "workflow.toml").write_text(workflow, "utf-8")
    for target, prompt in (prompts or {}).items():
        text = (HERE / "prompts" / prompt).read_text("utf-8")
        (folder / target).write_text(text, "utf-8")
    quoted = ", ".join(f'"{metric}"' for metric in metrics)
    (folder / "experiment.toml").write_text(
        f'name = "{name}"\n\n[pipeline]\ntype = "scribnic"\nworkflow = "workflow.toml"\n\n'
        f'[[datasets]]\nname = "{dataset}"\nsplit = "{split}"\ninput = "{source}"\n'
        + (f"limit = {limit}\n" if limit else "")
        + f"metrics = [{quoted}]\n",
        "utf-8",
    )
    order.append(f"{name} {dataset} {needs}")


def speech(
    dataset: str,
    language: str,
    model: str,
    context: str = "",
    live_pieces: bool = False,
    **options: object,
) -> None:
    """Transcribe a dataset once; note experiments reuse the result."""
    text = {
        "": "",
        "context": CONTEXT[language],
        "medicines": f"{CONTEXT[language]} {MEDICINES[language]}",
    }[context]
    name = f"{dataset}-speech-{model}" + (f"-{context}" if context else "")
    if live_pieces:
        name += "-live_pieces"
    workflow = f"""name = "speech"
inputs = ["audio"]
default_output = "transcript"
download_missing = true

[steps.speech]
backend = "transcribe_cpp"
model = "{SPEECH[model]}"
runtime = "transcribe_cpp"

[steps.speech.model_settings]
language = "{language}"
"""
    if model.startswith("whisper") and not live_pieces:
        workflow += LONG_PIECES
    if text:
        workflow += f'context = "{text}"\n'
    experiment(
        name, dataset, "audio", ["transcription", "resources"], workflow, **options
    )


def note(
    dataset: str,
    language: str,
    model: str,
    *,
    source: str = "transcript",
    visit: bool = False,
    style: str = "",
    review: str = "",
    needs: str = "-",
    split: str = "all",
) -> None:
    """Write a note from text: the reference, or what one speech engine understood."""
    preset, runtime = NOTES[model]
    speakers = "-speakers" if source == "diarized_transcript" and not visit else ""
    workflow = f"""name = "note"
inputs = ["transcript", "diarized_transcript"]
default_output = "note"
download_missing = true

[steps.note]
backend = "openai_chat"
model = "{preset}"
runtime = "{runtime}"
template = "prompt.md"

[steps.note.model_settings]
temperature = 0.0
max_tokens = 1536
# The 8192-token context is the real limit (eljoserass/scribnic#63).
max_input_chars = 1000000
"""
    if model.startswith("lfm3"):
        workflow += "# As in Scribnic's LFM3 workflow: llama.cpp closes the empty reasoning block.\nthinking = true\n"
    workflow += """
[steps.note.runtime_settings]
context_size = 8192
timeout = 1800

# Keep the shared prompt, but not earlier transcripts.
[steps.note.runtime_settings.server_options]
cache-ram = 0
"""
    if model.startswith("lfm3"):
        workflow += "jinja = true\ncontext-shift = false\ntemp = 0.0\ntop-k = 50\ntop-p = 1.0\nmin-p = 0.0\nreasoning-budget = 0\n"
    style = style or ("visit" if visit else "soap")
    prompts = {"prompt.md": f"{style}_{language}.md"}
    metrics = NOTE_METRICS + (["rouge_lsum"] if visit else [])
    if review:
        workflow += f'\n[steps.note.review]\nmethod = "{review}"\n'
        if review != "revise":
            # One PriMock57 consultation of 1,700 words already gave 40 facts.
            workflow += "max_facts = 60\n"
        if review == "check":
            workflow += "facts_per_request = 4\n"
        for name in REVIEWS[review]:
            workflow += f'{name} = "{name}.md"\n'
            prompts[f"{name}.md"] = f"{name}_{language}.md"
        metrics = metrics + REVIEW_METRICS[review]
    name = f"{dataset}{speakers}-note-{model}"
    if style not in ("soap", "visit"):
        name += f"-{style}"
    if review:
        name += f"-{review}"
    experiment(
        name,
        dataset,
        source,
        metrics,
        workflow,
        split=split,
        needs=needs,
        prompts=prompts,
    )


def main() -> None:
    """Write every folder and the order.

    Folders are written over, not deleted: a queue may be running, and the same text
    leaves its experiments as they were.
    """
    # 1. PriMock57: recorded people, English.
    for model in ("nemotron", "whisper_small", "qwen3_asr"):
        speech("primock57", "en", model)
    for model in NOTES:
        note("primock57_text", "en", model)
    for model in ("nemotron", "whisper_small", "qwen3_asr"):
        for writer in BEST_NOTES:
            note(f"primock57_{model}", "en", writer, needs=f"primock57-speech-{model}")
    for context in ("context", "medicines"):
        for model in PROMPTED:
            speech("primock57", "en", model, context, limit=20)
    # Too slow for the box to use live: a few cases show what a larger model would gain.
    speech("primock57", "en", "whisper_turbo", limit=10)
    speech("primock57", "en", "whisper_small", live_pieces=True, limit=10)
    # Does it help to know who speaks?
    for writer in BEST_NOTES:
        note("primock57", "en", writer, source="diarized_transcript")

    # Other ways of asking: like a doctor's own note, the same with an invented example,
    # and SOAP with a list of what goes in each section.
    for style in ("gp", "gp_example", "soap_checklist"):
        for writer in BEST_NOTES:
            note("primock57_text", "en", writer, style=style)

    # Do notes miss less with more words, or when the model lists the facts before
    # writing, checks them one by one afterwards, or is just asked to look again?
    for review in ("", *REVIEWS):
        note("primock57_text", "en", "bonsai_4b", style="soap_400", review=review)

    # 2. The same consultations translated: text only.
    for language, dataset in (("es", "primock57_es"), ("ar", "primock57_ar")):
        for model in NOTES:
            note(dataset, language, model)

    # 3. TEME: the only Spanish audio, with synthetic voices and no reference notes.
    for model in ("nemotron", "whisper_small", "qwen3_asr"):
        speech("teme", "es", model)
    for context in ("context", "medicines"):
        for model in PROMPTED:
            speech("teme", "es", model, context)
    speech("teme", "es", "whisper_turbo", limit=20)

    # 4. ACI-BENCH: visits in English, text only.
    for model in NOTES:
        note(
            "aci_bench",
            "en",
            model,
            source="diarized_transcript",
            visit=True,
            split="test1",
        )

    # 5. The same visits translated. The queue waits until they are uploaded.
    for language, dataset in (("es", "aci_bench_es"), ("ar", "aci_bench_ar")):
        for model in NOTES:
            note(
                dataset,
                language,
                model,
                source="diarized_transcript",
                visit=True,
                split="test1",
            )

    (BOX / "order.txt").write_text("\n".join(order) + "\n", "utf-8")
    print(len(order), "experiments")


if __name__ == "__main__":
    main()
