# Evaluation on the AI box

Compares speech engines and note models on the RK3588 box that runs Scribnic, one
experiment at a time, for as many days as it takes.

| Part | Data | What runs |
| --- | --- | --- |
| Speech | PriMock57 (57, English, recorded people), TEME (90, Spanish, synthetic voices) | Nemotron, Whisper small, Qwen3-ASR 0.6B. The last two also with a sentence of context, and with context plus 30 common medicines (20 consultations of PriMock57, all of TEME). Whisper large v3 turbo on a few cases |
| Notes from the reference text | PriMock57 in English, Spanish and Egyptian Arabic; ACI-BENCH `test1` in English and, once uploaded, translated | Bonsai 2B and 4B, Qwen3.5 0.8B and 4B, LFM3 1.7B |
| Notes from what each engine heard | PriMock57 | Bonsai 2B and 4B, Qwen3.5 4B |
| Other prompts | PriMock57 | The same three, with `gp`: a GP's own short note; `gp_example`: the same with one invented example; `soap_checklist`: SOAP with what goes in each section |
| Notes knowing who speaks | PriMock57 | The same three |

Each recording is transcribed once. `data.py heard` turns a finished speech run into a
dataset, so every note model reads the same text. The difference between a note from the
reference text and one from an engine's text is what that engine costs.

## Run it

```bash
uv run python experiments/box/build.py     # writes runs/box/config and runs/box/order.txt
experiments/box/queue.sh start             # goes on after closing the terminal
experiments/box/queue.sh status
experiments/box/queue.sh stop              # start continues where it was
```

It needs a `../scribnic` checkout with the `transcribe_cpp` settings `context` and
`word_times`. Models and PriMock57 download by themselves. The translated ACI-BENCH is
private: it needs `uvx --from huggingface_hub hf auth login` once, with a read-only
token, and the queue looks for it every half hour. Translated PriMock57 is prepared with
`data.py translated`, and TEME with `scribe-eval prepare teme`.

`LIMIT=1 BOX=runs/trial` before `build.py`, and `BOX=runs/trial` before `queue.sh`, try
one consultation of each experiment without touching the real queue.

## Read the results with care

- Nemotron and Qwen3-ASR get the pieces of the live page, 4 to 10 seconds. Whisper gets
  20 to 28, because it always processes 30: with short pieces Whisper small took 1.08
  seconds per second of audio on the box. Ten consultations with short pieces show the
  difference in errors.
- ROUGE and similar measures compare words, not clinical truth. They miss a wrong dose.
- PriMock57's notes are short and free-form, while the prompt asks for SOAP. Compare
  models with each other, not with published numbers.
- Look for heels and plantar fasciitis in the `gp_example` notes: they are the example's,
  and no PriMock57 note has them.
- No clinician has checked the translations or the Arabic prompts.
- Notes from the reference text have no speakers, like Scribnic's live page. ACI-BENCH
  keeps them.
- Model metrics (BERTScore, BLEURT) and judges are not run here. They can score the
  saved predictions later, on another machine.
