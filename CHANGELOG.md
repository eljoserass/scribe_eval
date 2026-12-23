# Changelog

Notable changes to this project. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/spec/v2.0.0.html); 0.x minor versions may
break interfaces.

## [Unreleased]

### Tested on

- Linux, WSL2 x86_64: Berta AI Scribe on the 2-consultation PriMock57 smoke run.
- macOS 15.6, Apple M3 Ultra: Berta AI Scribe on all 57 PriMock57 consultations, no
  failed rows.

### Added

- Berta AI Scribe pipeline, `type = "berta"`: Berta's own transcription and note
  tasks, run in its own environment by a worker process, with Whisper small and the
  note model and llama-server Scribnic's English workflow uses. Telemetry covers
  both processes, phases, and tokens.
- `scripts/setup_berta.sh` installs Berta's environment and links the models on
  Linux and macOS, and `experiments/primock57/berta_smoke.toml` and
  `berta_full.toml` run PriMock57 with Scribnic's metrics.
- ACI-BENCH, `scribe-eval prepare aci_bench`: 207 role-played visits with speaker
  turns, full reference notes, the official splits `train`, `valid`, and `test1` to
  `test3`, and each visit's subset in metadata. No audio. Its `aci` visits keep
  their uncorrected ASR and list in `asr_corrections` what the corrected version
  fixes. Its counts match the paper, and `rouge_1`, `rouge_2`, and `rouge_lsum`
  reproduce the paper's scores on 61 published prediction files.
- ACI-BENCH samples have `speaker_tags`: `ok`, `doubtful`, or `suspect`, by how many
  of three language models found their speaker tags swapped. 167, 12, and 28 visits.
- `where` in a dataset entry keeps the samples whose metadata has given values, as
  in `where = { speaker_tags = "ok" }`, inside the split and before `ids`, `limit`,
  or `fraction`. The manifest records it.
- `rouge_lsum`, ROUGE-Lsum on notes, only when an experiment names it. It is there to
  compare with ACI-BENCH's paper and joins no default group.
- Facts as a dataset artifact, `facts.json`: what a consultation established, with
  severity when graded, and wrong claims a note must not make.
- PriMock57 gets OmissionBench's audited facts for 53 of 57 consultations, downloaded
  by `prepare` at a pinned revision (CC BY 4.0).
- `fact_coverage` and `transcript_fact_coverage`: a judge labels each fact stated,
  partial, or absent, and every fact not stated is named, with a quote for partial
  ones. Prompts adapt OmissionBench's three-way check (MIT).
- Notes carry the pipeline's own review of them, `Note.review`: the facts it listed,
  the ones it didn't find, the draft, and any error. Scribnic's is converted when its
  version has one. Notes saved without it still load.
- `note_review` metrics: how many facts the model listed and reported missing, whether
  the review failed, and, with a judge, whether its list is complete and grounded, how
  complete the draft was, and the precision and recall of its warnings.

### Fixed

- `[judge]` now requires `context_tokens`, the server's context. An answer whose
  prompt reached it fails instead of scoring, since Ollama cuts longer prompts without
  an error. The context is part of the cache key.
- The judge checks an answer's required keys and labels before caching it, so a bad
  answer fails once and the next try asks again. A reply with `null` content, usage,
  or choices fails cleanly instead of crashing.

### Changed

- Prepared datasets can keep their own splits instead of a single `all`. Validation
  names the splits and inputs a dataset has when an experiment asks for another.
- Experiments are grouped by dataset and named after their pipeline, as in
  `experiments/primock57/scribnic_full.toml`. Each says whether it runs a scribe out of
  the box or a hybrid.

## [0.1.0] - 2026-11-19

First release: Scribnic runs PriMock57 end to end.

### Tested on

- macOS 15.6, Apple M3 Ultra: Scribnic `whisper_small_bonsai_en` on all 57 PriMock57
  consultations, 53 ok and 4 failed in Scribnic's note step, scored with the
  transcription, note format, note reference, and resource metrics.
- Linux, WSL2 x86_64: the same workflow on a 2-consultation smoke run.
- CI: Ubuntu and macOS, Python 3.12 and 3.15.

### Added

- Evaluation core: one pipeline over one or more prepared datasets, resumable runs
  with frozen sample IDs, failures recorded as rows, and scoring kept separate from
  inference. `--no-score` saves predictions to score later.
- `Pipeline` interface and telemetry contract, so the harness knows no particular
  scribe. Scribnic is the first implementation, behind the `scribnic` extra.
- Dataset notes, including MEDIQA-Chat 2023's official scorer for ACI-BENCH.
- Datasets: Smoke, PriMock57 (English), and TEME-v1 (Spanish, TTS audio), converted
  to a common prepared format.
- Transcription metrics: WER and CER with Whisper's normalizers, ROUGE, and BLEU.
- Diarization metrics: DER and JER, behind the `diarization` extra.
- Note metrics: length, readability, compression, ROUGE, BLEU, METEOR, and
  Levenshtein against reference notes.
- Model metrics: BERTScore, BLEURT, NegBLEURT, and Clinical BERTScore, behind the
  `semantic` extra.
- Metrics can declare the languages they support; others show as n/a with a reason.
- Judge metrics: LINK and CORRECT replicated from ADS_evaluation, and `grounding`
  against the reference transcript. The judges are not validated.
- Resource metrics: time, real-time factor per phase, memory across the run, CPU,
  and token throughput, with hardware recorded per run.
- CI on Linux and macOS with Python 3.12 and 3.15, and Dependabot for GitHub
  Actions.
- `scripts/setup_scribnic.sh` installs Scribnic's English workflow and prepares
  PriMock57 on Linux and macOS.
- HTML report per run, `scribe-eval compare` for finished runs, and
  `scribe-eval runs` to list running, failed, and stale runs.

[Unreleased]: https://github.com/eljoserass/scribe_eval/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/eljoserass/scribe_eval/releases/tag/v0.1.0
