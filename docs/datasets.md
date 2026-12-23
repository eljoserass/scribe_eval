# Datasets

Reviewed in November 2026. PriMock57 figures were measured from its repository;
TEME-v1 figures from an inspection of its ZIP in October 2026; ACI-BENCH figures from
its files in December 2026. The rest comes from each dataset's page, schema, or paper.
Check licenses at the source before publishing.

## Common format

`scribe-eval prepare` converts a dataset once. After that, a single loader reads them
all. Artifacts are plain JSON.

```text
data/primock57/
├── dataset.json         # name, version, language, license, source, splits
└── samples/day1_consultation01/
    ├── audio.wav        # PCM16, mono, 16 kHz
    ├── diarized_transcript.json
    ├── note.json
    ├── facts.json       # optional: what the consultation established
    └── metadata.json
```

`facts.json` lists facts from a published answer key, never from a model run here.
Each fact has an `id`, its `text`, a `severity` (`critical`, `supporting`,
`peripheral`, or none when ungraded), `must_say` (false for a wrong claim a note
must not make), and the transcript `evidence` when the source gives it. The list
records its language, source, revision, and license. `fact_coverage` reads it; see
[metrics](metrics.md#fact-coverage).

## Status

Smoke, PriMock57, TEME-v1, and ACI-BENCH are integrated.

| Dataset | Use | Artifacts | Size | Language | License |
| --- | --- | --- | --- | --- | --- |
| Smoke | Test the plumbing | Audio, transcript, fixture note | 1 | es | CC BY 4.0 |
| [PriMock57](https://github.com/babylonhealth/primock57) | End-to-end evaluation | Audio, transcript, note, human evaluation | 57 | en | CC BY 4.0 |
| [TEME-v1](https://zenodo.org/records/17280661) | The Spanish option: ASR, reference-free notes | TTS audio, transcript | 90 | es | CC BY 4.0 |
| [ACI-BENCH](https://github.com/wyim/aci-bench) | Transcript to note, official splits | Transcript with speakers, note | 207 | en | CC BY 4.0 |
| [MTS-Dialog](https://github.com/abachaa/MTS-Dialog) | Note sections, metric correlation | Short dialogue, note section | 1,701 | en | CC BY 4.0 |
| [CliniKnote](https://arxiv.org/html/2408.14568v2) | Long notes, negation | Transcript, note, entities | 1,200; 20 public | en | Unconfirmed |
| [Afrispeech-Dialog](https://huggingface.co/datasets/intronhealth/afrispeech-dialog) | ASR with accents | Audio, transcript | 49 per its table; 20 medical | en | CC BY-NC-SA 4.0 |
| [MedSynth](https://huggingface.co/datasets/Ahmad0067/MedSynth) | Text at volume | Dialogue, SOAP note | 10,035 | en | Unconfirmed |
| [MedConv](https://huggingface.co/datasets/corti/med-conv) | Transcript to note, several languages | Transcript, note | 300 | en, da, de | Unreleased |

**The main gap:** nothing here combines Spanish, real speech, and clinical notes.
TEME-v1 has TTS audio and no notes. Note quality in the intended clinical setting
can't be claimed without local consultations and reviewed notes.

## Smoke

One TEME-v1 dialogue with its audio: 33 turns, about 5 minutes. Its reference note is
a handwritten fixture, flagged in metadata. It tests code, not quality.

## PriMock57

Mock primary care consultations: 7 clinicians, 57 staff acting as patients.

| Measure | Value |
| --- | ---: |
| Total audio | 8.6 h |
| Median duration | 9.3 min (3.8–14.3) |
| Median transcript | 8,002 characters, 1,536 words |
| Longest transcript | 14,996 characters |
| Median utterances | 124 |
| Overlapping speech, approximate | 5.8% |

The converter:

- Downloads from a pinned commit, verifying audio against Git LFS pointers. `git-lfs`
  isn't needed.
- Averages the doctor and patient channels into one WAV, as `sox -m` does.
- Merges the two TextGrids by start time into a `DiarizedTranscript`.
- Strips `<UNSURE>` tags, keeping their words, and the `<UNIN/>` and
  `<INAUDIBLE_SPEECH/>` markers: 1,132, 1,359, and 814 of them. The last one is missing
  from the dataset's documentation.
- Uses a single `all` split, since there are no official ones.
- Adds OmissionBench's facts to 53 consultations; see below.

Limits:

- **Notes aren't SOAP.** They're free text in clinical shorthand, like
  `3/7 hx of diarrhea`. Lexical metrics will punish style as well as content.
- **Input limit.** Scribnic rejects more than 12,000 characters. On clean transcripts
  that's 3 of 57 consultations, roughly 7 with speaker labels. These count as failures.

`human_eval_data` is the hidden gem: 5 evaluators on notes from 10 models, with
post-editing time and incorrect statements and omissions marked critical or not. It
can show whether a metric tracks human judgment, without running a model.

### Facts, from OmissionBench

[OmissionBench](https://huggingface.co/datasets/ComposoAI/OmissionBench) (CC BY 4.0)
built a fact sheet for each consultation from the transcript alone, then had three
model critics audit it. It is the answer key behind its
[paper](https://arxiv.org/abs/2608.31016) on judges and omissions. `prepare` downloads
two files at revision `d49793e`, checks their SHA-256, and keeps them in
`raw/omissionbench/`. A local copy given with `--source` needs them in
`<source>/omissionbench/`; without them, samples get no facts.

- **Which sheet.** `primock.json` and `primock_core.json` hold the same facts. The
  core view only adds a core or contextual label to each required fact, so it is
  the one read. Contextual facts are kept and labelled in `attributes.scope`.
- **What becomes a fact.** Every required fact (`mc-<n>`); every omission trap the
  benchmark builds pairs from (`trap-<n>`); and every wrong claim (`not-<n>`,
  `must_say: false`). A trap's text is the trap followed by its correct handling, as
  the benchmark's severity file writes it. The handling alone often names nothing,
  like "Record both safety-net triggers explicitly"; joined, all 123 PriMock57 traps
  name something to check. The 40 with generic handling were read to confirm it, so
  none is left out.
- **Severity is sparse.** The benchmark grades its traps, and a subset of required
  facts with a two-grader rubric. Of 2,008 facts a note should state, 124 are
  critical, 255 supporting, 41 peripheral, and 1,588 ungraded. That is 2.3 critical
  facts per consultation, from 0 to 5. Where a trap has both grades, the rubric's
  wins; they disagree on some.
- **Coverage.** 53 of 57 consultations. `day1_consultation02`, `day1_consultation15`,
  `day2_consultation02`, and `day4_consultation01` lost their sheets at the
  benchmark's quality gate.
- **Model-made.** Sheets, traps, and grades are model outputs checked by other models,
  with one physician author's review of samples. Not clinician ground truth.
- **ACI-Bench.** The same module reads `aci_core.json` for 45 ACI-Bench encounters,
  keyed by IDs like `D2N072`, for a converter to attach.

Attribution, as the benchmark asks: PriMock57, Babylon Health, licensed under CC BY
4.0, github.com/babylonhealth/primock57. Changes made: transcripts normalised; the
clinician reference notes were audited against their own transcripts and repaired;
single-error variants were generated from the repaired notes.

## TEME-v1

90 Spanish dialogues across 10 specialties, 30 of them cardiology. 2,330 turns, two
speakers each, 3.96 h, about 2 min 38 s on average. A 94 MB ZIP.

- **Provenance.** Its paper says 23 dialogues are real anonymized consultations and
  67 are synthetic, validated by a physician. The archive doesn't say which is which.
- **Audio is TTS** from Gemini, for every dialogue. WER will flatter a system: no
  overlap or spontaneous speech.
- **No notes.** `context` is a short summary, not a note, and must not reach the prompt.
- **Degraded on purpose.** The authors cut the audio to 8-bit, 8 kHz, to resemble a
  clinic. Conversion resamples to 16 kHz WAV with ffmpeg, which matches the common
  format but adds no bandwidth.
- **Estimated timings.** `duration_estimate` isn't gold for DER, so times stay unset.
- **IDs.** Samples are `dialogue1` to `dialogue90`, after the archive's file names.
  `scenario_id` repeats across dialogues (83 distinct), so it goes to metadata.
- **Speakers** keep the dataset's labels, like `Cardiólogo` or `PacienteMujer`.

`scribe-eval prepare teme` downloads the 94 MB ZIP into `data/teme/raw/`, checks its
MD5, and needs `ffmpeg` on the path. Prepared, all 90 dialogues take about 530 MB.
`grounding` is the note metric meant for it.

Villarroya-Martinez et al., [TEME: A Multi-Agent Evaluation Framework for Spanish
Medical Speech Recognition](https://doi.org/10.65109/RHNT7438), AAMAS 2026, extended
abstract, introduces the dataset. Three GPT-4o agents grade each transcript for
medication, dose, and consistency as none, minor, or major, and any major error wins.
Whisper had the lower WER, 3.3% against 4.7%, but 21 major errors against 12. Its
Spanish Clinical BERTScore used `PlanTL-GOB-ES/roberta-base-biomedical-clinical-es`,
k = 0.4, and terms taken from the dataset.

## ACI-BENCH

The common benchmark for turning a visit into a note, and the only scribe task in
MedHELM. 207 role-played visits, each with a transcript and a full note in sections
such as `CHIEF COMPLAINT` and `ASSESSMENT AND PLAN`. No audio. Yim et al.,
[Scientific Data 2023](https://doi.org/10.1038/s41597-023-02487-3). CC BY 4.0, stated
in the repository's README; GitHub detects no license file.

`scribe-eval prepare aci_bench` downloads 15 CSVs, about 3 MB, from commit `e75b383`,
the one MedHELM pins. Samples are named after their MEDIQA encounter IDs, `D2N001` to
`D2N207`, as in the published predictions. An experiment names a split and a text
input; asking for `audio` fails validation before any model loads. Scribnic's
`whisper_bonsai` workflow takes `transcript` but not `diarized_transcript`.

```toml
[[datasets]]
name = "aci_bench"
split = "test1"
input = "transcript"
metrics = ["note_reference"]
```

| Split | Encounters | virtassist | virtscribe | aci |
| --- | ---: | ---: | ---: | ---: |
| `train` | 67 | 20 | 12 | 35 |
| `valid` | 20 | 5 | 4 | 11 |
| `test1` | 40 | 10 | 8 | 22 |
| `test2` | 40 | 10 | 8 | 22 |
| `test3` | 40 | 10 | 8 | 22 |

These counts, and the mean turns and tokens per split, match the paper's Table 3.
`test1` and `test2` are MEDIQA-Chat 2023 tasks B and C; `test3` is MEDIQA-Sum 2023.
Each sample's `metadata.json` has its `subset`, so results can be grouped:

- `virtassist`: the doctor also talks to a voice assistant ("hey dragon, show me the
  labs"). Human transcript.
- `virtscribe`: the doctor dictates to a scribe before and after the visit. Human
  transcript.
- `aci`: plain conversation. ASR transcript, lowercase, with almost no punctuation.

**Speakers.** A line such as `[doctor] hi , martha .` becomes a turn by `doctor`. The
tags are `doctor`, `patient`, and `patient_guest`. 13 lines in 9 visits have no tag;
most continue the doctor's turn but not all, so they stay unattributed. Three bare
tags with no words and 14 blank lines are dropped.

**Swapped speakers.** The README at the pinned commit says nothing about tags. The
current one, from January 2026, says some subsets have swapped tags that come from ASR
and were "intentionally left uncorrected". It links an LLM review,
[mkieffer1107/aci-bench_upload](https://github.com/mkieffer1107/aci-bench_upload/tree/main/corrections)
at commit `804df6c`, where GPT-5 mini, Grok 4.1 Fast, and Gemini 3 Flash read every
transcript. Each sample's `speaker_tags` says how many flagged it: `ok` for none,
`doubtful` for one, `suspect` for two or three. Only visit IDs and counts are kept
from that review, in `datasets/assets/aci_bench_speaker_review.json`.

| Split | `ok` | `doubtful` | `suspect` |
| --- | ---: | ---: | ---: |
| `train` | 53 | 5 | 9 |
| `valid` | 16 | 0 | 4 |
| `test1` | 31 | 1 | 8 |
| `test2` | 35 | 2 | 3 |
| `test3` | 32 | 4 | 4 |
| All | 167 | 12 | 28 |

The labels come from language models; only two visits were read by hand, `D2N034`
and `D2N114`, and both are swapped: the "patient" reads the appointment notes and the
"doctor" describes the symptoms. 27 of the 28 suspect visits are in `aci`, where the
doctor says 63% of the words, against 74% in the 78 `aci` visits no model flags. The
`grounding` metric shows these tags to its judge. To keep only visits with good tags:

```toml
[[datasets]]
name = "aci_bench"
split = "test1"
input = "transcript"
where = { speaker_tags = "ok" }
metrics = ["note_reference"]
```

Repairing the tags is [issue #80](https://github.com/eljoserass/scribe_eval/issues/80).

**Which transcript.** The default is the one in the challenge files, because
MEDIQA-Chat, the paper's tables, and MedHELM all use it. For `aci` that is
uncorrected ASR. In `valid` and the tests, all 77 `aci` visits equal the repository's
`_asr` files; `train` has no such file, so its ASR is inferred from the paper and from
the same pattern. The repository also has human-corrected ASR. It differs in 17 of the
112 `aci` visits, by one to six edits, and some change a fact the note states: in
`D2N036` the transcript says "my right wrist" and the note "left wrist"; in `D2N150`
"meloxicam fifty milligrams" and "15 mg"; in `D2N157` an A1c of "sixty" and 16. A
scribe that copies these faithfully loses points against the note. Each `aci` sample
lists the edits in `asr_corrections`, as in `[{"asr": "right", "corrected": "left"}]`,
empty for the other 95. The corrected transcripts themselves aren't converted.

**Matching the paper's ROUGE.** The 61 published prediction files that match a row
of the paper's Tables 6, 16, and 21 reproduce its ROUGE-1, ROUGE-2, and ROUGE-L to
within 0.005 points, with `rouge_1`, `rouge_2`, and `rouge_lsum`. Two rows of Table 6
have no file. These are full-note scores: each generated note against the whole
reference note, averaged per visit. Rows marked "Division" generate each section
separately and join them, but are still scored on the full note.

The paper's ROUGE-L is rouge-score's `rougeLsum`: the authors' notebook,
`evaluation/manuscript_table.ipynb`, fills that column from it. `rouge_l` here is
`rougeL`, over each note as one sequence. It comes out 6.9 to 19.5 points lower on
those files and equals the authors' own `rougeL` where their `results/` folder still
matches the paper. `rouge_lsum` exists only for this comparison, since it rewards
line breaks: the same GPT-4 notes score 45.97 as published and 42.56 with line breaks
removed. To repeat the checks on a clone of the repository:

```sh
ACI_BENCH_CHECKOUT=/path/to/aci-bench uv run python -m unittest tests.test_aci_bench_published
```

**Compared with PriMock57.** Measured from both datasets' files the same way. A turn is
a run of lines by one speaker. A word is a run of letters or digits, with ACI-BENCH's
split contractions (`do n't`, `gon na`) joined first. The doctor and patient rows are
approximate for ACI-BENCH, because of the swapped tags above.

| Measure | PriMock57 | ACI-BENCH |
| --- | ---: | ---: |
| Visits | 57 | 207 |
| Turns per visit, mean | 94 | 54 |
| Words per visit, mean | 1,497 | 1,133 |
| Words per doctor turn, mean (median) | 19.2 (13) | 29.9 (16) |
| Words per patient turn, mean (median) | 12.7 (6) | 11.6 (6) |
| Doctor's share of the words | 62% | 72% |
| Note words, mean | 137 | 428 |

ACI-BENCH visits have fewer turns, and its doctors talk in longer turns and say more
of the words: 23.5, 27.0, and 34.7 words per doctor turn in `virtassist`,
`virtscribe`, and `aci`. Patients talk alike in both datasets. ACI-BENCH notes are
three times longer and written in full sections, where PriMock57 notes are short
shorthand. Turn counts are the least comparable measure. PriMock57 has one channel per
speaker, and 41% of its turns start while the other person is still talking. Those
are not mostly backchannel: their median is 11 words, against 10 for all turns, and
15% have two words or fewer. ACI-BENCH has one speaker per line and no overlap.

### MEDIQA-Chat 2023

The shared task behind ACI-BENCH's published scores. Task A generated note sections
from MTS-Dialog; Task B, full notes from ACI-BENCH test1. Its
[repository](https://github.com/abachaa/MEDIQA-Chat-2023) has no data, only the
official scorer, `scripts/evaluate_summarization.py`. Read at commit `1e90724`:

- ROUGE-1, 2, L, and Lsum, through Hugging Face `evaluate`.
- BERTScore with `microsoft/deberta-xlarge-mnli`. Ours defaults to `roberta-large`.
- BLEURT-20.
- Scores on the full note and on four divisions found by `scripts/sectiontagger.py`:
  subjective, objective exam, objective results, and assessment and plan. Each cohort
  is averaged on its own.

Matching all its published numbers needs the DeBERTa model in `bertscore`,
ROUGE-Lsum, and scores per division; ROUGE-1 and ROUGE-2 already match. The repository
has no license, so the section tagger would be downloaded at a pinned commit, as LINK
and CORRECT do with ADS_evaluation.

## MTS-Dialog

Train 1,201, validation 100, two tests of 200. Use the original repository; the
Hugging Face mirror has only part of it, under a different stated license.

- Each row is a short dialogue and one note section, like `GENHX` or `ALLERGY`. Good
  for sections, not for a whole SOAP note.
- `Correlation-Study` has manual scores for validating metrics.
- `Augmented-Data` includes back-translation through Spanish. Not Spanish clinical data.

## CliniKnote

1,200 dialogues role-played by clinical staff, with K-SOAP notes: SOAP plus a keyword
section. Averages 59 turns and 954 words per dialogue, much closer to a real visit
than MTS-Dialog.

- **Availability.** The full corpus doesn't appear to be public. The
  [paper's demo](https://github.com/catalwaysright/K-SOAP-GOODLABS) has 20 dialogues,
  20 notes, and 200 entity segments, with no stated license.
- **Why it matters.** PRESENT, ABSENT, FAMILY, and UNKNOWN labels are what negation
  evaluation needs.
- Its paper also points to NoteChat, and to BERTScore, BLEURT, and reference-free
  QuestEval.

## Afrispeech-Dialog

[NAACL 2025](https://aclanthology.org/2025.naacl-long.426.pdf). African-accented
English at 48 kHz. No note column, though the paper mentions expert summaries. Only
9 of 20 medical transcripts have timestamps. The abstract says 50 conversations; the
table adds up to 49. Non-commercial license.

## MedSynth

[arXiv 2508.01401](https://arxiv.org/html/2508.01401v2). Dialogues and SOAP notes
generated with GPT-4o. Useful for load and volume, not as clinical evidence.

## MedConv

From Corti's [Symphony benchmark](https://arxiv.org/abs/2610.08161), October 2026.
100 encounters each in English, Danish, and German, over 15+ specialties. Synthetic:
notes are generated from clinician-written cases and corrected by clinicians, then
turned into noisy multi-speaker transcripts. No audio. Announced for release with a
later paper; the link doesn't work yet and the license isn't stated.

## Your own data

Any data in the common format works, private data included: the harness reads it
locally and never uploads it. Either write a converter and register it in
`datasets/__init__.py`, or write the files directly:

```python
from pathlib import Path

from scribe_eval.artifacts import Note, Transcript
from scribe_eval.datasets.prepared import write_dataset, write_sample

root = Path("data/my_clinic")
write_sample(
    root,
    "visit_001",                    # letters, digits, `_`, `.`, `-`
    [Transcript.from_text("..."), Note("...")],
    {"audio_seconds": 312.0},       # needed for real-time factors on audio input
)
# Copy the recording to data/my_clinic/samples/visit_001/audio.wav: PCM16, mono, 16 kHz.
write_dataset(
    root, name="my_clinic", version="1", language="es", license="private", source="..."
)
```

`write_dataset` lists what every sample provides, so validation knows which inputs
and metrics apply. Then name the dataset in an experiment, like any other.

- **Only transcription:** samples need `audio.wav` and a `transcript` or
  `diarized_transcript`, with `metrics = ["transcription"]`. Note metrics then don't
  apply. The pipeline still runs every step its workflow has, so give it a workflow
  that stops at the transcript.
- **Only notes:** a `transcript` and `input = "transcript"`. Without reference notes,
  `note_format` and `note_grounding` still apply.
- **Diarization:** a `diarized_transcript` whose segments have start and end times.
- **Clinical data:** keep the judge local. A remote judge needs `allow_remote = true`,
  and is only for public or synthetic data.

## Not usable

Wang et al. use 40 real consultations that aren't public. Their repositories offer
code and metrics, not data.

ACI-BENCH's Table 1 lists the private corpora behind published scribe results. None
can be downloaded; their papers describe what real data looks like at scale. Unread
beyond that table.

| Corpus | Paper | What it holds | Pairs |
| --- | --- | --- | ---: |
| 3M Health | Zhang et al., Findings of EMNLP 2021 | Conversations, with history of present illness written from them | 1,342 |
| Abridge | Krishna et al., ACL 2021 | Conversations, with SOAP notes written from them | 6,862 |
| Augmedix | Yim and Yetisgen, NLPMC 2021 | Real visits and notes, note sentences aligned to the dialogue | 500 |
| emr.ai | Finley et al., NAACL 2018 | Dictations, not dialogues, with reports | 9,875 |
| Nuance | Enarvi et al., NLPMC 2020 | Real conversations and reports | 802,000 |

## Unread

The [StatPearls SOAP guide](https://www.ncbi.nlm.nih.gov/books/NBK482263/) blocked
automated access, so its criteria aren't reflected here.
