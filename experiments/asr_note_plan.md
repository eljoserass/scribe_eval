# Speech and note models on PriMock57 and synthetic Egyptian Arabic

Goal: compare how much the pipeline degrades in Egyptian Arabic and in English with
the same models and settings, and separate what transcription errors cost the note
from what the note model does.

## Same in every run

- Scribnic pipeline, workflows in `workflows/whisper_<speech>_<note>_<language>.toml`.
- Template `workflows/soap_en.md`: an English SOAP note of at most 250 words, for both
  languages. The Egyptian reference notes will also be in English.
- Temperature 0, top-p 0.8, top-k 20, presence penalty 1.5, seed 42, 768 output tokens,
  thinking off (the presets' values, identical for the three note models).
- 8192-token context and no input character limit.
- Whisper's language is set: `en` for PriMock57, `ar` for the Egyptian data.
- With `input = "transcript"`, the reference transcript reaches the note model without
  speaker labels, and the speech step doesn't run.

| | Models |
| --- | --- |
| Speech | Whisper small Q8_0, Whisper large-v3 Q5_0 |
| Note | Bonsai 2B PQ2_0, Bonsai 4B PQ2_0, Qwen3.5 4B Q4_K_M |

## Runs

### PriMock57: 57 real consultations in English (`experiments/primock57/`)

| Input | Bonsai 2B | Bonsai 4B | Qwen3.5 4B |
| --- | --- | --- | --- |
| Reference transcript | `full_reference_bonsai` | `full_reference_bonsai4b` | `full_reference_qwen35_4b` |
| Whisper small | `full_whisper_small_bonsai` | `full_whisper_small_bonsai4b` | `full_whisper_small_qwen35_4b` |
| Whisper large-v3 | `full_whisper_large_bonsai` | `full_whisper_large_bonsai4b` | `full_whisper_large_qwen35_4b` |

Metrics: `transcription` (audio runs), `note_format`, `note_reference`, `resources`.

### Synthetic Egyptian Arabic (`experiments/egypt/`)

Two datasets, made by `scripts/prepare_egypt_synthetic.py`:

- `egypt_synthetic`: the 24 written dialogues (8 case cards x 3 doctor and patient
  pairs). Transcript runs.
- `egypt_synthetic_audio`: the 3 of them voiced by text-to-speech (`eg_s01_p1`,
  `eg_s04_p2`, `eg_s07_p3`). Audio runs.

| Input | Bonsai 2B | Bonsai 4B | Qwen3.5 4B |
| --- | --- | --- | --- |
| Reference transcript (24) | `reference_bonsai` | `reference_bonsai4b` | `reference_qwen35_4b` |
| Whisper small (3) | `audio_whisper_small_bonsai` | `audio_whisper_small_bonsai4b` | `audio_whisper_small_qwen35_4b` |
| Whisper large-v3 (3) | `audio_whisper_large_bonsai` | `audio_whisper_large_bonsai4b` | `audio_whisper_large_qwen35_4b` |

Metrics: `transcription` (audio runs), `note_words`, `compression_ratio` and resources.
There are no reference notes yet, so `note_reference` doesn't apply; each sample's
metadata keeps its case card's reference fields for a field metric.

## Comparisons

1. **Note model:** columns of one row, same input.
2. **What transcription costs the note, within a language:** the audio rows against the
   reference transcript row, same note model. PriMock57 on 57 consultations; Egyptian
   Arabic on the 3 recordings, whose dialogues are also in the 24.
3. **Arabic against English:** the size of comparison 2 in each language, and
   reference-free note measures (failures, length, compression). Note content can't be
   compared across datasets until both have the same kind of reference.

## Caveats

- The Egyptian audio is text-to-speech and the dialogues are written, not recorded.
  Their repository says not to report scores on them as results
  (`audio/synthetic/README.md`). Three recordings are anecdotes.
- PriMock57 is real speech recorded per speaker and mixed; the Egyptian audio is one
  synthetic track. Speech quality differs as well as language.
- Arabic WER uses scribe_eval's default normalization, not the Egyptian repository's
  `scripts/arabic_normalize.py`.
- Flesch reading ease is left out for Egyptian Arabic: it uses the dataset language
  and raises for `ar`, although the note is English.
- Whisper large-v3 runs as Q5_0 and small as Q8_0; those are Scribnic's presets.
- The Egyptian repository states no licence: keep the converted data and per-sample
  outputs local.

## Run on the Mac Studio

```bash
git fetch && git checkout exp/primock57-asr-note && git -C ../scribnic pull
uv run scribe-eval prepare primock57
git clone https://github.com/Mohamed19590/spanish-project ../spanish-project
uv run python scripts/prepare_egypt_synthetic.py ../spanish-project
for e in experiments/egypt/*.toml experiments/primock57/full_*.toml; do
  uv run scribe-eval run "$e"
done
```

The Egyptian runs are short (3 recordings, 24 dialogues) and go first.
