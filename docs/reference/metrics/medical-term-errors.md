# Medical term errors

## TL;DR

| | |
|---|---|
| Name in experiment files | TODO |
| Group | TODO |
| Needs (predicted) | `transcript` |
| Needs (reference) | `transcript`, and a term list with categories written by the dataset's converter; n/a without one |
| Scores | M-WER (errors on medical words only), Drug M-WER, M-CER, per-category M-WER (drugs, conditions, symptoms, anatomy, clinical): ranges TODO; lower is better<br>Occurrence-weighted token recall, binary entity recall: ranges TODO; higher is better |
| Implementation | TODO. Omi Health's evaluation code, vendored under its MIT notice |
| Status | Planned ([#62](https://github.com/eljoserass/scribe_eval/issues/62)) |

## Origin

- Omi Health, [medical-STT-eval](https://github.com/Omi-Health/medical-STT-eval), MIT, not peer reviewed.
- Its term list: 179 terms with categories, hand-curated from PriMock57's reference transcripts.
- An earlier `medical_term_wer`, built on MedWER, was removed in [#28](https://github.com/eljoserass/scribe_eval/pull/28).
- Proposed in [#62](https://github.com/eljoserass/scribe_eval/issues/62).

## Why it is included

## How it works

## What we verified

## Limitations
