# NegBLEURT

## TL;DR

| | |
|---|---|
| Name in experiment files | `negbleurt` |
| Group | `note_semantic` |
| Needs (predicted) | `note` |
| Needs (reference) | `note` |
| Scores | Per sample: unbounded, mostly 0 to 1; higher is better<br>`mean`: higher is better<br>`truncated`: number of pairs cut at `max_length` |
| Implementation | `src/scribe_eval/metrics/semantic.py` (`NegBleurt`). Wraps `transformers` (`AutoModelForSequenceClassification`), default checkpoint `tum-nlp/NegBLEURT`. Needs the `semantic` extra |
| Status | Implemented |

## Origin

- Anschütz, Miguel Lozano, and Groh, [This is not correct! Negation-aware Evaluation of Language Generation Systems](https://aclanthology.org/2023.inlg-main.12/), INLG 2023.
- Checkpoint: [tum-nlp/NegBLEURT](https://huggingface.co/tum-nlp/NegBLEURT), loaded as the model card and the [authors' code](https://github.com/MiriUll/negation_aware_evaluation) do. Weights CC BY-SA 4.0.
- Added in [#31](https://github.com/eljoserass/scribe_eval/pull/31).

## Why it is included

## How it works

## What we verified

## Limitations
