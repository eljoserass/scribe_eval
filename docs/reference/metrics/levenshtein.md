# Levenshtein distance

## TL;DR

| | |
|---|---|
| Name in experiment files | `levenshtein` |
| Group | `note_reference` |
| Needs (predicted) | `note` |
| Needs (reference) | `note` |
| Scores | Per sample: character edits, 0 or more; lower is better<br>`mean`: mean edits; lower is better<br>`per_character`: total edits over total size (the longer text of each pair), 0 to 1; lower is better |
| Implementation | `src/scribe_eval/metrics/overlap.py` (`Levenshtein`). Wraps `rapidfuzz` (`Levenshtein.distance`) |
| Status | Implemented |

## Origin

- Original definition: TODO.
- Applied to consultation notes in Moramarco et al., [Human Evaluation and Correlation with Automatic Metrics in Consultation Note Generation](https://arxiv.org/abs/2204.00447), ACL 2022.
- Library: [RapidFuzz](https://github.com/rapidfuzz/RapidFuzz).

## Why it is included

## How it works

## What we verified

## Limitations
