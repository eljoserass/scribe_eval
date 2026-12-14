# Note words

## TL;DR

| | |
|---|---|
| Name in experiment files | `note_words` |
| Group | `note_format` |
| Needs (predicted) | `note` |
| Needs (reference) | — |
| Scores | Per sample: words split on whitespace, 0 or more; direction: TODO<br>`mean`<br>`max`: the longest note |
| Implementation | `src/scribe_eval/metrics/note_format.py` (`NoteWords`). No library |
| Status | Implemented |

## Origin

- Original definition: TODO.
- Note length is a comparison baseline in Moramarco et al., [Human Evaluation and Correlation with Automatic Metrics in Consultation Note Generation](https://arxiv.org/abs/2204.00447), ACL 2022.

## Why it is included

## How it works

## What we verified

## Limitations
