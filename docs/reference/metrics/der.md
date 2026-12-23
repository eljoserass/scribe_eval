# Diarization error rate (DER)

## TL;DR

| | |
|---|---|
| Name in experiment files | `der` |
| Group | `diarization` |
| Needs (predicted) | `diarized_transcript` with start and end times |
| Needs (reference) | `diarized_transcript` with start and end times |
| Scores | Per sample: 0 or more (false alarms can take it above 1); lower is better<br>`global`: weighted by reference speech time; lower is better<br>`sample_mean`: lower is better<br>`confusion`, `false_alarm`, `missed`: each cause over total reference speech time; lower is better |
| Implementation | `src/scribe_eval/metrics/diarization.py` (`DiarizationErrorRate`). Wraps `pyannote.metrics` (`DiarizationErrorRate`, detailed). Needs the `diarization` extra |
| Status | Implemented |

## Origin

- Original definition: TODO.
- Library: [pyannote.metrics](https://github.com/pyannote/pyannote-metrics); Bredin, [pyannote.metrics: a toolkit for reproducible evaluation, diagnostic, and error analysis of speaker diarization systems](https://www.isca-archive.org/interspeech_2017/bredin17_interspeech.html), Interspeech 2017.
- Listed for diarization in Wang et al., [An evaluation framework for ambient digital scribing tools in clinical applications](https://doi.org/10.1038/s41746-025-01622-1), npj Digital Medicine 8, 358 (2025), Table 2.

## Why it is included

## How it works

## What we verified

## Limitations
