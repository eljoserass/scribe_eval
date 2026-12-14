# Jaccard error rate (JER)

## TL;DR

| | |
|---|---|
| Name in experiment files | `jer` |
| Group | `diarization` |
| Needs (predicted) | `diarized_transcript` with start and end times |
| Needs (reference) | `diarized_transcript` with start and end times |
| Scores | Per sample: 0 to 1; lower is better<br>`mean`: lower is better |
| Implementation | `src/scribe_eval/metrics/diarization.py` (`JaccardErrorRate`). Wraps `pyannote.metrics` (`JaccardErrorRate`). Needs the `diarization` extra |
| Status | Implemented |

## Origin

- Ryant et al., [The Second DIHARD Diarization Challenge: Dataset, Task, and Baselines](https://arxiv.org/abs/1906.07839), Interspeech 2019.
- Library: [pyannote.metrics](https://github.com/pyannote/pyannote-metrics); Bredin, [pyannote.metrics: a toolkit for reproducible evaluation, diagnostic, and error analysis of speaker diarization systems](https://www.isca-archive.org/interspeech_2017/bredin17_interspeech.html), Interspeech 2017.
- Listed for diarization in Wang et al., [An evaluation framework for ambient digital scribing tools in clinical applications](https://doi.org/10.1038/s41746-025-01622-1), npj Digital Medicine 8, 358 (2025), Table 2.

## Why it is included

## How it works

## What we verified

## Limitations
