# Phase real-time factor

## TL;DR

| | |
|---|---|
| Name in experiment files | `phase_real_time_factor` |
| Group | `resources` |
| Needs (predicted) | — (reads telemetry) |
| Needs (reference) | `audio`, with `audio_seconds` in sample metadata; scored only when the input is audio |
| Scores | Per sample: summed phase seconds per second of audio; lower is better<br>Aggregates: one key per phase name the pipeline reports, that phase's total seconds over total audio seconds; lower is better |
| Implementation | `src/scribe_eval/metrics/resources.py` (`PhaseRealTimeFactor`), reads `SampleTelemetry.phases` |
| Status | Implemented |

## Origin

- Defined by this project, from the telemetry contract (`src/scribe_eval/telemetry/__init__.py`). The code and docs cite no external source.

## Why it is included

## How it works

## What we verified

## Limitations
