# Real-time factor

## TL;DR

| | |
|---|---|
| Name in experiment files | `real_time_factor` |
| Group | `resources` |
| Needs (predicted) | — (reads telemetry) |
| Needs (reference) | `audio`, with `audio_seconds` in sample metadata; scored only when the input is audio |
| Scores | Per sample: wall seconds per second of audio, 0 or more; below 1 is faster than real time; lower is better<br>`global`: total wall seconds over total audio seconds |
| Implementation | `src/scribe_eval/metrics/resources.py` (`RealTimeFactor`), reads `SampleTelemetry.wall_seconds` |
| Status | Implemented |

## Origin

- Defined by this project, from the telemetry contract (`src/scribe_eval/telemetry/__init__.py`). The code and docs cite no external source.

## Why it is included

## How it works

## What we verified

## Limitations
