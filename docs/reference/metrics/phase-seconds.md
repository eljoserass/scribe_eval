# Phase seconds

## TL;DR

| | |
|---|---|
| Name in experiment files | `phase_seconds` |
| Group | `resources` |
| Needs (predicted) | — (reads telemetry) |
| Needs (reference) | — |
| Scores | Per sample: summed phase seconds; lower is better<br>Aggregates: mean seconds per phase name; lower is better |
| Implementation | `src/scribe_eval/metrics/resources.py` (`PhaseSeconds`), reads `SampleTelemetry.phases` |
| Status | Implemented |

## Origin

- Defined by this project, from the telemetry contract (`src/scribe_eval/telemetry/__init__.py`). The code and docs cite no external source.

## Why it is included

## How it works

## What we verified

## Limitations
