# Elapsed seconds

## TL;DR

| | |
|---|---|
| Name in experiment files | `elapsed_seconds` |
| Group | `resources` |
| Needs (predicted) | — (reads telemetry) |
| Needs (reference) | — |
| Scores | Per sample: seconds around the sample, measured by the harness, 0 or more; lower is better<br>`mean`<br>`p95`: 95th percentile, with 2 or more samples |
| Implementation | `src/scribe_eval/metrics/resources.py` (`ElapsedSeconds`), reads `SampleTelemetry.wall_seconds` |
| Status | Implemented |

## Origin

- Defined by this project, from the telemetry contract (`src/scribe_eval/telemetry/__init__.py`). The code and docs cite no external source.

## Why it is included

## How it works

## What we verified

## Limitations
