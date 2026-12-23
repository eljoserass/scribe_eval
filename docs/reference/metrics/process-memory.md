# Process peak memory

## TL;DR

| | |
|---|---|
| Name in experiment files | `process_peak_rss_bytes` |
| Group | `resources` |
| Needs (predicted) | — (reads telemetry) |
| Needs (reference) | — |
| Scores | Per sample: the highest peak RSS among processes, in bytes; lower is better<br>Aggregates: the highest peak per process name; lower is better |
| Implementation | `src/scribe_eval/metrics/resources.py` (`ProcessMemory`), reads `SampleTelemetry.processes` |
| Status | Implemented |

## Origin

- Defined by this project, from the telemetry contract (`src/scribe_eval/telemetry/__init__.py`). The code and docs cite no external source.

## Why it is included

## How it works

## What we verified

## Limitations
