# Process CPU cores

## TL;DR

| | |
|---|---|
| Name in experiment files | `process_cpu_cores` |
| Group | `resources` |
| Needs (predicted) | — (reads telemetry) |
| Needs (reference) | — |
| Scores | Per sample: average busy CPU cores, summed over processes, 0 or more; direction: TODO<br>Aggregates: mean per process name |
| Implementation | `src/scribe_eval/metrics/resources.py` (`ProcessCpu`), reads `SampleTelemetry.processes` |
| Status | Implemented |

## Origin

- Defined by this project, from the telemetry contract (`src/scribe_eval/telemetry/__init__.py`). The code and docs cite no external source.

## Why it is included

## How it works

## What we verified

## Limitations
