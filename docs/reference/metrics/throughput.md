# Model throughput

## TL;DR

| | |
|---|---|
| Name in experiment files | `prefill_tokens_per_second`, `generation_tokens_per_second` |
| Group | `resources` |
| Needs (predicted) | — (reads telemetry) |
| Needs (reference) | — |
| Scores | Per sample: tokens per second, from the first model that reports it; higher is better<br>`mean`: higher is better |
| Implementation | `src/scribe_eval/metrics/resources.py` (`Throughput`), reads `SampleTelemetry.models` |
| Status | Implemented |

## Origin

- Defined by this project, from the telemetry contract (`src/scribe_eval/telemetry/__init__.py`). The code and docs cite no external source.

## Why it is included

## How it works

## What we verified

## Limitations
