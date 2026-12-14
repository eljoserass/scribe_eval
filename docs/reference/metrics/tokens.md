# Token counts

## TL;DR

| | |
|---|---|
| Name in experiment files | `prompt_tokens`, `completion_tokens` |
| Group | `resources` |
| Needs (predicted) | — (reads telemetry) |
| Needs (reference) | — |
| Scores | Per sample: tokens summed across models, 0 or more; direction: TODO<br>`total`<br>`mean` |
| Implementation | `src/scribe_eval/metrics/resources.py` (`Tokens`), reads `SampleTelemetry.models` |
| Status | Implemented |

## Origin

- Defined by this project, from the telemetry contract (`src/scribe_eval/telemetry/__init__.py`). The code and docs cite no external source.

## Why it is included

## How it works

## What we verified

## Limitations
