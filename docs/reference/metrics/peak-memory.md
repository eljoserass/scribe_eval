# Peak memory

## TL;DR

| | |
|---|---|
| Name in experiment files | `peak_rss_bytes` |
| Group | `resources` |
| Needs (predicted) | — (reads telemetry) |
| Needs (reference) | — |
| Scores | Per sample: peak RSS of the pipeline's processes together, in bytes; lower is better<br>`max`: the highest peak |
| Implementation | `src/scribe_eval/metrics/resources.py` (`PeakMemory`), reads `SampleTelemetry.peak_rss_bytes` |
| Status | Implemented |

## Origin

- Defined by this project, from the telemetry contract (`src/scribe_eval/telemetry/__init__.py`). The code and docs cite no external source.

## Why it is included

## How it works

## What we verified

## Limitations
