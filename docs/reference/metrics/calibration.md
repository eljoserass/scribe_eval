# Calibration

## TL;DR

| | |
|---|---|
| Name in experiment files | TODO |
| Group | TODO |
| Needs (predicted) | `transcript` and `note`, with token probabilities or log-probabilities in the telemetry contract (not there yet) |
| Needs (reference) | `transcript` |
| Scores | Expected calibration error of word confidences against ASR errors: range TODO; lower is better<br>Low-confidence note statements against unsupported ones: TODO |
| Implementation | TODO |
| Status | Planned ([#56](https://github.com/eljoserass/scribe_eval/issues/56)) |

## Origin

- Source: TODO; the issue cites no paper.
- Confidences: Whisper's token probabilities and llama-server's log-probabilities.
- Proposed in [#56](https://github.com/eljoserass/scribe_eval/issues/56).

## Why it is included

## How it works

## What we verified

## Limitations
