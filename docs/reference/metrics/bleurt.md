# BLEURT

## TL;DR

| | |
|---|---|
| Name in experiment files | `bleurt` |
| Group | `note_semantic` |
| Needs (predicted) | `note` |
| Needs (reference) | `note` |
| Scores | Per sample: roughly 0 to 1, not comparable across checkpoints; higher is better<br>`mean`: higher is better<br>`truncated`: number of pairs cut at `max_length` |
| Implementation | `src/scribe_eval/metrics/semantic.py` (`Bleurt`). Wraps `bleurt-pytorch` (`BleurtForSequenceClassification`), default checkpoint `lucadiliello/BLEURT-20`. Needs the `semantic` extra |
| Status | Implemented |

## Origin

- Sellam et al., [BLEURT: Learning Robust Metrics for Text Generation](https://arxiv.org/abs/2004.04696), ACL 2020.
- Library: [bleurt-pytorch](https://github.com/lucadiliello/bleurt-pytorch) and its conversions of the official checkpoints, since Google's code needs TensorFlow.

## Why it is included

## How it works

## What we verified

## Limitations
