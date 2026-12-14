# LINK and CORRECT

## TL;DR

| | |
|---|---|
| Name in experiment files | `link`, `correct` |
| Group | `link_correct` |
| Needs (predicted) | `note` |
| Needs (reference) | `note` |
| Scores | `link` per sample: 0 to 1; higher is better<br>`correct` per sample: 0 to 1; higher is better<br>`mean` for each: higher is better |
| Implementation | `src/scribe_eval/metrics/link_correct.py` (`LinkCorrect`), judge client `src/scribe_eval/judge.py`. Prompts fetched from ADS_evaluation at commit `392de464b50d12445b2385a7735a2d3f8f26e8cf`. Needs a `[judge]` |
| Status | Implemented |

## Origin

- Wang et al., [An evaluation framework for ambient digital scribing tools in clinical applications](https://doi.org/10.1038/s41746-025-01622-1), npj Digital Medicine 8, 358 (2025).
- Replicates their code, [ADS_evaluation](https://github.com/AutoEvaluation/ADS_evaluation).

## Why it is included

## How it works

## What we verified

## Limitations
