# Grounding

## TL;DR

| | |
|---|---|
| Name in experiment files | `grounding` |
| Group | `note_grounding` |
| Needs (predicted) | `note` |
| Needs (reference) | `transcript` |
| Scores | Per sample: supported facts over extracted facts, 0 to 1; higher is better<br>`mean`: each note weighs the same; 0 to 1; higher is better<br>`pooled`: each fact weighs the same; 0 to 1; higher is better |
| Implementation | `src/scribe_eval/metrics/grounding.py` (`Grounding`), judge client `src/scribe_eval/judge.py`. Prompts in English and Spanish, in the module. Needs a `[judge]` |
| Status | Implemented |

## Origin

- In the style of FActScore (Min et al., [EMNLP 2023](https://arxiv.org/abs/2305.14251)) and DocLens attribution (Xie et al., [ACL 2024](https://arxiv.org/abs/2311.09581)).
- The prompts are this project's.
- Added in [#22](https://github.com/eljoserass/scribe_eval/pull/22).

## Why it is included

## How it works

## What we verified

## Limitations
