# METEOR

## TL;DR

| | |
|---|---|
| Name in experiment files | `meteor` |
| Group | `note_reference` |
| Needs (predicted) | `note` |
| Needs (reference) | `note` |
| Scores | Per sample: 0 to 1; higher is better<br>`mean`: higher is better |
| Implementation | `src/scribe_eval/metrics/overlap.py` (`Meteor`). Wraps `nltk` (`meteor_score`, with WordNet downloaded on first use) |
| Status | Implemented |

## Origin

- Banerjee and Lavie, [METEOR: An Automatic Metric for MT Evaluation with Improved Correlation with Human Judgments](https://aclanthology.org/W05-0909/), ACL Workshop 2005.
- Library: [NLTK](https://github.com/nltk/nltk).
- Listed for relevance and completeness in Wang et al., [An evaluation framework for ambient digital scribing tools in clinical applications](https://doi.org/10.1038/s41746-025-01622-1), npj Digital Medicine 8, 358 (2025), Table 2.

## Why it is included

## How it works

## What we verified

## Limitations
