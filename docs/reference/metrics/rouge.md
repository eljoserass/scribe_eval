# ROUGE

## TL;DR

| | |
|---|---|
| Name in experiment files | `transcript_rouge_1`, `transcript_rouge_l`; `rouge_1`, `rouge_2`, `rouge_l` |
| Group | `transcription` (`transcript_rouge_*`); `note_reference` (`rouge_*`) |
| Needs (predicted) | `transcript` (`transcript_rouge_*`); `note` (`rouge_*`) |
| Needs (reference) | `transcript` (`transcript_rouge_*`); `note` (`rouge_*`) |
| Scores | Per sample: F1, 0 to 1; higher is better<br>`mean`: 0 to 1; higher is better |
| Implementation | `src/scribe_eval/metrics/overlap.py` (`Rouge`). Wraps `rouge-score` (`RougeScorer`), with its own tokenizer in English and `_WordTokenizer` in other languages |
| Status | Implemented |

## Origin

- Lin, [ROUGE: A Package for Automatic Evaluation of Summaries](https://aclanthology.org/W04-1013/), ACL Workshop 2004.
- Library: [rouge-score](https://github.com/google-research/google-research/tree/master/rouge).
- Listed for transcription and for relevance and completeness in Wang et al., [An evaluation framework for ambient digital scribing tools in clinical applications](https://doi.org/10.1038/s41746-025-01622-1), npj Digital Medicine 8, 358 (2025), Table 2.

## Why it is included

## How it works

## What we verified

## Limitations
