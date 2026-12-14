# BERTScore

## TL;DR

| | |
|---|---|
| Name in experiment files | `bertscore` |
| Group | `note_semantic` |
| Needs (predicted) | `note` |
| Needs (reference) | `note` |
| Scores | Per sample: F1, at most 1; higher is better<br>`mean`: mean F1; higher is better<br>`precision`, `recall`: means, at most 1; higher is better<br>`truncated`: number of samples with an input past the model's limit |
| Implementation | `src/scribe_eval/metrics/semantic.py` (`BertScore`). Wraps `bert-score` (`BERTScorer`). Needs the `semantic` extra |
| Status | Implemented |

## Origin

- Zhang et al., [BERTScore: Evaluating Text Generation with BERT](https://arxiv.org/abs/1904.09675), ICLR 2020.
- Library: the authors' [bert-score](https://github.com/Tiiiger/bert_score) package.
- Listed for coherence and for relevance and completeness in Wang et al., [An evaluation framework for ambient digital scribing tools in clinical applications](https://doi.org/10.1038/s41746-025-01622-1), npj Digital Medicine 8, 358 (2025), Table 2.

## Why it is included

## How it works

## What we verified

## Limitations
