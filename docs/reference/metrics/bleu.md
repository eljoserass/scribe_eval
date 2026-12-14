# BLEU

## TL;DR

| | |
|---|---|
| Name in experiment files | `transcript_bleu`; `bleu` |
| Group | `transcription` (`transcript_bleu`); `note_reference` (`bleu`) |
| Needs (predicted) | `transcript` (`transcript_bleu`); `note` (`bleu`) |
| Needs (reference) | `transcript` (`transcript_bleu`); `note` (`bleu`) |
| Scores | Per sample: sentence BLEU, 0 to 100; higher is better<br>`corpus`: corpus BLEU from summed n-gram counts, 0 to 100; higher is better<br>`mean`: mean sentence BLEU, 0 to 100; higher is better |
| Implementation | `src/scribe_eval/metrics/overlap.py` (`Bleu`). Wraps `sacrebleu` (`BLEU(effective_order=True)`; corpus BLEU with `smooth_method="exp"`) |
| Status | Implemented |

## Origin

- Papineni et al., [BLEU: a Method for Automatic Evaluation of Machine Translation](https://aclanthology.org/P02-1040/), ACL 2002.
- Computed with sacrebleu, as in Post, [A Call for Clarity in Reporting BLEU Scores](https://aclanthology.org/W18-6319/), WMT 2018.
- Listed for transcription and for relevance and completeness in Wang et al., [An evaluation framework for ambient digital scribing tools in clinical applications](https://doi.org/10.1038/s41746-025-01622-1), npj Digital Medicine 8, 358 (2025), Table 2.

## Why it is included

## How it works

## What we verified

## Limitations
