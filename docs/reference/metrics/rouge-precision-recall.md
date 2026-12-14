# ROUGE precision and recall

## TL;DR

| | |
|---|---|
| Name in experiment files | `transcript_rouge_1`, `transcript_rouge_l`, `rouge_1`, `rouge_2`, `rouge_l` (names unchanged) |
| Group | `transcription`, `note_reference` |
| Needs (predicted) | `transcript` (`transcript_rouge_*`); `note` (`rouge_*`) |
| Needs (reference) | `transcript` (`transcript_rouge_*`); `note` (`rouge_*`) |
| Scores | Adds `precision` and `recall` to each score's details, 0 to 1<br>Adds aggregates `precision` and `recall`, their means, 0 to 1, when every score has them; higher is better<br>`mean` (F1) unchanged |
| Implementation | `src/scribe_eval/metrics/overlap.py` (`Rouge`) on branch `feat/rouge-precision-recall`. Wraps `rouge-score` |
| Status | Open PR [#57](https://github.com/eljoserass/scribe_eval/pull/57) |

## Origin

- ROUGE: Lin, [ACL Workshop 2004](https://aclanthology.org/W04-1013/); rouge-score already computes precision and recall.
- [#57](https://github.com/eljoserass/scribe_eval/pull/57) cites Moramarco et al., [ACL 2022](https://arxiv.org/abs/2204.00447), Table 6.
- ROUGE-1 recall is a candidate in `docs/roadmap.md`, from Ben Abacha et al., [Findings of ACL 2023](https://aclanthology.org/2023.findings-acl.161/).

## Why it is included

## How it works

## What we verified

## Limitations
