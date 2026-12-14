# Sequence repetition

## TL;DR

| | |
|---|---|
| Name in experiment files | `seq_rep`, `transcript_seq_rep` |
| Group | `note_format` (`seq_rep`); `transcription` (`transcript_seq_rep`) |
| Needs (predicted) | `note` (`seq_rep`); `transcript` (`transcript_seq_rep`) |
| Needs (reference) | — |
| Scores | Per sample: 1 minus unique word n-grams over word n-grams (n = 4 by default), from 0 toward 1; lower means less repetition<br>`mean`<br>`max`<br>`above_threshold`: samples strictly above `threshold`, only when `threshold` is set |
| Implementation | `src/scribe_eval/metrics/repetition.py` (`SequenceRepetition`) on branch `feat/repetition-metric`. No library; words after the normalization in `src/scribe_eval/metrics/text.py` |
| Status | Open PR [#64](https://github.com/eljoserass/scribe_eval/pull/64) |

## Origin

- seq-rep-n: Welleck et al., [Neural Text Generation with Unlikelihood Training](https://arxiv.org/abs/1908.04319), ICLR 2020.
- Proposed in [#59](https://github.com/eljoserass/scribe_eval/issues/59); implemented in [#64](https://github.com/eljoserass/scribe_eval/pull/64).

## Why it is included

## How it works

## What we verified

## Limitations
