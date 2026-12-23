# WER and CER

## TL;DR

| | |
|---|---|
| Name in experiment files | `wer`, `cer` |
| Group | `transcription` |
| Needs (predicted) | `transcript` (a `diarized_transcript` also satisfies it) |
| Needs (reference) | `transcript` |
| Scores | Per sample: errors over reference size, 0 or more (insertions can take it above 1); lower is better<br>`global`: total errors over total reference size, 0 or more; lower is better<br>`sample_mean`: mean of per-sample values, 0 or more; lower is better<br>`substitutions`, `deletions`: share of total reference size, 0 to 1; lower is better<br>`insertions`: over total reference size, 0 or more; lower is better<br>The three components appear only when every score has them |
| Implementation | `src/scribe_eval/metrics/transcription.py` (`ErrorRate`), normalization in `src/scribe_eval/metrics/text.py` and `src/scribe_eval/metrics/whisper_normalizers/`. Wraps `jiwer` (`process_words`, `process_characters`), and `num2words` outside English |
| Status | Implemented |

## Origin

- Original definition: TODO.
- Library: [jiwer](https://github.com/jitsi/jiwer).
- Normalization follows the Open ASR Leaderboard (Srivastav et al., [arXiv:2510.06961](https://arxiv.org/abs/2510.06961), 2025), through Whisper's normalizers (Radford et al., [Robust Speech Recognition via Large-Scale Weak Supervision](https://arxiv.org/abs/2212.04356), ICML 2023). Adopted in [#22](https://github.com/eljoserass/scribe_eval/pull/22).
- WER is listed for transcription in Wang et al., [An evaluation framework for ambient digital scribing tools in clinical applications](https://doi.org/10.1038/s41746-025-01622-1), npj Digital Medicine 8, 358 (2025), Table 2.

## Why it is included

## How it works

## What we verified

## Limitations
