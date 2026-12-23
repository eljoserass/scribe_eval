# Audio quality

## TL;DR

| | |
|---|---|
| Name in experiment files | TODO |
| Group | TODO |
| Needs (predicted) | — (scores a perturbed input audio) |
| Needs (reference) | Clean `audio` for PESQ, STOI, and SI-SNR; none for DNSMOS, NISQA, SQUIM, and SRMR |
| Scores | PESQ, STOI, SI-SNR: against the clean audio, only for variants that keep length and timing<br>DNSMOS, NISQA, SQUIM, SRMR: no reference<br>Ranges and directions: TODO |
| Implementation | TODO. VERSA, in its own environment |
| Status | Planned ([#16](https://github.com/eljoserass/scribe_eval/issues/16)) |

## Origin

- [VERSA](https://github.com/wavlab-speech/versa), from its v1.2.0 documentation; license unclear (MIT in the code, Apache 2.0 on GitHub).
- Papers behind each measure: TODO.
- Proposed in a comment on [#16](https://github.com/eljoserass/scribe_eval/issues/16), perturbations as independent runs.

## Why it is included

## How it works

## What we verified

## Limitations
