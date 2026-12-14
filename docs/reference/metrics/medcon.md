# MEDCON

## TL;DR

| | |
|---|---|
| Name in experiment files | TODO |
| Group | TODO |
| Needs (predicted) | `note` |
| Needs (reference) | `note` |
| Scores | F1 between the UMLS concept sets of the generated and reference notes, restricted to some semantic groups, 0 to 1; higher is better |
| Implementation | TODO. Extractor undecided: QuickUMLS (needs a UMLS licence) or scispaCy, shared with affirmed and negated concept F1 |
| Status | Planned ([#34](https://github.com/eljoserass/scribe_eval/issues/34), [#18](https://github.com/eljoserass/scribe_eval/issues/18)) |

## Origin

- ACI-BENCH: Yim et al., [ACI-BENCH](https://arxiv.org/abs/2306.02022), Scientific Data 2023.
- Original extractor: [QuickUMLS](https://github.com/Georgetown-IR-Lab/QuickUMLS).
- Proposed in [#34](https://github.com/eljoserass/scribe_eval/issues/34); also named in [#18](https://github.com/eljoserass/scribe_eval/issues/18) and in the 0.2.0 plan in `docs/roadmap.md`.

## Why it is included

## How it works

## What we verified

## Limitations
