# Template adherence

## TL;DR

| | |
|---|---|
| Name in experiment files | TODO |
| Group | TODO |
| Needs (predicted) | `note` |
| Needs (reference) | — (the template comes from the experiment's metric settings) |
| Scores | Section recall (required sections present), section precision (no extra sections): 0 to 1; higher is better<br>Order, empty or "Not stated" sections, limit violations: TODO<br>Judge layer: share of template requirements met, 0 to 1; higher is better |
| Implementation | TODO. Needs a template format declared in the experiment, and a judge for the second layer |
| Status | Planned ([#42](https://github.com/eljoserass/scribe_eval/issues/42)) |

## Origin

- Deterministic layer after IFEval's verifiable instructions: Zhou et al., [Instruction-Following Evaluation for Large Language Models](https://arxiv.org/abs/2311.07911), 2023.
- Judge layer after InFoBench's decomposed requirements: Qin et al., [InFoBench](https://arxiv.org/abs/2401.03601), Findings of ACL 2024.
- Wang et al., [An evaluation framework for ambient digital scribing tools in clinical applications](https://doi.org/10.1038/s41746-025-01622-1), npj Digital Medicine 8, 358 (2025), Table 2, lists structural precision and recall; neither the paper nor its code defines it, so it was skipped (`docs/metrics.md`).
- Proposed in [#42](https://github.com/eljoserass/scribe_eval/issues/42).

## Why it is included

## How it works

## What we verified

## Limitations
