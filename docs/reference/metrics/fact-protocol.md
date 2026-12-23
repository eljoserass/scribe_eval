# Two-phase fact protocol

## TL;DR

| | |
|---|---|
| Name in experiment files | TODO |
| Group | TODO |
| Needs (predicted) | `note` |
| Needs (reference) | `note`; then `transcript` for facts the reference note lacks |
| Scores | Coverage, omission, contradiction, addition: ranges TODO<br>Factual precision: correct over system facts, 0 to 1; higher is better<br>Factual recall: correct over reference facts, 0 to 1; higher is better<br>Hallucination rate: hallucinated over system facts, 0 to 1; lower is better<br>Omission rate: omitted over reference facts, 0 to 1; lower is better |
| Implementation | TODO. Needs a judge; a reimplementation, since the authors' repository has no license |
| Status | Planned ([#15](https://github.com/eljoserass/scribe_eval/issues/15)) |

## Origin

- Latif et al., [Evaluating Robustness of LLM-Based Ambient Scribes for SOAP Note Generation](https://proceedings.mlr.press/v333/latif26a.html), CHIL 2026, PMLR 333. Code: [LLM-Notes-Evaluation](https://github.com/ehsanlatif/LLM-Notes-Evaluation), no license.
- Factual precision, factual recall, hallucination rate, and omission rate: Ben Abacha et al., [Findings of ACL 2023](https://aclanthology.org/2023.findings-acl.161/), Sec. 3, added in a comment on [#15](https://github.com/eljoserass/scribe_eval/issues/15).
- Proposed in [#15](https://github.com/eljoserass/scribe_eval/issues/15).

## Why it is included

## How it works

## What we verified

## Limitations
