# Long-note scoring

## TL;DR

| | |
|---|---|
| Name in experiment files | `long_text`, a setting of `[metric_settings.bertscore]`, `[metric_settings.bleurt]`, and `[metric_settings.negbleurt]`: `truncate` (default, all three), `window` (`bertscore`), `sentences` (`bleurt`, `negbleurt`), `chunks` (`bleurt`) |
| Group | `note_semantic` |
| Needs (predicted) | `note` |
| Needs (reference) | `note` |
| Scores | Per sample: the metric's own value<br>`truncated`: kept; 0 with `window`<br>`windowed`: `bertscore` with `window`, number of pairs that needed windows<br>`pairs`: `bleurt` and `negbleurt` with `sentences` or `chunks`, total pairs scored<br>`precision`, `recall`: `bleurt` and `negbleurt` with `sentences`, means; higher is better |
| Implementation | `src/scribe_eval/metrics/long_text.py` and `src/scribe_eval/metrics/semantic.py` on branch `feat/long-text-scoring`. Uses NLTK's Punkt (`sent_tokenize`) and `bert-score` (`bert_encode`, `greedy_cos_idf`) |
| Status | Open PR [#65](https://github.com/eljoserass/scribe_eval/pull/65) |

## Origin

- `window`: MedBERTScore-SP, Ben Abacha et al., [An Investigation of Evaluation Methods in Automatic Medical Note Generation](https://aclanthology.org/2023.findings-acl.161/), Findings of ACL 2023.
- `sentences`: SMART-1, Amplayo et al., [SMART: Sentences as Basic Units for Text Evaluation](https://arxiv.org/abs/2208.01030), ICLR 2023.
- `chunks`: AlignScore's aggregation, Zha et al., [AlignScore: Evaluating Factual Consistency with A Unified Alignment Function](https://arxiv.org/abs/2305.16739), ACL 2023.
- Proposed in [#58](https://github.com/eljoserass/scribe_eval/issues/58) and [#37](https://github.com/eljoserass/scribe_eval/issues/37).

## Why it is included

## How it works

## What we verified

## Limitations
