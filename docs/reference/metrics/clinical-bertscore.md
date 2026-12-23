# Clinical BERTScore

## TL;DR

| | |
|---|---|
| Name in experiment files | `clinical_bertscore` |
| Group | `transcription_semantic` |
| Needs (predicted) | `transcript` |
| Needs (reference) | `transcript` |
| Scores | Per sample: at most 1; higher is better<br>`global`: weighted by reference words; higher is better<br>`sample_mean`: higher is better<br>`bertscore_global`: plain BERTScore F1 over the same utterance pairs, weighted by reference words; higher is better |
| Implementation | `src/scribe_eval/metrics/clinical_bertscore.py` (`ClinicalBertScore`). Wraps `bert-score` (`bert_score.utils`) and `jiwer` (word alignment). Term list `src/scribe_eval/metrics/assets/medical_terms_en.txt`. Needs the `semantic` extra |
| Status | Implemented |

## Origin

- Shor et al., [Clinical BERTScore: An Improved Measure of Automatic Speech Recognition Performance in Clinical Settings](https://arxiv.org/abs/2303.05737), ClinicalNLP 2023. The paper released no code.
- Built on BERTScore (Zhang et al., [ICLR 2020](https://arxiv.org/abs/1904.09675)) through the [bert-score](https://github.com/Tiiiger/bert_score) package.
- Medical term list: [MedWER](https://github.com/Nordis-Tech/medwer), commit `dd03862a4800a798c8da1a649ff24a27f2cfc355`; see `src/scribe_eval/metrics/assets/NOTICE`.

## Why it is included

## How it works

## What we verified

## Limitations
