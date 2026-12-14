# Metrics

| Name | Group | Status | Page |
|---|---|---|---|
| `wer` | `transcription` | Implemented | [WER and CER](wer-cer.md) |
| `cer` | `transcription` | Implemented | [WER and CER](wer-cer.md) |
| `clinical_bertscore` | `transcription_semantic` | Implemented | [Clinical BERTScore](clinical-bertscore.md) |
| `der` | `diarization` | Implemented | [Diarization error rate (DER)](der.md) |
| `jer` | `diarization` | Implemented | [Jaccard error rate (JER)](jer.md) |
| `note_words` | `note_format` | Implemented | [Note words](note-words.md) |
| `flesch_reading_ease` | `note_format` | Implemented | [Flesch reading ease](flesch-reading-ease.md) |
| `compression_ratio` | `note_format` | Implemented | [Compression ratio](compression-ratio.md) |
| `transcript_rouge_1` | `transcription` | Implemented | [ROUGE](rouge.md) |
| `transcript_rouge_l` | `transcription` | Implemented | [ROUGE](rouge.md) |
| `rouge_1` | `note_reference` | Implemented | [ROUGE](rouge.md) |
| `rouge_2` | `note_reference` | Implemented | [ROUGE](rouge.md) |
| `rouge_l` | `note_reference` | Implemented | [ROUGE](rouge.md) |
| `transcript_bleu` | `transcription` | Implemented | [BLEU](bleu.md) |
| `bleu` | `note_reference` | Implemented | [BLEU](bleu.md) |
| `meteor` | `note_reference` | Implemented | [METEOR](meteor.md) |
| `levenshtein` | `note_reference` | Implemented | [Levenshtein distance](levenshtein.md) |
| `bertscore` | `note_semantic` | Implemented | [BERTScore](bertscore.md) |
| `bleurt` | `note_semantic` | Implemented | [BLEURT](bleurt.md) |
| `negbleurt` | `note_semantic` | Implemented | [NegBLEURT](negbleurt.md) |
| `link` | `link_correct` | Implemented | [LINK and CORRECT](link-correct.md) |
| `correct` | `link_correct` | Implemented | [LINK and CORRECT](link-correct.md) |
| `grounding` | `note_grounding` | Implemented | [Grounding](grounding.md) |
| `elapsed_seconds` | `resources` | Implemented | [Elapsed seconds](elapsed-seconds.md) |
| `real_time_factor` | `resources` | Implemented | [Real-time factor](real-time-factor.md) |
| `phase_real_time_factor` | `resources` | Implemented | [Phase real-time factor](phase-real-time-factor.md) |
| `peak_rss_bytes` | `resources` | Implemented | [Peak memory](peak-memory.md) |
| `phase_seconds` | `resources` | Implemented | [Phase seconds](phase-seconds.md) |
| `process_peak_rss_bytes` | `resources` | Implemented | [Process peak memory](process-memory.md) |
| `process_cpu_cores` | `resources` | Implemented | [Process CPU cores](process-cpu.md) |
| `prefill_tokens_per_second` | `resources` | Implemented | [Model throughput](throughput.md) |
| `generation_tokens_per_second` | `resources` | Implemented | [Model throughput](throughput.md) |
| `prompt_tokens` | `resources` | Implemented | [Token counts](tokens.md) |
| `completion_tokens` | `resources` | Implemented | [Token counts](tokens.md) |
| `seq_rep` | `note_format` | Open PR [#64](https://github.com/eljoserass/scribe_eval/pull/64) | [Sequence repetition](seq-rep.md) |
| `transcript_seq_rep` | `transcription` | Open PR [#64](https://github.com/eljoserass/scribe_eval/pull/64) | [Sequence repetition](seq-rep.md) |
| `repeated_lines` | `note_format` | Open PR [#64](https://github.com/eljoserass/scribe_eval/pull/64) | [Repeated lines](repeated-lines.md) |
| `precision` and `recall` for ROUGE | `transcription`, `note_reference` | Open PR [#57](https://github.com/eljoserass/scribe_eval/pull/57) | [ROUGE precision and recall](rouge-precision-recall.md) |
| `long_text` setting | `note_semantic` | Open PR [#65](https://github.com/eljoserass/scribe_eval/pull/65) | [Long-note scoring](long-text.md) |
| Highlight recall | TODO | Planned ([#63](https://github.com/eljoserass/scribe_eval/issues/63)) | [Highlight recall](highlight-recall.md) |
| Omissions | TODO | Planned ([#14](https://github.com/eljoserass/scribe_eval/issues/14)) | [Omissions](omissions.md) |
| Two-phase fact protocol | TODO | Planned ([#15](https://github.com/eljoserass/scribe_eval/issues/15)) | [Two-phase fact protocol](fact-protocol.md) |
| MEDCON | TODO | Planned ([#34](https://github.com/eljoserass/scribe_eval/issues/34), [#18](https://github.com/eljoserass/scribe_eval/issues/18)) | [MEDCON](medcon.md) |
| Affirmed and negated concept F1 | TODO | Planned ([#35](https://github.com/eljoserass/scribe_eval/issues/35)) | [Affirmed and negated concept F1](concept-f1-polarity.md) |
| Errors weighted by clinical severity | TODO | Planned ([#38](https://github.com/eljoserass/scribe_eval/issues/38)) | [Errors weighted by clinical severity](severity-weighted-errors.md) |
| Template adherence | TODO | Planned ([#42](https://github.com/eljoserass/scribe_eval/issues/42)) | [Template adherence](template-adherence.md) |
| Extractiveness | TODO | Planned ([#53](https://github.com/eljoserass/scribe_eval/issues/53)) | [Extractiveness](extractiveness.md) |
| Medical term errors | TODO | Planned ([#62](https://github.com/eljoserass/scribe_eval/issues/62)) | [Medical term errors](medical-term-errors.md) |
| Calibration | TODO | Planned ([#56](https://github.com/eljoserass/scribe_eval/issues/56)) | [Calibration](calibration.md) |
| Streaming latency and stability | TODO | Planned ([#24](https://github.com/eljoserass/scribe_eval/issues/24)) | [Streaming latency and stability](streaming.md) |
| Audio quality | TODO | Planned ([#16](https://github.com/eljoserass/scribe_eval/issues/16)) | [Audio quality](audio-quality.md) |
| ADS judge dimensions | TODO | Planned ([#12](https://github.com/eljoserass/scribe_eval/issues/12)) | [ADS judge dimensions](ads-judge.md) |
| Exact clinical values | TODO | Planned (no issue yet) | [Exact clinical values](exact-clinical-values.md) |

## Page template

- **TL;DR**: names, group, inputs, scores, implementation, and status.
- **Origin**: who proposed it and where, and the issue or PR that added it.
- **Why it is included**: the paper or finding that motivates it.
- **How it works**: how it is computed here, with its defaults and languages.
- **What we verified**: checks against published numbers or known cases.
- **Limitations**: what it misses.
