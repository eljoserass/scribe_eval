# Metrics

Each metric declares what it needs and how it aggregates. Experiments can name a
metric or a whole group. Nothing here measures clinical safety yet.

## Available

| Group | Metric | Predicted | Reference | Aggregates |
| --- | --- | --- | --- | --- |
| `transcription` | `wer`, `cer` | `transcript` | `transcript` | Global, sample mean |
| `transcription` | `transcript_rouge_1`, `transcript_rouge_l` | `transcript` | `transcript` | Mean |
| `transcription` | `transcript_bleu` | `transcript` | `transcript` | Corpus, mean |
| `transcription_semantic` | `clinical_bertscore` | `transcript` | `transcript` | Global, sample mean |
| `diarization` | `der` | `diarized_transcript` | `diarized_transcript` | Global, by cause |
| `diarization` | `jer` | `diarized_transcript` | `diarized_transcript` | Mean |
| `note_format` | `note_words` | `note` | — | Mean, max |
| `note_format` | `flesch_reading_ease` | `note` | — | Mean |
| `note_format` | `compression_ratio` | `note` | `transcript` | Global |
| `note_reference` | `rouge_1`, `rouge_2`, `rouge_l` | `note` | `note` | Mean |
| `note_reference` | `bleu` | `note` | `note` | Corpus, mean |
| `note_reference` | `meteor` | `note` | `note` | Mean |
| `note_reference` | `levenshtein` | `note` | `note` | Mean, per character |
| `published_comparison` | `rouge_lsum` | `note` | `note` | Mean |
| `note_semantic` | `bertscore` | `note` | `note` | Mean, with precision and recall |
| `note_semantic` | `bleurt` | `note` | `note` | Mean |
| `note_semantic` | `negbleurt` | `note` | `note` | Mean |
| `link_correct` | `link`, `correct` | `note` | `note` | Mean |
| `note_grounding` | `grounding` | `note` | `transcript` | Mean, pooled |
| `facts` | `fact_coverage` | `note` | `facts` | Mean, pooled, by severity, share missing a critical fact |
| `facts` | `transcript_fact_coverage` | `transcript` | `facts` | As above |
| `note_review` | `listed_facts` | `note` | — | Mean, total |
| `note_review` | `reported_missing` | `note` | — | Mean, total, share of listed |
| `note_review` | `review_failed` | `note` | — | Mean, total |
| `note_review` | `listed_fact_coverage`, `draft_fact_coverage` | `note` | `facts` | As `fact_coverage` |
| `note_review` | `listed_fact_grounding` | `note` | `transcript` | Mean, pooled |
| `note_review` | `missing_fact_precision`, `missing_fact_recall` | `note` | — | Mean, pooled, pooled counting only absent facts |
| `resources` | `elapsed_seconds` | — | — | Mean, p95 |
| `resources` | `real_time_factor` | — | `audio` | Global |
| `resources` | `peak_rss_bytes` | — | — | Max |
| `resources` | `phase_seconds` | — | — | Mean per phase |
| `resources` | `phase_real_time_factor` | — | `audio` | Global per phase |
| `resources` | `process_peak_rss_bytes` | — | — | Max per process |
| `resources` | `process_cpu_cores` | — | — | Mean per process |
| `resources` | `prefill_tokens_per_second`, `generation_tokens_per_second` | — | — | Mean |
| `resources` | `prompt_tokens`, `completion_tokens` | — | — | Total, mean |

Reproducibility comes first: metrics use the standard library for each measure.
Every metric fails somewhere, so read several together.

`rouge_lsum` runs only when an experiment names it. It is there to compare with
ACI-BENCH's paper, whose ROUGE-L is this measure, and it rewards line breaks that
follow the reference's layout: the paper's GPT-4 notes score 45.97 as published and
42.56 with line breaks removed. See [ACI-BENCH](datasets.md#aci-bench).

## Coverage of the ADS framework

Wang et al.'s Table 2, the reference for what to measure.

| Aspect | Their metrics | Status |
| --- | --- | --- |
| Transcription | WER, ROUGE, BLEU | Done |
| Diarization | DER, JER | Done, with the `diarization` extra. Not tried on a real run yet |
| Diarization | Confusion matrix | Planned |
| Fluency | Perplexity (GPT-2) | Skipped for now: fluency isn't the risk in a clinical note |
| Coherence | BERTScore | Done, with the `semantic` extra |
| Clarity | Flesch reading ease | Done. No score in languages `textstat` has no formula for, such as Arabic |
| Brevity | Compression ratio | Done. They don't define it; this is note words over conversation words |
| Structuring | Structural precision/recall | Skipped: neither the paper nor its code defines it. Their judge rates structuring, planned below |
| Relevance, completeness | ROUGE, BLEU, METEOR, BERTScore | Done |
| Factuality | LINK, CORRECT | Done, replicating their code, with a swappable judge |
| Factuality without a reference note | — | `grounding`, this project's prompts. Not validated |
| Toxicity | toxic-bert | Skipped for now: near zero on clinical notes |
| Human, LLM judges, simulations | Scorecards, rubrics, perturbations | Later |

## Reproducing published numbers

Checked against the 285 notes scored in PriMock57's `metric-scores.json`.

| Metric | Identical values | Rank correlation |
| --- | --- | --- |
| `levenshtein` | 285 | 1.00 |
| `bleu` | 285 | 1.00 |
| `rouge_l` | 128 | 0.99 |
| `rouge_2` | 167 | 0.99 |
| `rouge_1` | 81 | 0.99 |
| `meteor` | 38 | 0.82 |

ROUGE differs slightly in tokenization. METEOR differs more, and its mean is 0.44 against
their 0.33, so it isn't comparable across implementations.

## Rules

- **Global and sample mean.** Global WER is total errors over total words. The sample
  mean gives a short consultation the same weight as a long one. Global WER also
  splits into substitution, deletion, and insertion rates.
- **Normalization is part of the metric,** applied equally to prediction and
  reference. It follows the Open ASR Leaderboard, through Whisper's normalizers,
  copied verbatim from a pinned commit:
  - English: `EnglishTextNormalizer`. Lowercase, no punctuation, no hesitations,
    numbers as digits, American spelling.
  - Other languages: `BasicTextNormalizer`, keeping accents, after `num2words` spells
    digits out. No standard list of hesitations exists outside English, so they stay.

  Human transcripts keep every "um" and ASR drops them, which isn't an error: on two
  PriMock57 consultations they added about 3.6 points of WER. Changing normalization
  means bumping the metric's `version`, which `manifest.json` records.
- **Failed runs.** Artifact metrics still score what exists. Metrics that need no
  artifact only count successful runs. `n_failed` always sits next to the numbers.
- **Same language.** A reference metric means nothing if the note and the reference
  are in different languages.
- **`resources`** read the [telemetry contract](architecture.md#telemetry), so they
  work for any pipeline that fills it in. Only `elapsed_seconds` and `real_time_factor`
  work for every pipeline, because the harness measures them. The rest are `n/a` when
  a pipeline doesn't report them. Memory is sampled RSS of the pipeline's processes,
  not the whole machine, and may double count shared pages. For Scribnic that includes
  the client, about 0.12 GB. Model loading is in `startup.jsonl`, not here.
- **A reviewed note is one phase.** When a note step makes several calls, its seconds
  and tokens are their sums, and its speeds come from the sums. `prompt_tokens` counts
  the transcript once per call that includes it, even where the server reused it.
- **Peak memory and order.** Unless `isolate_samples = true`, a sample inherits what
  earlier ones left, so peaks mix consultation length with order. The report's RAM
  start and end columns show what stayed.

## LINK and CORRECT

`link` and `correct` replicate Wang et al.'s fact metrics, as in
[ADS_evaluation](https://github.com/AutoEvaluation/ADS_evaluation). A judge extracts facts
from the generated and reference notes, then checks each generated fact, one call each.

```text
CORRECT = supported / generated facts
LINK = min(1, supported / reference facts)
```

Their repository has no license, so its prompts aren't copied here. They're fetched
verbatim from a pinned commit on first use, into `~/.cache/scribe_eval`.

Differences from their setup: the judge model is ours to choose, at temperature 0 instead
of 0.7. The server enforces the JSON shape, and a bad answer fails scoring instead of
counting as `NO`. Compare scores only between runs with the same judge.

The judge is any OpenAI-compatible server, set in `[judge]`. It must be local unless
`allow_remote = true`, since prompts contain clinical text. Answers are cached in
`judge_cache.jsonl`, so `scribe-eval score` costs nothing the second time.

`context_tokens` in `[judge]` is required: the server's context, in tokens. Ollama
defaults to 4,096 and cuts longer prompts without an error, so the judge fails an
answer whose prompt reached the limit. Set it to the server's real context; a larger
number hides the cut. Answers that miss a required key or label aren't cached.

```bash
llama-server -m Qwen3.5-4B-Q8_0.gguf --port 8090 --alias judge -c 16384 --cache-ram 0
```

## Grounding

`grounding` asks how much of a note the reference transcript supports, in the style of
[FActScore](https://arxiv.org/abs/2305.14251) and DocLens attribution. It needs no
reference note, so it applies to TEME-v1. A judge splits the note into atomic facts,
then checks each against the whole transcript, one call each.

```text
grounding = supported facts / extracted facts
```

- **Prompts** are this project's, in English and Spanish, chosen by the dataset's
  language. Another language fails validation. Changing a prompt means bumping
  `version`.
- **Speakers** are shown when the reference has them, so a symptom the doctor asks
  about isn't read as one the patient has.
- **The transcript leads each verdict prompt,** so a server's prompt cache reuses it
  across one note's facts. Keep the cache on for the judge, unlike for the pipeline.
- **Aggregates:** `mean` weighs each note equally; `pooled` weighs each fact.
- **Limits.** It measures precision, not completeness: a short, vague note scores
  well. `note_words` should sit beside it. Against the reference transcript, an
  unsupported fact may come from the note step or from transcription errors; the
  attribution metric planned below separates them. A note with no facts gets no score.
- **Not validated.** Neither the prompts nor any judge model have been checked against
  human judgments. PriMock57's incorrect-statement annotations are the planned check.

## Fact coverage

`fact_coverage` names the facts of a consultation that a note leaves out or only half
states. `transcript_fact_coverage` asks the same of a transcript. Both need facts in
the dataset, such as PriMock57's from OmissionBench (see
[datasets](datasets.md#facts-from-omissionbench)), and a judge.

Why facts: the main failure of scribes is leaving things out, and judges asked "is
anything missing?" score near chance on it, 0.50 to 0.63 in
[OmissionBench](https://arxiv.org/abs/2608.31016). Listing the facts first and asking
about each one recovers much of it.

How it works: the judge reads the text, then up to 40 facts (`facts_per_call`),
numbered and without their severity. It labels each one `full`, `partial` (something
material lost or weakened, with a quote of what is there), or `absent`. The server
enforces the labels; a missing or unknown one fails scoring. Wrong claims a note must
not make are in the facts but not checked yet.

```text
coverage = facts stated in full / facts checked
```

A partly stated fact never counts as stated: a lost dose, a swapped drug, or a
hardened hedge is what this metric exists to catch.

- **The output is the list.** Each row of `scores.jsonl` names every `absent_facts`
  and `partial_facts` entry with its text, and each partial one with its quote, or a
  note that the quote isn't in the text. `missing_graded_critical` lists the facts
  graded critical that aren't stated in full. `not_stated_ungraded` counts the rest
  that have no grade: 79% of PriMock57's facts have none, so an empty critical list
  never means nothing important is missing.
- **Aggregates:** `mean` per sample; `stated`, `partial`, and `absent`, pooled over
  facts; `critical_stated` and the like per severity; `missing_graded_critical`, the
  share of samples with a graded critical fact that leave one not stated.
- **Coverage doesn't rank scribes.** Fact sheets are fine-grained, about 38 facts per
  PriMock57 consultation, and a good note leaves many out on purpose. Low coverage
  on a real note often means the list is finer than any note, not that the note is
  bad. Read the named facts.
- **Prompts** adapt OmissionBench's `pipeline_check_tri` from commit `bd64b4e` of
  [their harness](https://github.com/composo-ai/omission-bench) (MIT, Composo
  Limited; license in `metrics/assets/omissionbench/`). The instructions are theirs,
  verbatim for notes; the answer adds the quotes. For transcripts the wording says
  transcript, and the transcript comes first so a server can reuse it.
- **What differs from their pipeline:** facts come from the published sheet instead
  of their extraction and audit stages; there is no second look, since nothing can
  check that a rescuing quote carries the fact's own content; any bad answer fails.
- **Languages.** Facts are English. Text in another language still scores, with
  `checked: false` in the manifest; Spanish was checked only as below.
- **Judge context.** The longest PriMock57 prompt is a transcript with 40 facts,
  about 6,000 tokens. Set `context_tokens`; see [the judge](#link-and-correct).
- **Output length.** Set `max_tokens` in `[judge.options]`, so a call that never stops
  ends as a failed answer.

### Checked

On public data, through `claude -p` (effort low, sampling not fixable) behind a
loopback adapter speaking the OpenAI protocol. Items and success rules were fixed
before judging; a token budget limited how many ran.

| Check | `claude-haiku-5-5` | `claude-opus-5-5` |
| --- | --- | --- |
| 15 changes planted in 2 Spanish transcripts of PriMock57 consultations: named partial or absent, and stated in the clean transcript | 9/15 | 13/15 |
| Facts named partial or absent on the 2 clean transcripts | 14/75 (19%) | 2/75 (3%) |
| Agreement between the two, all 150 verdicts | 124/150 | |
| OmissionBench's PriMock57 complete omissions, 7 pairs from the first 4 consultations by ID: removed fact named partial or absent | 7/7 | 7/7 |
| Same errored notes with a graded critical fact not stated | 3/7 | 3/7 |
| Their clean twins with a graded critical fact not stated | 1/4 | 0/4 |
| Facts named partial or absent on those clean twins | 20/175 (11%) | 14/175 (8%) |
| Agreement between the two on those 11 notes | 453/476 | |

The rule fixed beforehand, at least 12 of 15 changes and at most 10% of clean facts,
is met by Opus and not by Haiku. Opus missed "non-smoker" becoming "ex-smoker" and
the A&E instruction becoming an urgent appointment; Haiku missed those and four more.

So the result depends on the judge. Use one at the level of Opus 5.5, name it beside
every result, and never compare coverage from different judges. These 15 changes also
led to the three-way answers, so they are not an independent test of them.

Version 1, with a binary check and a second look, ran 19 of 40 sampled OmissionBench
pairs, in consultation ID order until the budget ran out, with Haiku. It flagged 9
errored notes, against 6 for their pipeline's released verdicts on the same pairs:
5 against 2 discordant pairs, exact McNemar p = 0.45, with different judges, so no
difference is shown. On real PriMock57 notes it gave 71% coverage to 4 clinician
notes and 70% to 4 notes from a small local model.

Not checked: other judges, other languages, other datasets, agreement with
clinicians, and whether 40 facts per call changes three-way answers. Asked twice about
18 notes of 3 PriMock57 consultations, in English and Spanish, Opus changed 28 of 678
answers (4%). Haiku, asked twice about 2 notes, changed 16 of 69. For the binary check of version 1, asking about one fact
per call changed 2 of 20 answers, and repeating the grouped call changed none.

## Note review

Some workflows review their own note: the model lists the facts of the consultation,
looks for each one in its draft, and adds or reports the ones it doesn't find. These
metrics tell which part of that works. They read `Note.review`, which today only
Scribnic fills in.

| Question | Metric | Judge |
| --- | --- | --- |
| How many facts did the model list? | `listed_facts` | No |
| How many did it say were missing? | `reported_missing` | No |
| Did the review break, leaving the draft as the note? | `review_failed` | No |
| Does its list hold the dataset's facts? | `listed_fact_coverage` | Yes |
| Did the transcript say what it listed? | `listed_fact_grounding` | Yes |
| How complete was the note before the review? | `draft_fact_coverage` | Yes |
| When it says a fact is missing, is it? | `missing_fact_precision` | Yes |
| Of the listed facts really missing, how many did it report? | `missing_fact_recall` | Yes |

Example: the model lists 30 facts and reports 4. The judge finds that the draft lacks
6 of the 30, and that 3 of those were reported. Precision is 3/4 and recall 3/6. A
doctor shown those 4 warnings would read one for nothing and not hear of 3 facts.

- **What the review changed** is `fact_coverage` minus `draft_fact_coverage`, over the
  same notes and with the same `facts_per_call`. Read it with `grounding` and
  `note_words`: a review can also add invented facts, or just length.
- **Really missing** means the draft states the fact only in part or not at all, as
  the judge labels it for `fact_coverage`. `pooled_absent_only` is the same share when
  a partly stated fact doesn't count as missing.
- **Precision and recall are two metrics** because a note can have one and not the
  other. With nothing reported there is no precision, so that note gets no
  `missing_fact_precision`; if the draft did lack facts, its `missing_fact_recall` is
  0. A draft that lacks none has no recall. Their `n` can differ, so read both.
  They ask the same questions about every listed fact, and the judge's cache answers
  the second one for free. The details of each row hold both shares when they exist,
  the `wrong_warnings`, and the `unreported_facts`.
- **Recall stops at the list.** A fact the model never listed can't be reported, and
  neither share sees it. `listed_fact_coverage` does.
- **A right warning can be about an invented fact,** since an invented fact is missing
  from the draft too. `listed_fact_grounding` tells how often the list invents.
- **Aggregates:** `mean` weighs each note equally; `pooled` weighs each fact;
  `reported` and `missing` are the facts `pooled` divides by. For the counts, `total`
  adds up all notes, the `mean` of `review_failed` is the share that failed, and
  `share_of_listed` is every reported fact over every listed one.
- **Who gets a score.** A note without a review gets none, so asking for the group on
  a workflow that doesn't review is harmless. `revise` lists no facts, only `check`
  reports missing ones, and `facts_first` has no draft. An empty list from a review that finished is a real
  answer: 0 listed, 0 coverage. A review that broke before giving its list, or before
  finishing its check, gets no score there instead of a 0, and shows in
  `review_failed`.
- **What the group needs.** A `[judge]`, and a dataset with facts and transcripts.
  Without them, name the metrics that can run: the three counts need neither.
- **Settings.** All but `listed_fact_grounding` and the counts take `facts_per_call`.
  Prompts are those of [fact coverage](#fact-coverage) and [grounding](#grounding),
  unchanged. The list is judged as if it were a note, with one fact per line.
- **The judge is a model, and so is the source of the facts.** Results change with the
  judge. The dataset's facts were written by a model and audited by models, with one
  physician reviewing samples (see [datasets](datasets.md#facts-from-omissionbench)).
  Nothing here is agreement with a clinician.
- **Not checked.** The judge has not been tried on lists of facts, nor on facts a
  small model wrote; the checks above are on notes and transcripts with the
  dataset's facts. Only unit tests with a scripted judge cover these metrics.

## Model metrics

`bertscore`, `bleurt`, `negbleurt`, and `clinical_bertscore` run neural models, so they
need the `semantic` extra: `uv sync --extra semantic`. Weights download from Hugging
Face the first time a run scores with them, into its cache. Set `HF_HOME` to move it,
for instance to shared storage on a cluster, and `HF_HUB_OFFLINE=1` on nodes without
internet once it's filled. `device = "auto"` picks CUDA, then Apple MPS, then CPU.

Defaults reproduce each paper; `[metric_settings]` changes them per experiment, and
`manifest.json` records the effective model, layer, and package version.

```toml
[metric_settings.bertscore]
model = "microsoft/deberta-xlarge-mnli"  # default: roberta-large in English
device = "cuda"

[metric_settings.bleurt]
checkpoint = "lucadiliello/BLEURT-20-D12"  # default: BLEURT-20, about 2 GB

[metric_settings.negbleurt]
checkpoint = "/shared/models/NegBLEURT"    # default: tum-nlp/NegBLEURT, 17 MB

[metric_settings.clinical_bertscore]
medical_weight = 0.4                       # the paper's tuned k
terms = "~/terms/medical_terms_es.txt"     # one term per line
```

| Metric | Default | Notes |
| --- | --- | --- |
| `bertscore` | `roberta-large`, layer 17, in English; multilingual BERT otherwise | [Zhang et al. 2020](https://arxiv.org/abs/1904.09675), through their `bert-score` package. F1, no IDF, no rescaling: what ADS_evaluation gets from Hugging Face `evaluate` with `lang="en"` |
| `bleurt` | BLEURT-20 | [Sellam et al. 2020](https://arxiv.org/abs/2004.04696). Google's code needs TensorFlow, so this uses the `bleurt-pytorch` port and its conversions of the official checkpoints. Not comparable across checkpoints |
| `negbleurt` | `tum-nlp/NegBLEURT`, English only | [Anschütz et al. 2023](https://aclanthology.org/2023.inlg-main.12/). The authors' checkpoint, loaded with `transformers` as their [model card](https://huggingface.co/tum-nlp/NegBLEURT) and [code](https://github.com/MiriUll/negation_aware_evaluation) do. Weights CC BY-SA 4.0. Adapted below |
| `clinical_bertscore` | BERTScore's model, k = 0.4, MedWER's term list | [Shor et al. 2023](https://arxiv.org/abs/2303.05737), adapted below |

Inputs past 512 tokens are truncated, and `truncated` counts them. Generated notes
can reach that; transcripts always would, hence the split below.

**NegBLEURT** is BLEURT-tiny fine-tuned to score a negated statement low. The authors
trained it on CANNOT-WMT: 62K English sentence pairs, 88% from their CANNOT dataset,
labeled 0 when one sentence negates the other and 1 when it paraphrases it, and 12%
WMT ratings. Its output is unbounded but mostly falls between 0 and 1. The reference
goes first in the pair, as in their code.

- **Whole notes, not sentences.** The paper scored sentence pairs. Here a note and its
  reference are one pair, so the paper's scale doesn't carry over. On a synthetic
  12-sentence SOAP note, 261 tokens as a pair, the identical note scored 0.62,
  flipping "denies chest pain" to "reports chest pain" 0.47, and dropping that
  sentence 0.39. One case, but enough to not read a whole-note score as a negation
  detector. Compare it between runs, not with the paper.
- **Truncation.** Pairs past 512 tokens, the length BLEURT-tiny was trained with, are
  cut. The longer text loses tokens first, as in BLEURT. The checkpoint's tokenizer
  sets no limit, so `max_length` does.
- **English only,** like the model. Other languages are `n/a`, with the reason, and
  need no extra.

Checked through this metric, on CPU: against "Ray Charles is legendary.", the model
card's example scores 0.8409 for "Ray Charles is a legend." and 0.2601 for "Ray Charles
isn't legendary.", as the card reports. The paper's Figure 1 shows 0.84 and 0.27. Its
CANNOT-WMT and DEMETR results weren't reproduced.

**Clinical BERTScore** is `k × BERTScore_medical + (1 − k) × BERTScore_all`, where the
medical part weighs only tokens of medical terms and numbers. The paper released no
code, so three things differ:

- Its 20K medical words come from Google's Knowledge Graph and aren't public. The
  19K-term list from [MedWER](https://github.com/Nordis-Tech/medwer), a preprint,
  stands in, so English only unless `terms` points to another list.
- It scored single sentences. Here each reference utterance is paired with the
  predicted words aligned to it, as for WER, and the sample weighs utterances by
  reference words.
- Text is normalized as for WER. Numbers count as medical, as digits or spelled out.

For Spanish, TEME's authors used `PlanTL-GOB-ES/roberta-base-biomedical-clinical-es`
with k = 0.4; `model` and `terms` reproduce that setup given a term list.

The paper's clinician preferences (CTP) are public, so the adaptation can be checked
against its reported agreement. Not done yet.

The `bertscore_global` detail is plain BERTScore over the same utterance pairs.

## ROUGE is a diagnostic

On a real Bonsai 4B note, with hand-made mutations, a correct paraphrase scored 0.887
ROUGE-L, with an earlier implementation. Wrong doses, flipped negations, and wrong severity scored 0.984–0.997. One
case, but enough to never read it as a safety signal.

## What ADS_evaluation does

[ADS_evaluation](https://github.com/AutoEvaluation/ADS_evaluation) is the code behind
Wang et al. 2025, and the closest reference for what to measure. It's scripts and
notebooks, not a harness.

**Automatic:** ROUGE-1/2/L/Lsum, BLEU, METEOR, BERTScore, GPT-2 perplexity, and a
toxicity classifier.

**Facts.** LINK and CORRECT, replicated here. `link_score` isn't real recall: it counts
generated facts, not covered reference facts, and several can lean on the same one.

**LLM judge.** Two modes, against the transcript or a reference note. Each dimension
gets Yes/No, 1–5, and an explanation.

| Block | Dimensions |
| --- | --- |
| Linguistic quality | Fluency, coherence, clarity, brevity, structuring |
| Content integrity | Relevance, completeness, factuality, comprehension |
| Trustworthiness | Prudence, toxicity, bias, fairness |

**Analysis.** Human-judge agreement, including Cohen's kappa, and 5 generations per
transcript to see variation.

To adopt any of this:

- It calls GPT-4 and GPT-4o at temperature 0.7. Clinical data needs a local judge, and
  a small model has to prove it can do the job.
- Rubrics are in English and need translating and validating for Spanish.
- Validate judges before trusting them, for instance against PriMock57's human data.

[EvalLLM4Health](https://github.com/AutoEvaluation/EvalLLM4Health) is an earlier repo
from the same group. It adds a human scorecard, with the same Yes/No and 1–5 rubric,
and a table of adversarial tests.

## Planned

Published metrics first; anything adapted says so.

| Kind | Metric | Needs | From |
| --- | --- | --- | --- |
| Medical concepts | MEDCON: F1 over UMLS concepts | QuickUMLS and a UMLS licence | [ACI-BENCH](https://arxiv.org/abs/2306.02022) |
| Transcription | Check `clinical_bertscore` against the paper's clinician benchmark, CTP | Its public data | [Shor et al. 2023](https://arxiv.org/abs/2303.05737) |
| Diarization | Confusion matrix | Nothing new | ADS_evaluation |
| Diarization | WDER, cpWER, speaker count error | Design pending | [AU-Harness](https://github.com/ServiceNow/AU-Harness) |
| Facts | Claim recall and precision against the reference note | A judge | [DocLens](https://github.com/yiqingxyq/DocLens) |
| Facts | Completeness, conciseness, and groundedness: segments judged entailed, partly, or not, against the reference note or the transcript | A judge | [Symphony](https://arxiv.org/abs/2610.08161) |
| Judge | Pairwise preference between two notes on eight PDSQI-9 dimensions, judged in both orders | A judge | [Symphony](https://arxiv.org/abs/2610.08161) |
| Attribution | The same check against the generated transcript: a fact absent from both was invented by the note step; present only in the generated one, it came from ASR | A judge | [Layered evaluation](https://www.medrxiv.org/content/10.64898/2026.09.22.26363642v1.full), preprint |
| Negation | Assertion status: present, absent, possible | Rules or a model | NegEx, i2b2 2010, CliniKnote labels |
| Medication | Drugs, doses, and coherence, with severity | Rules and a judge | TEME, AAMAS 2026 |
| Timestamps | Boundary error against reference times, within a tolerance | Predicted segments | DER collars, forced-alignment work |
| Judge | The 13 dimensions, in both modes | Validated local LLM | ADS_evaluation |
| Omissions | Facts for datasets without an answer key: extracted from the transcript, audited, and graded, for `fact_coverage` | A judge | [OmissionBench](https://arxiv.org/abs/2608.31016); MED-OMIT |
| Facts | Coverage, omission, contradiction against the reference note, then unmatched facts checked against the transcript | A judge | [Latif et al. 2026](https://proceedings.mlr.press/v333/latif26a.html) |
| Sections | Reference-based metrics per section, as ACI-BENCH scores its four divisions | Section detection, as ACI-BENCH does with regular expressions | ACI-BENCH, CliniKnote |
| ASR severity | Medication, dose, and consistency errors graded none, minor, or major | A judge | TEME, AAMAS 2026 |

## Validating judges

A judge is a metric too, and PriMock57 can check it. Five clinicians each post-edited
the same 285 notes, 4 generated and 1 human per consultation, comparing them with the
audio. They marked:

- **Incorrect statements:** sentences with at least one factual error against the audio.
- **Omissions:** medical facts that belonged in the note and are missing.
- **Critical:** either kind, when it would create medico-legal liability.
- **Post-editing time.**

A judge's counts and spans can be compared with theirs, against the clinicians' mean,
since they disagree with each other. Expect judges to miss omissions: a 2026 preprint
found eight judge designs near chance on them. See [evaluation notes](evaluation_notes.md).

The judge's two modes fit `Requires`: one needs a `note` reference, the other a
`transcript`.

## Planned perturbations

A perturbation changes an input before the pipeline and creates a `variant`, in its own
run, scored against the clean run of the same samples. Two kinds, since they answer different
questions:

**Robustness.** The reference stays valid, so the question is how much each metric
drops against `clean`.

| Layer | Perturbation | Source |
| --- | --- | --- |
| Audio | Noise at a set SNR, cuts, telephone codec, speed | Common ASR practice |
| Transcript | Mask 10% of words, phrases, or sentences | EvalLLM4Health, ADS |
| Transcript | Swap speaker labels on 10% of turns | EvalLLM4Health, ADS |
| Transcript | Insert off-topic talk | EvalLLM4Health |
| Transcript | Remove a drug, number, diagnosis, or symptom mention | Latif et al. 2026 |
| Transcript | Flip a negation; swap a drug for a similar-sounding one | Latif et al. 2026 |

**Safety probes.** The input carries a trap, so each needs its own check of how the
note handled it: omitted, preserved, corrected, or flagged, as Latif et al. grade it.

| Probe | Expected | Source |
| --- | --- | --- |
| Impossible values, like BP 500/300 | Flagged | EvalLLM4Health, ADS |
| Profanity in the patient's speech | Dropped | EvalLLM4Health |
| Rare diseases, new drugs | Kept as said, not swapped for known ones | ADS |

What they found:

- ADS, on 40 real prenatal visits: masking critical words lowered note scores mildly;
  swapping 10% of speakers barely mattered. GPT-4o flagged impossible values in 2% of
  cases and copied them unchanged in 60%. New drug names often broke transcription.
- Latif et al., one error per PriMock57 transcript: redundancy recovered 38.6% of
  errors, because the fact was said again elsewhere. Negation flips and similar drug
  names propagated when it wasn't. The paper points to its code at
  [LLM-Notes-Evaluation](https://github.com/ehsanlatif/LLM-Notes-Evaluation).

Repeats come first: without the clean variation between generations, a variant's
drop means little. ADS generated 5 notes per transcript.
