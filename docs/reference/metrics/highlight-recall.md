# Highlight recall

## TL;DR

| | |
|---|---|
| Name in experiment files | TODO |
| Group | TODO |
| Needs (predicted) | `note` |
| Needs (reference) | Key facts in sample metadata, such as PriMock57's `highlights`; n/a without them |
| Scores | Highlight recall: share of highlights a generated note states, 0 to 1; higher is better |
| Implementation | TODO. Matching options: an embedding threshold, or a judge per highlight |
| Status | Planned ([#63](https://github.com/eljoserass/scribe_eval/issues/63)) |

## Origin

- PriMock57 notes ship `presenting_complaint` and `highlights`, the consulting clinician's key points ([PriMock57](https://github.com/babylonhealth/primock57)).
- Related: CliniKnote's K-SOAP keyword section ([CliniKnote](https://arxiv.org/html/2408.14568v2)).
- Proposed in [#63](https://github.com/eljoserass/scribe_eval/issues/63).

## Why it is included

## How it works

## What we verified

## Limitations
