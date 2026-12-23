# Compression ratio

## TL;DR

| | |
|---|---|
| Name in experiment files | `compression_ratio` |
| Group | `note_format` |
| Needs (predicted) | `note` |
| Needs (reference) | `transcript` |
| Scores | Per sample: note words per reference conversation word, 0 or more; lower is more compact<br>`global`: total note words over total conversation words |
| Implementation | `src/scribe_eval/metrics/note_format.py` (`CompressionRatio`). No library |
| Status | Implemented |

## Origin

- Stands in for brevity in Wang et al., [An evaluation framework for ambient digital scribing tools in clinical applications](https://doi.org/10.1038/s41746-025-01622-1), npj Digital Medicine 8, 358 (2025), Table 2, which names compression ratio without defining it. The definition used here is this project's.

## Why it is included

## How it works

## What we verified

## Limitations
