# Flesch reading ease

## TL;DR

| | |
|---|---|
| Name in experiment files | `flesch_reading_ease` |
| Group | `note_format` |
| Needs (predicted) | `note` |
| Needs (reference) | — |
| Scores | Per sample: the formula for the sample's language, no fixed bounds; higher reads easier<br>`mean` |
| Implementation | `src/scribe_eval/metrics/note_format.py` (`FleschReadingEase`). Wraps `textstat` (`flesch_reading_ease`, `set_lang`) |
| Status | Implemented |

## Origin

- Flesch, [A new readability yardstick](https://doi.org/10.1037/h0057532), Journal of Applied Psychology 32(3), 1948.
- Library: [textstat](https://github.com/textstat/textstat), which adapts the formula per language.
- Listed for clarity in Wang et al., [An evaluation framework for ambient digital scribing tools in clinical applications](https://doi.org/10.1038/s41746-025-01622-1), npj Digital Medicine 8, 358 (2025), Table 2.

## Why it is included

## How it works

## What we verified

## Limitations
