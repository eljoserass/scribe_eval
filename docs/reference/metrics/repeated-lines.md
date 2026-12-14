# Repeated lines

## TL;DR

| | |
|---|---|
| Name in experiment files | `repeated_lines` |
| Group | `note_format` |
| Needs (predicted) | `note` |
| Needs (reference) | — |
| Scores | Per sample: share of non-empty lines that appear more than once, 0 to 1; lower means fewer repeated lines<br>`mean`<br>`max`<br>`above_threshold`: samples strictly above `threshold`, only when `threshold` is set |
| Implementation | `src/scribe_eval/metrics/repetition.py` (`RepeatedLines`) on branch `feat/repetition-metric`. No library |
| Status | Open PR [#64](https://github.com/eljoserass/scribe_eval/pull/64) |

## Origin

- A descriptive count, not a published metric ([#64](https://github.com/eljoserass/scribe_eval/pull/64)).
- Proposed in [#59](https://github.com/eljoserass/scribe_eval/issues/59).

## Why it is included

## How it works

## What we verified

## Limitations
