"""Split a predicted transcript along the reference's utterances."""

import re
from collections.abc import Sequence
from dataclasses import dataclass

import jiwer

_EDGE_PUNCTUATION = re.compile(r"^[^\w]+|[^\w]+$")


@dataclass(frozen=True)
class LinePair:
    """One reference utterance and the transcribed words aligned to it.

    Attributes:
        index: Position of the utterance in the reference.
        said: The reference utterance, as written there.
        written: The transcript's words for it, as written; may be empty.
    """

    index: int
    said: str
    written: str


def align_to_segments(
    reference_segments: Sequence[Sequence[str]], hypothesis_words: Sequence[str]
) -> list[list[int]]:
    """Give each hypothesis word to the reference utterance it aligns with.

    Words are aligned as for WER. Matched and substituted words follow their
    reference word. An inserted word joins the utterance of the reference word
    before it, or the first utterance, so nothing the hypothesis says is lost.

    Args:
        reference_segments: The words of each reference utterance, in order.
        hypothesis_words: The words of the predicted transcript.

    Returns:
        For each reference utterance, the positions of its hypothesis words.
    """
    owners = []
    words = []
    for index, segment_words in enumerate(reference_segments):
        words.extend(segment_words)
        owners.extend([index] * len(segment_words))
    spans: list[list[int]] = [[] for _ in reference_segments]
    if not words or not hypothesis_words:
        return spans
    output = jiwer.process_words(" ".join(words), " ".join(hypothesis_words))
    for chunk in output.alignments[0]:
        for offset in range(chunk.hyp_end_idx - chunk.hyp_start_idx):
            if chunk.type == "insert":
                anchor = max(chunk.ref_start_idx - 1, 0)
            else:
                anchor = chunk.ref_start_idx + offset
            spans[owners[anchor]].append(chunk.hyp_start_idx + offset)
    return spans


def words_and_keys(text: str) -> tuple[list[str], list[str]]:
    """Split raw text into the words to show and the keys to compare.

    Keys are lowercase, without punctuation at the edges. A token that is only
    punctuation, like `-`, joins the word before it, so every key has a word.
    """
    shown: list[str] = []
    keys: list[str] = []
    for token in text.split():
        key = _EDGE_PUNCTUATION.sub("", token.lower())
        if key:
            shown.append(token)
            keys.append(key)
        elif shown:
            shown[-1] = f"{shown[-1]} {token}"
    return shown, keys


def pair_lines(utterances: Sequence[str], transcript: str) -> list[LinePair]:
    """Pair each reference utterance with the transcript's words for it.

    The text is kept raw. Normalizing first would rewrite numbers, and "five, five
    days" would read as "55 days".

    Args:
        utterances: Reference utterances, in order.
        transcript: The whole predicted transcript.

    Returns:
        One pair per utterance that has words, in order.
    """
    reference_keys = [words_and_keys(utterance)[1] for utterance in utterances]
    shown, keys = words_and_keys(transcript)
    spans = align_to_segments(reference_keys, keys)
    return [
        LinePair(index, utterance, " ".join(shown[position] for position in span))
        for index, (utterance, span) in enumerate(zip(utterances, spans, strict=True))
        if reference_keys[index]
    ]
