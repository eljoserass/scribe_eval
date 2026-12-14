"""Checks on a note's shape, which need no reference.

`flesch_reading_ease` is Flesch, "A new readability yardstick", Journal of Applied
Psychology 32(3), 1948, through `textstat`, which adapts it per language. The note's
language can differ from the consultation's, as with English notes on Arabic ones.
`compression_ratio` stands in for brevity in Wang et al.'s framework, which doesn't
define it.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import textstat

from ..types import Prediction, Requires, Sample, Score
from .models import apply_settings
from .text import mean_values

# Languages with their own Flesch coefficients in textstat 0.7, whose syllables Pyphen
# can count. textstat gives others English coefficients, or fails without Pyphen.
_FLESCH_LANGUAGES = ("de", "en", "es", "fr", "hu", "it", "nl", "ru")


@dataclass(frozen=True)
class NoteWords:
    """Note length in words, split on whitespace."""

    name: str = "note_words"
    group: str = "note_format"
    version: int = 1
    requires: Requires = Requires(("note",))

    def score(self, prediction: Prediction, sample: Sample) -> Score:
        """Count words."""
        return Score(self.name, float(len(prediction.artifacts["note"].text.split())))

    def aggregate(self, scores: Sequence[Score]) -> dict[str, float]:
        """Report mean and longest note."""
        return {**mean_values(scores), "max": max(score.value for score in scores)}


@dataclass(frozen=True)
class FleschReadingEase:
    """Readability from sentence and word length. Higher reads easier.

    Clinical shorthand breaks its assumptions, so compare it between notes rather than
    reading it as an absolute.

    The formula follows the note's language: `language` when set, the dataset's
    otherwise. Languages without their own formula in textstat don't apply.
    """

    name: str = "flesch_reading_ease"
    group: str = "note_format"
    version: int = 1
    requires: Requires = Requires(("note",))
    languages: tuple[str, ...] = _FLESCH_LANGUAGES

    # Settings, from [metric_settings.flesch_reading_ease].
    language: str | None = None

    def with_settings(self, settings: Mapping[str, object]) -> "FleschReadingEase":
        """Copy with the note language from the experiment.

        Raises:
            ValueError: If a setting is unknown, or the language isn't supported.
        """
        metric = apply_settings(self, settings, ("language",))
        if metric.language is not None and metric.language not in self.languages:
            raise ValueError(
                f"Metric {self.name!r} supports {', '.join(self.languages)}, "
                f"not {metric.language!r}."
            )
        return metric

    def describe(self, language: str) -> dict[str, object]:
        """Report the language whose formula scores the notes of a dataset."""
        return {"language": self.language or language}

    def score(self, prediction: Prediction, sample: Sample) -> Score | None:
        """Score a note with the formula for its language, if textstat has one."""
        language = self.language or sample.language
        if language not in self.languages:
            return None
        textstat.set_lang(language)
        value = textstat.flesch_reading_ease(prediction.artifacts["note"].text)
        return Score(self.name, float(value))

    def aggregate(self, scores: Sequence[Score]) -> dict[str, float]:
        """Average scores."""
        return mean_values(scores)


@dataclass(frozen=True)
class CompressionRatio:
    """Note words per word of the reference conversation. Lower is more compact."""

    name: str = "compression_ratio"
    group: str = "note_format"
    version: int = 1
    requires: Requires = Requires(("note",), ("transcript",))

    def score(self, prediction: Prediction, sample: Sample) -> Score | None:
        """Compare lengths in words."""
        note = len(prediction.artifacts["note"].text.split())
        conversation = len(sample.artifact("transcript").text.split())
        if not conversation:
            return None
        details = {"note": float(note), "conversation": float(conversation)}
        return Score(self.name, note / conversation, details)

    def aggregate(self, scores: Sequence[Score]) -> dict[str, float]:
        """Divide total note words by total conversation words."""
        note = sum(score.details["note"] for score in scores)
        conversation = sum(score.details["conversation"] for score in scores)
        return {"global": note / conversation}
