"""Whether a pipeline's review of its own note finds what the note leaves out.

A pipeline can list the facts of a consultation, look for each one in its draft, and
report the ones it doesn't find (`NoteReview`). Three things can go wrong, and each
has its own metrics:

- The list is incomplete or invented: `listed_fact_coverage` checks the dataset's
  facts against it, `listed_fact_grounding` checks it against the transcript.
- The warnings are wrong: `missing_fact_precision` and `missing_fact_recall` ask a
  judge about every listed fact against the draft, and compare the answers.
- The review breaks: `review_failed`.

`draft_fact_coverage` beside `fact_coverage` tells what the review changed. The
prompts are those of `facts` and `grounding`, unchanged. A note without a review gets
no score, nor does a note whose review never reached the part a metric reads.
"""

from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Literal

from ..artifacts import ArtifactKind, Fact, Note, NoteReview
from ..judge import Asker
from ..types import Prediction, Requires, Sample, Score
from .facts import (
    DEFAULT_FACTS_PER_CALL,
    FactCoverage,
    Verdict,
    describe_fact_check,
    judge_facts,
    read_facts_per_call,
)
from .grounding import Grounding, judge_support, transcript_text
from .text import mean_values

_GROUP = "note_review"


def _review(prediction: Prediction) -> NoteReview | None:
    """Return the note's review, if the pipeline did one."""
    note = prediction.artifacts.get("note")
    return note.review if isinstance(note, Note) else None


def _listed(review: NoteReview | None) -> tuple[str, ...] | None:
    """Return the facts the model listed, or None if it never gave a list.

    An empty list counts as given unless the review failed: then nobody knows what
    the model would have listed. `revise` asks for no list.
    """
    if review is None or review.method == "revise":
        return None
    if review.error is not None and not review.facts:
        return None
    return review.facts


def _reported(review: NoteReview | None) -> tuple[str, ...] | None:
    """Return the facts reported missing, or None if the check never finished.

    Only `check` looks for the facts in a draft. If it failed with facts already
    reported, the check was done and the correction broke, so the report counts.
    """
    if review is None or review.method != "check":
        return None
    if review.error is not None and not review.missing:
        return None
    return review.missing


@dataclass(frozen=True)
class ListedFacts:
    """How many facts the model listed from the transcript."""

    name: str = "listed_facts"
    group: str = _GROUP
    version: int = 1
    requires: Requires = Requires(("note",))

    def score(self, prediction: Prediction, sample: Sample) -> Score | None:
        """Count the list; a review that never gave one gets no score."""
        listed = _listed(_review(prediction))
        return None if listed is None else Score(self.name, float(len(listed)))

    def aggregate(self, scores: Sequence[Score]) -> dict[str, float]:
        """Report the mean per note and the total."""
        return {**mean_values(scores), "total": sum(score.value for score in scores)}


@dataclass(frozen=True)
class ReportedMissing:
    """How many listed facts the model said its draft lacks, right or wrong."""

    name: str = "reported_missing"
    group: str = _GROUP
    version: int = 1
    requires: Requires = Requires(("note",))

    def score(self, prediction: Prediction, sample: Sample) -> Score | None:
        """Count the warnings; a check that never finished gets no score."""
        review = _review(prediction)
        reported = _reported(review)
        if reported is None:
            return None
        details = {"listed": float(len(review.facts))}
        return Score(self.name, float(len(reported)), details)

    def aggregate(self, scores: Sequence[Score]) -> dict[str, float]:
        """Report the mean per note, the total, and the share of all listed facts."""
        total = sum(score.value for score in scores)
        listed = sum(score.details["listed"] for score in scores)
        result = {**mean_values(scores), "total": total}
        if listed:
            result["share_of_listed"] = total / listed
        return result


@dataclass(frozen=True)
class ReviewFailed:
    """Whether the review stopped with an error and left the draft as the note."""

    name: str = "review_failed"
    group: str = _GROUP
    version: int = 1
    requires: Requires = Requires(("note",))

    def score(self, prediction: Prediction, sample: Sample) -> Score | None:
        """Give 1 to a failed review and 0 to a finished one."""
        review = _review(prediction)
        if review is None:
            return None
        return Score(self.name, float(review.error is not None))

    def aggregate(self, scores: Sequence[Score]) -> dict[str, float]:
        """Report the share of reviews that failed, and how many."""
        return {**mean_values(scores), "total": sum(score.value for score in scores)}


@dataclass(frozen=True)
class ListedFactCoverage(FactCoverage):
    """Share of the dataset's facts that the model's own list states. Needs a judge.

    The judge reads the list as if it were the note, one fact per line.
    """

    name: str = "listed_fact_coverage"
    kind: ArtifactKind = "note"
    group: str = _GROUP
    version: int = 1

    def text(self, prediction: Prediction) -> str | None:
        """Return the list as text. An empty one is empty text, which states nothing."""
        listed = _listed(_review(prediction))
        return None if listed is None else "\n".join(f"- {fact}" for fact in listed)


@dataclass(frozen=True)
class DraftFactCoverage(FactCoverage):
    """`fact_coverage` of the note before its review. Needs a judge.

    The question is the same as for the final note, so when the review changed
    nothing the judge's cache answers it and both metrics agree.
    """

    name: str = "draft_fact_coverage"
    kind: ArtifactKind = "note"
    group: str = _GROUP
    version: int = 1

    def text(self, prediction: Prediction) -> str | None:
        """Return the draft; `facts_first` writes none."""
        review = _review(prediction)
        return None if review is None else review.draft


@dataclass(frozen=True)
class ListedFactGrounding(Grounding):
    """Share of the listed facts the reference transcript supports. Needs a judge.

    Unlike `grounding`, nothing is extracted: the model's list is what is checked.
    """

    name: str = "listed_fact_grounding"
    group: str = _GROUP

    def score(self, prediction: Prediction, sample: Sample) -> Score | None:
        """Check each listed fact; without any there is no share, so no score."""
        listed = _listed(_review(prediction))
        if not listed:
            return None
        supported = judge_support(
            self.judge, listed, transcript_text(sample), sample.language
        )
        details = {
            "supported": float(sum(supported)),
            "facts": float(len(listed)),
            "unsupported_facts": [
                fact for fact, found in zip(listed, supported, strict=True) if not found
            ],
        }
        return Score(self.name, sum(supported) / len(listed), details)


def _warning_details(
    verdicts: Sequence[Verdict], reported: set[str]
) -> dict[str, float | list[str]]:
    """Compare the model's warnings with the judge's verdicts on the draft.

    A fact is really missing when the draft states it only in part or not at all, and
    `confirmed` counts the warnings about those.
    `absent` and `confirmed_absent` count the stricter reading, not at all.
    """
    missing = [v.fact.text for v in verdicts if v.outcome != "stated"]
    absent = [v.fact.text for v in verdicts if v.outcome == "absent"]
    stated = [v.fact.text for v in verdicts if v.outcome == "stated"]
    right = [text for text in missing if text in reported]
    details: dict[str, float | list[str]] = {
        "listed": float(len(verdicts)),
        "reported": float(len(reported)),
        "missing": float(len(missing)),
        "absent": float(len(absent)),
        "confirmed": float(len(right)),
        "confirmed_absent": float(sum(text in reported for text in absent)),
        "wrong_warnings": [text for text in stated if text in reported],
        "unreported_facts": [text for text in missing if text not in reported],
    }
    if reported:
        details["precision"] = len(right) / len(reported)
    if missing:
        details["recall"] = len(right) / len(missing)
    return details


@dataclass(frozen=True)
class MissingFacts:
    """Whether the facts a model reports missing from its draft really are.

    A judge checks every listed fact against the draft, reported or not, so precision
    and recall come from the same questions. They are two metrics because a note can
    have one and not the other: with nothing reported there is no precision, but
    facts left unreported still lower the recall. With both in an experiment the
    judge's cache answers the second for free.

    Attributes:
        name: `missing_fact_precision`, the share of the reported facts that are
            really missing, or `missing_fact_recall`, the share of the really missing
            facts that were reported.
        facts_per_call: Facts the judge checks in one prompt.
    """

    name: Literal["missing_fact_precision", "missing_fact_recall"]
    group: str = _GROUP
    version: int = 1
    requires: Requires = Requires(("note",))
    judge: Asker | None = None
    facts_per_call: int = DEFAULT_FACTS_PER_CALL

    @property
    def _measure(self) -> Literal["precision", "recall"]:
        """Name the detail that is this metric's value."""
        return "precision" if self.name == "missing_fact_precision" else "recall"

    def with_judge(self, judge: Asker) -> "MissingFacts":
        """Return a copy that can score."""
        return replace(self, judge=judge)

    def with_settings(self, settings: dict[str, object]) -> "MissingFacts":
        """Apply `[metric_settings]`: only `facts_per_call`, a positive integer.

        Raises:
            ValueError: If a setting is unknown or out of range.
        """
        size = read_facts_per_call(self.name, settings, default=self.facts_per_call)
        return replace(self, facts_per_call=size)

    def describe(self, language: str) -> dict[str, object]:
        """Record the settings, and whether the language was ever checked."""
        return describe_fact_check(language, facts_per_call=self.facts_per_call)

    def score(self, prediction: Prediction, sample: Sample) -> Score | None:
        """Judge the listed facts against the draft.

        There is no score when the check never finished, or when the share has
        nothing to divide by: no fact reported, or none really missing.

        Raises:
            ValueError: If the judge gives an invalid answer.
        """
        review = _review(prediction)
        reported = _reported(review)
        if reported is None or review.draft is None:
            return None
        # Each distinct text counts once, as models repeat themselves in long lists.
        texts = list(dict.fromkeys((*review.facts, *reported)))
        facts = [Fact(str(number), text) for number, text in enumerate(texts, 1)]
        verdicts = judge_facts(
            self.judge, review.draft, facts, kind="note", size=self.facts_per_call
        )
        details = _warning_details(verdicts, set(reported))
        if self._measure not in details:
            return None
        return Score(self.name, details[self._measure], details)

    def aggregate(self, scores: Sequence[Score]) -> dict[str, float]:
        """Average per note, and pool facts across notes.

        `pooled_absent_only` is the pooled share when a partly stated fact doesn't
        count as missing. The last key is what `pooled` divides by: the facts
        reported, or the facts really missing.
        """
        precision = self._measure == "precision"
        whole = "reported" if precision else "missing"
        whole_absent = "reported" if precision else "absent"

        totals = {
            key: sum(score.details[key] for score in scores)
            for key in (whole, whole_absent, "confirmed", "confirmed_absent")
        }
        result = {
            **mean_values(scores),
            "pooled": totals["confirmed"] / totals[whole],
        }
        if totals[whole_absent]:
            result["pooled_absent_only"] = (
                totals["confirmed_absent"] / totals[whole_absent]
            )
        result[whole] = totals[whole]
        return result
