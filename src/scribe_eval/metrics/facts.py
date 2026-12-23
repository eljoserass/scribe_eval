"""Fact coverage: which of a consultation's known facts a note or transcript states.

The facts come with the dataset, from a published answer key, never from the text
being scored. A judge reads the text and a batch of facts, and says of each one
whether the text states it in full, only in part, or not at all:

    coverage = facts stated / facts checked

A partly stated fact is never counted as stated: a dose, a side, or a hedge lost, or
one drug swapped for another, is the kind of change this metric exists to catch. The
facts named partial or absent are the output; the numbers summarize them. Wrong
claims a note must not make are kept in the artifact and not checked here.

The prompts adapt OmissionBench's `pipeline_check_tri` from commit bd64b4e of
github.com/composo-ai/omission-bench (MIT, Copyright 2026 Composo Limited). The
instructions are theirs, verbatim for notes; the answer adds a quote for each
partial fact, and transcripts get the same prompt worded for a transcript. Unlike
their pipeline, the facts come from the published sheet instead of their extraction
and audit stages, there is no second look, and a bad answer fails scoring.

Reference:
    "LLM Judges Verify Presence, Not Absence: Omission Blindness in AI Clinical Notes
    and What Recovers It", 2026. https://arxiv.org/abs/2608.31016
"""

import re
from collections.abc import Sequence
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path

from ..artifacts import SEVERITIES, ArtifactKind, DiarizedTranscript, Fact, Facts
from ..judge import Asker
from ..types import Prediction, Requires, Sample, Score

_PROMPTS = Path(__file__).parent / "assets" / "omissionbench"
_PROMPT_FILES = {"note": "note_check.txt", "transcript": "transcript_check.txt"}
_TEMPLATE_FIELDS = re.compile(r"\{(note|facts_block)\}")
# The judge's labels, and what this metric calls them.
_OUTCOMES = {"full": "stated", "partial": "partial", "absent": "absent"}
# About one call per PriMock57 note, as OmissionBench asks about all facts at once.
DEFAULT_FACTS_PER_CALL = 40


@lru_cache(maxsize=None)
def _template(name: str) -> str:
    """Read a prompt template from the package."""
    return (_PROMPTS / name).read_text(encoding="utf-8")


def _keys(facts: Sequence[Fact]) -> list[str]:
    """Return the prompt's ID for each fact, in order: `f1`, `f2`, ..."""
    return [f"f{number}" for number in range(1, len(facts) + 1)]


def _render(template: str, text: str, facts: Sequence[Fact]) -> str:
    """Fill a template in one pass, so text that looks like a field stays text.

    Facts are shown without severity, as OmissionBench does: a checker told a fact is
    critical is nudged about how hard to look.
    """
    lines = [
        f"{key}: {fact.text.strip()}"
        for key, fact in zip(_keys(facts), facts, strict=True)
    ]
    values = {"note": text, "facts_block": "\n".join(lines)}
    return _TEMPLATE_FIELDS.sub(lambda match: values[match[1]], template)


def _schema(keys: Sequence[str]) -> dict:
    """Require one label per fact ID, at the top level, and a map of quotes.

    The labels sit at the top level so the judge can check them before caching.
    """
    label = {"type": "string", "enum": list(_OUTCOMES)}
    quotes = {
        "type": "object",
        "properties": {key: {"type": "string"} for key in keys},
        "additionalProperties": False,
    }
    return {
        "type": "object",
        "properties": {**{key: label for key in keys}, "quotes": quotes},
        "required": [*keys, "quotes"],
        "additionalProperties": False,
    }


def _normalized(text: str) -> str:
    """Collapse whitespace and case before matching a quote."""
    return " ".join(text.split()).lower()


@dataclass(frozen=True)
class Verdict:
    """What the judge said of one fact.

    Attributes:
        fact: The fact.
        outcome: `stated`, `partial`, or `absent`.
        quote: For a partial fact, the text the judge quoted, if any.
        quote_found: Whether that quote occurs in the text, ignoring case and spacing.
    """

    fact: Fact
    outcome: str
    quote: str = ""
    quote_found: bool = False


def _verdicts(answer: dict, batch: Sequence[Fact], text: str) -> list[Verdict]:
    """Read one answer into verdicts, insisting on a known label for every fact.

    Raises:
        ValueError: If a fact's label is missing or unknown. A judge that failed must
            never read as a judgement.
    """
    quotes = answer.get("quotes")
    quotes = quotes if isinstance(quotes, dict) else {}
    verdicts = []
    for key, fact in zip(_keys(batch), batch, strict=True):
        label = answer.get(key)
        if label not in _OUTCOMES:
            raise ValueError(f"The judge answered {label!r} for {key}.")
        outcome = _OUTCOMES[label]
        quote = str(quotes.get(key) or "") if outcome == "partial" else ""
        found = bool(quote.strip()) and _normalized(quote) in _normalized(text)
        verdicts.append(Verdict(fact, outcome, quote, found))
    return verdicts


def _batches(facts: Sequence[Fact], size: int) -> list[Sequence[Fact]]:
    """Split facts into consecutive batches of at most `size`."""
    return [facts[start : start + size] for start in range(0, len(facts), size)]


def judge_facts(
    judge: Asker, text: str, facts: Sequence[Fact], *, kind: str, size: int
) -> list[Verdict]:
    """Ask the judge about every fact, a batch at a time, with the text first.

    An empty text states nothing, so every fact is absent and nobody is asked.

    Args:
        judge: Asks the model; failures raise.
        text: What is scored, a note or a transcript.
        facts: Facts the text should state.
        kind: `note` or `transcript`, which picks the prompt.
        size: Facts per call.

    Returns:
        One verdict per fact, in order.

    Raises:
        ValueError: If any answer is invalid.
    """
    if not text.strip():
        return [Verdict(fact, "absent") for fact in facts]
    template = _template(_PROMPT_FILES[kind])
    verdicts = []
    for batch in _batches(facts, size):
        prompt = _render(template, text, batch)
        answer = judge.ask(prompt, _schema(_keys(batch)))
        verdicts += _verdicts(answer, batch, text)
    return verdicts


def read_facts_per_call(
    metric: str, settings: dict[str, object], *, default: int
) -> int:
    """Read `[metric_settings]` for a metric whose only setting is `facts_per_call`.

    Raises:
        ValueError: If a setting is unknown or out of range.
    """
    unknown = set(settings) - {"facts_per_call"}
    if unknown:
        raise ValueError(f"Unknown settings for {metric}: {sorted(unknown)}")
    size = settings.get("facts_per_call", default)
    if not isinstance(size, int) or size < 1:
        raise ValueError("facts_per_call must be a positive integer.")
    return size


def describe_fact_check(language: str, *, facts_per_call: int) -> dict[str, object]:
    """Record how facts are checked, and whether the language was ever checked.

    Fact lists are English so far. Text in another language still scores, but it was
    checked only on a few Spanish transcripts.
    """
    return {
        "prompts": "adapted from OmissionBench bd64b4e pipeline_check_tri",
        "facts_per_call": facts_per_call,
        "checked": language == "en",
    }


def _text(prediction: Prediction, kind: ArtifactKind) -> str:
    """Render the scored text, with speakers when the pipeline diarized it.

    Speakers matter: a symptom the doctor asks about is not one the patient has.
    """
    diarized = prediction.artifacts.get("diarized_transcript")
    if kind != "transcript" or not isinstance(diarized, DiarizedTranscript):
        return prediction.artifacts[kind].text
    return "\n".join(
        f"{segment.speaker or '?'}: {segment.text}" for segment in diarized.segments
    )


def _named(verdict: Verdict) -> str:
    """Name a fact for a reader: ID, text, and a partial fact's quote."""
    named = f"{verdict.fact.id}: {verdict.fact.text}"
    if verdict.outcome != "partial":
        return named
    if not verdict.quote_found:
        return f"{named} | quote not found in the text: {verdict.quote!r}"
    return f"{named} | quote: {verdict.quote!r}"


def _details(verdicts: Sequence[Verdict]) -> dict[str, object]:
    """Count outcomes by severity, and name every fact not stated."""
    details: dict[str, object] = {"facts": float(len(verdicts))}
    for outcome in _OUTCOMES.values():
        count = sum(verdict.outcome == outcome for verdict in verdicts)
        details[outcome] = float(count)
    for severity in (*SEVERITIES, None):
        group = [verdict for verdict in verdicts if verdict.fact.severity == severity]
        label = severity or "ungraded"
        details[f"{label}_facts"] = float(len(group))
        details[f"{label}_stated"] = float(
            sum(verdict.outcome == "stated" for verdict in group)
        )
    not_stated = [verdict for verdict in verdicts if verdict.outcome != "stated"]
    details["not_stated_ungraded"] = float(
        sum(verdict.fact.severity is None for verdict in not_stated)
    )
    details["missing_graded_critical"] = [
        _named(verdict) for verdict in not_stated if verdict.fact.severity == "critical"
    ]
    details["absent_facts"] = [
        _named(verdict) for verdict in not_stated if verdict.outcome == "absent"
    ]
    details["partial_facts"] = [
        _named(verdict) for verdict in not_stated if verdict.outcome == "partial"
    ]
    return details


@dataclass(frozen=True)
class FactCoverage:
    """Share of a sample's facts that a note or transcript states. Needs a judge.

    Attributes:
        name: Metric name.
        kind: `note` or `transcript`, the predicted text it reads.
        facts_per_call: Facts the judge checks in one prompt.
    """

    name: str
    kind: ArtifactKind
    group: str = "facts"
    version: int = 2
    judge: Asker | None = None
    facts_per_call: int = DEFAULT_FACTS_PER_CALL

    @property
    def requires(self) -> Requires:
        """Read the predicted text and the dataset's facts."""
        return Requires((self.kind,), ("facts",))

    def with_judge(self, judge: Asker) -> "FactCoverage":
        """Return a copy that can score."""
        return replace(self, judge=judge)

    def with_settings(self, settings: dict[str, object]) -> "FactCoverage":
        """Apply `[metric_settings]`: only `facts_per_call`, a positive integer.

        Raises:
            ValueError: If a setting is unknown or out of range.
        """
        size = read_facts_per_call(self.name, settings, default=self.facts_per_call)
        return replace(self, facts_per_call=size)

    def describe(self, language: str) -> dict[str, object]:
        """Record the settings, and whether the language was ever checked."""
        return describe_fact_check(language, facts_per_call=self.facts_per_call)

    def text(self, prediction: Prediction) -> str | None:
        """Return the text to check, or None when this prediction has none."""
        return _text(prediction, self.kind)

    def score(self, prediction: Prediction, sample: Sample) -> Score | None:
        """Check the sample's facts; without facts or a text there is no score.

        Raises:
            ValueError: If the judge gives an invalid answer.
        """
        facts = sample.artifacts.get("facts")
        if not isinstance(facts, Facts) or not facts.must_say():
            return None
        text = self.text(prediction)
        if text is None:
            return None
        verdicts = judge_facts(
            self.judge,
            text,
            facts.must_say(),
            kind=self.kind,
            size=self.facts_per_call,
        )
        details = _details(verdicts)
        return Score(self.name, details["stated"] / details["facts"], details)

    def aggregate(self, scores: Sequence[Score]) -> dict[str, float]:
        """Average per sample, pool outcomes, and count samples missing a graded one.

        `missing_graded_critical` is the share of samples with a fact graded critical
        that leave one or more of them partial or absent. It knows only graded
        facts: most are ungraded, so a sample it doesn't count may still miss
        something important. Severity keys appear only when some sample has such
        facts.
        """
        total = sum(score.details["facts"] for score in scores)
        result = {"mean": sum(score.value for score in scores) / len(scores)}
        for outcome in _OUTCOMES.values():
            result[outcome] = sum(score.details[outcome] for score in scores) / total
        for label in (*SEVERITIES, "ungraded"):
            facts = sum(score.details[f"{label}_facts"] for score in scores)
            if facts:
                stated = sum(score.details[f"{label}_stated"] for score in scores)
                result[f"{label}_stated"] = stated / facts
        graded = [score for score in scores if score.details["critical_facts"]]
        if graded:
            missing = sum(bool(s.details["missing_graded_critical"]) for s in graded)
            result["missing_graded_critical"] = missing / len(graded)
        return result
