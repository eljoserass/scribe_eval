"""Fact coverage: which of a consultation's known facts a note or transcript states.

The facts come with the dataset, from a published answer key, never from the text
being scored. A judge checks them against the text, a batch at a time, with one
present or absent verdict per fact. A second look then reads only the facts called
absent and may rescue one, but only by quoting the text verbatim:

    coverage = facts present / facts checked

Wrong claims a note must not make are kept in the artifact and not checked here.

Severity decides what gets named. A note missing a fact graded critical is flagged,
and the fact is listed in the details. This is OmissionBench's three-stage rule:
"flag the note if any fact the audit graded critical is judged absent". Judges asked
whether anything is missing do little better than chance; asked about each fact,
they find omissions.

Prompts are OmissionBench's `pipeline_check_binary` and `pipeline_refute`, verbatim
from commit bd64b4e of github.com/composo-ai/omission-bench (MIT, Copyright 2026
Composo Limited), for notes. The transcript prompts are this project's adaptation of
them. What differs from their pipeline: the facts come from the published sheet
instead of their extraction and audit stages; the check is binary, like their
two-stage tier, while the rule and the second look are their three-stage tier's; a
"partial" rescue counts as present; a failed answer fails scoring instead of
falling back; and facts go in batches.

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
_TEMPLATE_FIELDS = re.compile(r"\{(note|facts_block)\}")
_MIN_QUOTE_CHARACTERS = 8
_QUOTE_HEAD_CHARACTERS = 60
# About one call per PriMock57 note, as OmissionBench asks about all facts at once.
_DEFAULT_FACTS_PER_CALL = 40
# The check, then the second look, by the kind of text scored.
_PROMPT_FILES = {
    "note": ("pipeline_check_binary.txt", "pipeline_refute.txt"),
    "transcript": ("transcript_check_binary.txt", "transcript_refute.txt"),
}


@lru_cache(maxsize=None)
def _template(name: str) -> str:
    """Read a prompt template from the package."""
    return (_PROMPTS / name).read_text(encoding="utf-8")


def _render(template: str, text: str, facts: Sequence[Fact]) -> str:
    """Fill a template in one pass, so text that looks like a field stays text.

    Facts are numbered `f1`, `f2`, ... and shown without severity, as OmissionBench
    does: a checker told a fact is critical is nudged about how hard to look.
    """
    lines = [
        f"{key}: {fact.text.strip()}"
        for key, fact in zip(_keys(facts), facts, strict=True)
    ]
    values = {"note": text, "facts_block": "\n".join(lines)}
    return _TEMPLATE_FIELDS.sub(lambda match: values[match[1]], template)


def _keys(facts: Sequence[Fact]) -> list[str]:
    """Return the prompt's ID for each fact, in order: `f1`, `f2`, ..."""
    return [f"f{number}" for number in range(1, len(facts) + 1)]


def _check_schema(keys: Sequence[str]) -> dict:
    """Require exactly one present or absent verdict per fact ID."""
    verdict = {"type": "string", "enum": ["present", "absent"]}
    return _keyed_schema(keys, verdict)


def _refute_schema(keys: Sequence[str]) -> dict:
    """Require one verdict and one quote per fact ID."""
    verdict = {
        "type": "object",
        "properties": {
            "found": {"type": "string", "enum": ["full", "partial", "no"]},
            "quote": {"type": "string"},
        },
        "required": ["found", "quote"],
    }
    return _keyed_schema(keys, verdict)


def _keyed_schema(keys: Sequence[str], verdict: dict) -> dict:
    """Wrap per-ID verdicts in OmissionBench's `{"verdicts": {...}}` shape."""
    verdicts = {
        "type": "object",
        "properties": {key: verdict for key in keys},
        "required": list(keys),
        "additionalProperties": False,
    }
    return {
        "type": "object",
        "properties": {"verdicts": verdicts},
        "required": ["verdicts"],
    }


def _verdicts(
    answer: dict, keys: Sequence[str], allowed: set[str]
) -> dict[str, object]:
    """Take the verdicts from an answer, insisting on every ID and nothing else.

    Raises:
        ValueError: If an ID is missing or extra, or a verdict isn't allowed. A judge
            that failed must never read as a judgement.
    """
    verdicts = answer.get("verdicts")
    if not isinstance(verdicts, dict) or set(verdicts) != set(keys):
        raise ValueError(f"The judge didn't answer exactly the facts {list(keys)}.")
    for key, verdict in verdicts.items():
        label = verdict.get("found") if isinstance(verdict, dict) else verdict
        if label not in allowed:
            raise ValueError(f"The judge answered {label!r} for {key}.")
    return verdicts


def _normalized(text: str) -> str:
    """Collapse whitespace and case, as OmissionBench does before matching quotes."""
    return " ".join(text.split()).lower()


def quote_in_text(quote: str, text: str) -> bool:
    """Tell whether a rescue's quote really occurs in the text.

    OmissionBench's rule: at least 8 characters after normalization, and either the
    whole quote or its first 60 characters found verbatim.
    """
    quote = _normalized(quote)
    text = _normalized(text)
    if len(quote) < _MIN_QUOTE_CHARACTERS:
        return False
    return quote in text or quote[:_QUOTE_HEAD_CHARACTERS] in text


def _batches(facts: Sequence[Fact], size: int) -> list[Sequence[Fact]]:
    """Split facts into consecutive batches of at most `size`."""
    return [facts[start : start + size] for start in range(0, len(facts), size)]


@dataclass(frozen=True)
class _Verdicts:
    """Final verdicts for one text, and what the second look did."""

    absent: frozenset[str]
    rescued: int
    rescued_partial: int
    unverified: int


def _judge_facts(
    judge: Asker, text: str, facts: Sequence[Fact], *, kind: str, size: int
) -> _Verdicts:
    """Check every fact against the text, then give the absent ones a second look.

    Args:
        judge: Asks the model; failures raise.
        text: What is scored, a note or a transcript.
        facts: Facts the text should state.
        kind: `note` or `transcript`, which picks the prompts.
        size: Facts per call.

    Raises:
        ValueError: If any answer is invalid.
    """
    check, refute = _PROMPT_FILES[kind]
    absent: list[Fact] = []
    for batch in _batches(facts, size):
        keys = _keys(batch)
        prompt = _render(_template(check), text, batch)
        verdicts = _verdicts(
            judge.ask(prompt, _check_schema(keys)), keys, {"present", "absent"}
        )
        absent += [
            fact
            for key, fact in zip(keys, batch, strict=True)
            if verdicts[key] == "absent"
        ]

    still_absent = set()
    rescued = rescued_partial = unverified = 0
    for batch in _batches(absent, size):
        keys = _keys(batch)
        prompt = _render(_template(refute), text, batch)
        verdicts = _verdicts(
            judge.ask(prompt, _refute_schema(keys)), keys, {"full", "partial", "no"}
        )
        for key, fact in zip(keys, batch, strict=True):
            found = verdicts[key]["found"]
            if found != "no" and quote_in_text(verdicts[key]["quote"], text):
                rescued += 1
                rescued_partial += found == "partial"
                continue
            unverified += found != "no"
            still_absent.add(fact.id)
    return _Verdicts(frozenset(still_absent), rescued, rescued_partial, unverified)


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


def _details(facts: Sequence[Fact], verdicts: _Verdicts) -> dict[str, object]:
    """Count facts and survivors by severity, and name the missing ones."""
    details: dict[str, object] = {
        "facts": float(len(facts)),
        "present": float(len(facts) - len(verdicts.absent)),
        "rescued": float(verdicts.rescued),
        "rescued_partial": float(verdicts.rescued_partial),
        "unverified_rescues": float(verdicts.unverified),
    }
    for severity in (*SEVERITIES, None):
        group = [fact for fact in facts if fact.severity == severity]
        label = severity or "ungraded"
        present = [fact for fact in group if fact.id not in verdicts.absent]
        details[f"{label}_facts"] = float(len(group))
        details[f"{label}_present"] = float(len(present))
    details["missing_critical"] = [
        f"{fact.id}: {fact.text}"
        for fact in facts
        if fact.severity == "critical" and fact.id in verdicts.absent
    ]
    details["missing_ids"] = [fact.id for fact in facts if fact.id in verdicts.absent]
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
    version: int = 1
    judge: Asker | None = None
    facts_per_call: int = _DEFAULT_FACTS_PER_CALL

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
        unknown = set(settings) - {"facts_per_call"}
        if unknown:
            raise ValueError(f"Unknown settings for {self.name}: {sorted(unknown)}")
        size = settings.get("facts_per_call", self.facts_per_call)
        if not isinstance(size, int) or size < 1:
            raise ValueError("facts_per_call must be a positive integer.")
        return replace(self, facts_per_call=size)

    def describe(self, language: str) -> dict[str, object]:
        """Record the settings, and whether the language was ever checked.

        Fact lists are English so far. Text in another language still scores, but
        nobody has measured how the judge does across languages.
        """
        return {
            "prompts": "OmissionBench bd64b4e, pipeline_check_binary and refute",
            "facts_per_call": self.facts_per_call,
            "checked": language == "en",
        }

    def score(self, prediction: Prediction, sample: Sample) -> Score | None:
        """Check the sample's facts; a sample without facts gets no score.

        Raises:
            ValueError: If the judge gives an invalid answer.
        """
        facts = sample.artifacts.get("facts")
        if not isinstance(facts, Facts) or not facts.must_say():
            return None
        checked = facts.must_say()
        text = _text(prediction, self.kind)
        verdicts = _judge_facts(
            self.judge, text, checked, kind=self.kind, size=self.facts_per_call
        )
        details = _details(checked, verdicts)
        return Score(self.name, details["present"] / details["facts"], details)

    def aggregate(self, scores: Sequence[Score]) -> dict[str, float]:
        """Average per sample, pool facts by severity, and count critical misses.

        `missing_critical` is the share of samples with at least one critical fact
        that miss one or more. Severity keys appear only when some sample has such
        facts.
        """
        total = sum(score.details["facts"] for score in scores)
        present = sum(score.details["present"] for score in scores)
        result = {
            "mean": sum(score.value for score in scores) / len(scores),
            "pooled": present / total,
        }
        for label in (*SEVERITIES, "ungraded"):
            facts = sum(score.details[f"{label}_facts"] for score in scores)
            if facts:
                kept = sum(score.details[f"{label}_present"] for score in scores)
                result[label] = kept / facts
        graded = [score for score in scores if score.details["critical_facts"]]
        if graded:
            missing = sum(bool(score.details["missing_critical"]) for score in graded)
            result["missing_critical"] = missing / len(graded)
        return result
