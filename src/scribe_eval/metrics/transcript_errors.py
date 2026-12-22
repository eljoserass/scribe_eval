"""Which transcription errors change clinical content, and which reach the note.

WER counts words, so a lost "no" weighs as much as a lost "um". These metrics give a
judge what was said next to what was written, a few utterances at a time:

- `transcript_errors` lists the errors that change clinical content. Each has its
  line, the words said and written, a type, and a severity.
- `transcript_errors_in_note` follows those errors into the generated note: does it
  repeat the error, say what was really said, or not mention it?

Severity asks what the clinicians of WER is Unaware were asked: reading only the
transcript, would it change your understanding of the patient's condition? The design
follows Google's CMWE: align, tag the changed words, and let a judge pick the critical
errors by type. The prompts are this project's. `docs/metrics.md` says how they agree
with clinicians, and how these metrics differ from CMWE.

References:
    Ellis et al., "WER is Unaware: Assessing How ASR Errors Distort Clinical
    Understanding in Patient Facing Dialogue", IWSDS 2026.
    https://arxiv.org/abs/2511.16544
    Hoang et al., "Measuring What Matters: Introducing LLM-as-a-Judge Metrics for
    Ambient Medical AI Scribe", ML4H 2026 Findings. https://arxiv.org/abs/2612.12392
    Latif et al., "Evaluating Robustness of LLM-Based Ambient Scribes for SOAP Note
    Generation", CHIL 2026. https://proceedings.mlr.press/v333/latif26a.html
"""

import json
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from difflib import SequenceMatcher

from ..judge import Asker
from ..types import Prediction, Requires, Sample, Score, find_artifact
from .alignment import LinePair, pair_lines, words_and_keys
from .models import apply_settings
from .text import normalize_text

ERROR_TYPES = (
    "medication",
    "number_or_dose",
    "negation",
    "symptom_or_diagnosis",
    "body_site",
    "other",
)
OUTCOMES = ("repeated", "corrected", "absent")
SERIOUS = 2

_ERRORS_PROMPT = """\
Below is part of a doctor-patient consultation, one utterance per line. It compares \
what was really said with what an automatic transcript wrote:
- [-words-] were said, but the transcript lacks them.
- {{+words+}} are in the transcript, but were not said there.
- Everything else was said and transcribed alike.

List every transcription error that changes clinical content. For each one give:
- line: the number of its line
- said: the exact words said, or "" if the transcript invented words
- written: the exact words written instead, or "" if they were lost
- type: medication (a drug's name), number_or_dose (amounts, doses, durations, \
frequencies, dates), negation (a yes or no turned round or lost), \
symptom_or_diagnosis, body_site, or other
- why: one short sentence
- severity: imagine reading ONLY the transcript, uncorrected. 2 = it could change \
what a clinician understands of the patient's condition or treatment. 1 = clinical \
information is lost or changed, but that understanding stays the same. 0 = no \
clinical effect.

Judge the words written, not what you guess was meant: do not repair a wrong word in \
your head. These are NOT errors: fillers, repetitions, false starts, punctuation, \
contractions, digits instead of number words, spelling variants that still read as \
the same word, and words that only moved to the line before or after. Many parts have \
no error: return an empty list for them.

Earlier lines, for context only:
{context}

Lines to check:
{lines}"""

_NOTE_PROMPT = """\
An automatic transcript of a doctor-patient consultation has errors, and a clinical \
note was written from it. For each error you get what was really SAID, what the \
transcript has WRITTEN instead, and the whole utterance both ways.

For each error, first explain in one short sentence what the note says about it, then \
choose an outcome:
- repeated: the note states the wrong information, or something that follows from it.
- corrected: the note states what was really said.
- absent: the note states neither.

Note:
{note}

Errors:
{errors}"""


@dataclass(frozen=True)
class TranscriptError:
    """One transcription error a judge found.

    Attributes:
        line: Position of the utterance in the reference.
        said: Words said; empty if the transcript invented some.
        written: Words written instead; empty if they were lost.
        type: One of `ERROR_TYPES`.
        severity: 1, clinical information changed; 2, so did the understanding.
        why: The judge's reason.
    """

    line: int
    said: str
    written: str
    type: str
    severity: int
    why: str


def mark_changes(pair: LinePair) -> str:
    """Write an utterance once, tagging the words lost `[-so-]` and added `{+so+}`."""
    said, said_keys = words_and_keys(pair.said)
    written, written_keys = words_and_keys(pair.written)
    matcher = SequenceMatcher(None, said_keys, written_keys, autojunk=False)
    parts = []
    for tag, start, end, written_start, written_end in matcher.get_opcodes():
        if tag == "equal":
            parts.extend(said[start:end])
            continue
        if end > start:
            parts.append(f"[-{' '.join(said[start:end])}-]")
        if written_end > written_start:
            parts.append(f"{{+{' '.join(written[written_start:written_end])}+}}")
    return " ".join(parts)


def _is_changed(pair: LinePair, language: str) -> bool:
    """Tell whether WER would count any error in the utterance."""
    said = normalize_text(pair.said, language)
    return said != normalize_text(pair.written, language)


def _errors_schema(lines: Sequence[int]) -> dict:
    """Describe the answer: a list of errors, each on one of the given lines."""
    text = {"type": "string"}
    # The reason comes before the severity so the judge explains before it rates.
    properties = {
        "line": {"type": "integer", "enum": list(lines)},
        "said": text,
        "written": text,
        "type": {"type": "string", "enum": list(ERROR_TYPES)},
        "why": text,
        "severity": {"type": "integer", "enum": [0, 1, 2]},
    }
    error = {
        "type": "object",
        "properties": properties,
        "required": list(properties),
    }
    return {
        "type": "object",
        "properties": {"errors": {"type": "array", "items": error}},
        "required": ["errors"],
    }


def find_errors(
    judge: Asker,
    pairs: Sequence[LinePair],
    language: str,
    *,
    lines_per_question: int = 10,
    context_lines: int = 3,
) -> list[TranscriptError]:
    """Ask about a transcript, some consecutive utterances at a time.

    Unchanged utterances are shown too, so the judge sees when words only moved to
    the next line. A part with no changes at all isn't asked about.

    Args:
        judge: Who answers.
        pairs: The whole consultation, line by line.
        language: ISO 639-1 code, to normalize the text as WER does.
        lines_per_question: Utterances per question.
        context_lines: Earlier utterances shown before them, as they were said.

    Returns:
        Errors of severity 1 and 2, in order.

    Raises:
        ValueError: If the judge gives no valid answer.
    """
    errors = []
    for start in range(0, len(pairs), lines_per_question):
        part = pairs[start : start + lines_per_question]
        if not any(_is_changed(pair, language) for pair in part):
            continue
        context = pairs[max(0, start - context_lines) : start]
        prompt = _ERRORS_PROMPT.format(
            context="\n".join(pair.said for pair in context) or "(none)",
            lines="\n".join(f"{pair.index}: {mark_changes(pair)}" for pair in part),
        )
        answer = judge.ask(prompt, _errors_schema([pair.index for pair in part]))
        found = [TranscriptError(**error) for error in answer["errors"]]
        errors.extend(error for error in found if error.severity > 0)
    return sorted(errors, key=lambda error: error.line)


def trace_to_note(
    judge: Asker,
    errors: Sequence[TranscriptError],
    pairs: Sequence[LinePair],
    note: str,
) -> list[dict[str, str]]:
    """Ask what the note says about each error, in one question.

    Returns:
        For each error, its `outcome`, one of `OUTCOMES`, and an `explanation`.

    Raises:
        ValueError: If the judge gives no valid answer.
    """
    if not errors:
        return []
    lines = {pair.index: pair for pair in pairs}
    listed = {
        f"error_{number}": {
            "said": error.said,
            "written": error.written,
            "utterance_said": lines[error.line].said,
            "utterance_written": lines[error.line].written,
        }
        for number, error in enumerate(errors, start=1)
    }
    verdict = {
        "type": "object",
        "properties": {
            "explanation": {"type": "string"},
            "outcome": {"type": "string", "enum": list(OUTCOMES)},
        },
        "required": ["explanation", "outcome"],
    }
    # One required key per error, so none can go unanswered.
    schema = {
        "type": "object",
        "properties": dict.fromkeys(listed, verdict),
        "required": list(listed),
    }
    shown = json.dumps(listed, ensure_ascii=False, indent=1)
    answer = judge.ask(_NOTE_PROMPT.format(note=note, errors=shown), schema)
    return [answer[name] for name in listed]


@dataclass(frozen=True)
class _JudgedErrors:
    """What both metrics share: the judge, their settings, and the first question."""

    group: str = "transcription_clinical"
    version: int = 1
    judge: Asker | None = None

    # Settings, from [metric_settings.<metric>].
    lines_per_question: int = 10
    context_lines: int = 3

    def with_judge(self, judge: Asker) -> "_JudgedErrors":
        """Return a copy that can score."""
        return replace(self, judge=judge)

    def with_settings(self, settings: Mapping[str, object]) -> "_JudgedErrors":
        """Return a copy that asks about more or fewer utterances at a time.

        Raises:
            ValueError: If a setting is unknown or out of range.
        """
        metric = apply_settings(self, settings, ("lines_per_question", "context_lines"))
        if metric.lines_per_question < 1 or metric.context_lines < 0:
            raise ValueError(
                "lines_per_question must be at least 1, and context_lines at least 0."
            )
        return metric

    def describe(self, language: str) -> dict[str, object]:
        """Report the settings, and whether this language was checked."""
        return {
            "lines_per_question": self.lines_per_question,
            "context_lines": self.context_lines,
            "checked_in_this_language": language == "en",
        }

    def _find(
        self, prediction: Prediction, sample: Sample
    ) -> tuple[list[LinePair], list[TranscriptError]]:
        """Align the transcripts and list the errors."""
        utterances = [s.text for s in sample.artifact("transcript").segments]
        predicted = find_artifact(prediction.artifacts, "transcript")
        pairs = pair_lines(utterances, predicted.text)
        errors = find_errors(
            self.judge,
            pairs,
            sample.language,
            lines_per_question=self.lines_per_question,
            context_lines=self.context_lines,
        )
        return pairs, errors


def _per_1000(count: float, words: float) -> float:
    """Express a count per 1,000 reference words."""
    return 1000 * count / words


@dataclass(frozen=True)
class TranscriptErrors(_JudgedErrors):
    """Transcription errors that change clinical content. Needs a judge.

    The value is the number of serious ones, severity 2, in a consultation.
    """

    name: str = "transcript_errors"
    requires: Requires = Requires(("transcript",), ("transcript",))

    def score(self, prediction: Prediction, sample: Sample) -> Score | None:
        """Count errors by severity and type; an empty reference gets no score."""
        pairs, errors = self._find(prediction, sample)
        words = sum(
            len(normalize_text(pair.said, sample.language).split()) for pair in pairs
        )
        if not words:
            return None
        serious = Counter(e.type for e in errors if e.severity == SERIOUS)
        details = {
            "reference_words": float(words),
            "errors": float(len(errors)),
            "serious": float(serious.total()),
            **{f"serious_{kind}": float(serious[kind]) for kind in ERROR_TYPES},
            "found": [asdict(error) for error in errors],
        }
        return Score(self.name, float(serious.total()), details)

    def aggregate(self, scores: Sequence[Score]) -> dict[str, float]:
        """Pool consultations: rates per 1,000 reference words, by type if serious."""
        words = sum(score.details["reference_words"] for score in scores)
        keys = ("errors", "serious", *(f"serious_{kind}" for kind in ERROR_TYPES))
        totals = {key: sum(score.details[key] for score in scores) for key in keys}
        rates = {
            f"{key}_per_1000_words": _per_1000(total, words)
            for key, total in totals.items()
        }
        return {"serious_per_consultation": totals["serious"] / len(scores), **rates}


@dataclass(frozen=True)
class TranscriptErrorsInNote(_JudgedErrors):
    """Transcription errors that the generated note repeats. Needs a judge.

    The value is the number repeated in a consultation, of severity 1 or 2.
    """

    name: str = "transcript_errors_in_note"
    requires: Requires = Requires(("transcript", "note"), ("transcript",))

    def score(self, prediction: Prediction, sample: Sample) -> Score:
        """Count what the note did with each error; none is a score of 0."""
        pairs, errors = self._find(prediction, sample)
        note = prediction.artifacts["note"].text
        verdicts = trace_to_note(self.judge, errors, pairs, note)
        traced = [
            {**asdict(error), **verdict}
            for error, verdict in zip(errors, verdicts, strict=True)
        ]
        counts = Counter(entry["outcome"] for entry in traced)
        serious = Counter(e["outcome"] for e in traced if e["severity"] == SERIOUS)
        details = {
            **{outcome: float(counts[outcome]) for outcome in OUTCOMES},
            **{f"serious_{outcome}": float(serious[outcome]) for outcome in OUTCOMES},
            "traced": traced,
        }
        return Score(self.name, float(counts["repeated"]), details)

    def aggregate(self, scores: Sequence[Score]) -> dict[str, float]:
        """Pool consultations: counts, and the share of errors the notes repeat."""
        keys = [*OUTCOMES, *(f"serious_{outcome}" for outcome in OUTCOMES)]
        totals = {key: sum(score.details[key] for score in scores) for key in keys}
        result = {"repeated_per_consultation": totals["repeated"] / len(scores)}
        errors = sum(totals[outcome] for outcome in OUTCOMES)
        serious = sum(totals[f"serious_{outcome}"] for outcome in OUTCOMES)
        # With no errors there is no share to report.
        if errors:
            result["repeated_share"] = totals["repeated"] / errors
        if serious:
            result["serious_repeated_share"] = totals["serious_repeated"] / serious
        return {**result, **totals}
