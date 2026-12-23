"""What flows through a scribe, and the facts a consultation established.

Pipelines translate between these and their own types. The JSON form is plain, so
datasets and predictions stay readable without any pipeline installed.
"""

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import ClassVar, Literal, TypeAlias

ArtifactKind: TypeAlias = Literal[
    "audio", "transcript", "diarized_transcript", "note", "facts"
]
# What a pipeline can take or produce. Facts only come from datasets.
ARTIFACT_KINDS: tuple[ArtifactKind, ...] = (
    "audio",
    "transcript",
    "diarized_transcript",
    "note",
)


@dataclass(frozen=True)
class AudioFile:
    """A recording on disk, as mono PCM16 WAV at 16 kHz."""

    path: Path
    kind: ClassVar[ArtifactKind] = "audio"


@dataclass(frozen=True)
class Segment:
    """A piece of a transcript. Times are in seconds, and may be unknown."""

    text: str
    speaker: str | None = None
    start: float | None = None
    end: float | None = None
    role: str | None = None


@dataclass(frozen=True)
class Transcript:
    """Text with no reliable speaker attribution."""

    segments: tuple[Segment, ...]
    kind: ClassVar[ArtifactKind] = "transcript"

    @classmethod
    def from_text(cls, text: str) -> "Transcript":
        """Wrap plain text."""
        return cls((Segment(text),))

    @property
    def text(self) -> str:
        """The whole text."""
        return "\n".join(segment.text for segment in self.segments)


@dataclass(frozen=True)
class DiarizedTranscript:
    """Text attributed to speakers."""

    segments: tuple[Segment, ...]
    kind: ClassVar[ArtifactKind] = "diarized_transcript"

    @property
    def text(self) -> str:
        """The whole text."""
        return "\n".join(segment.text for segment in self.segments)

    def without_speakers(self) -> Transcript:
        """Drop identities, keeping text, turns, and times."""
        return Transcript(
            tuple(
                Segment(segment.text, start=segment.start, end=segment.end)
                for segment in self.segments
            )
        )


ReviewMethod: TypeAlias = Literal["facts_first", "check", "revise"]


@dataclass(frozen=True)
class NoteReview:
    """How a pipeline reviewed its own note, and what it found.

    Attributes:
        method: `facts_first` lists the facts and then writes the note; `check` lists
            them after writing and looks for each one in the draft; `revise` asks for
            a second version without a list.
        facts: Facts the model listed from the transcript.
        missing: Listed facts it didn't find in its draft, for `check`.
        draft: The note before the review, or None when there was none.
        error: Why the review stopped, or None. The note is then the draft.
    """

    method: ReviewMethod
    facts: tuple[str, ...] = ()
    missing: tuple[str, ...] = ()
    draft: str | None = None
    error: str | None = None


@dataclass(frozen=True)
class Note:
    """A clinical note, and the pipeline's own review of it, if it did one."""

    text: str
    review: NoteReview | None = None
    kind: ClassVar[ArtifactKind] = "note"


Severity: TypeAlias = Literal["critical", "supporting", "peripheral"]
SEVERITIES: tuple[Severity, ...] = ("critical", "supporting", "peripheral")


@dataclass(frozen=True)
class Fact:
    """One thing a consultation established, or a wrong claim a note must not make.

    Attributes:
        id: Unique within its list, and stable across preparations of one revision.
        text: The fact, in the facts' language.
        severity: How much leaving it out would matter, or None if the source didn't
            grade it. Ungraded facts count toward coverage, never as critical.
        must_say: False for a wrong claim, which a correct note must not make.
        evidence: A verbatim quote from the transcript, when the source gives one.
        attributes: Other fields the source gives, kept as text.
    """

    id: str
    text: str
    severity: Severity | None = None
    must_say: bool = True
    evidence: str | None = None
    attributes: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class Facts:
    """A consultation's facts, from a published answer key rather than a model run.

    Attributes:
        facts: The facts, in the source's order.
        language: Language of the fact text, which may differ from the dataset's.
        source: Where the list comes from, precise enough to download it again.
        revision: Pinned revision of the source.
        license: License of the source.
    """

    facts: tuple[Fact, ...]
    language: str
    source: str
    revision: str
    license: str
    kind: ClassVar[ArtifactKind] = "facts"

    def must_say(self) -> tuple[Fact, ...]:
        """Return the facts a correct text states, leaving out wrong claims."""
        return tuple(fact for fact in self.facts if fact.must_say)


Artifact: TypeAlias = AudioFile | Transcript | DiarizedTranscript | Note | Facts


def artifact_kind(value: str) -> ArtifactKind:
    """Check an artifact kind from a config file.

    Raises:
        ValueError: If the kind doesn't exist.
    """
    if value not in ARTIFACT_KINDS:
        raise ValueError(f"Unknown artifact kind: {value!r}")
    return value


def save_artifact(artifact: Artifact, path: Path) -> None:
    """Write an artifact as JSON."""
    data = {"kind": artifact.kind, **asdict(artifact)}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8",
    )


def _facts_from_json(data: dict) -> Facts:
    """Rebuild a fact list from its JSON form.

    Raises:
        ValueError: If a severity is unknown or fact IDs repeat.
    """
    facts = tuple(Fact(**entry) for entry in data["facts"])
    unknown = {fact.severity for fact in facts} - {None, *SEVERITIES}
    if unknown:
        raise ValueError(f"Unknown fact severity: {sorted(unknown)}")
    if len({fact.id for fact in facts}) != len(facts):
        raise ValueError("Fact IDs repeat.")
    return Facts(
        facts, data["language"], data["source"], data["revision"], data["license"]
    )


def _note_from_json(data: dict) -> Note:
    """Rebuild a note. Notes saved before reviews existed have no `review` key."""
    review = data.get("review")
    if review is None:
        return Note(data["text"])
    return Note(
        data["text"],
        NoteReview(
            review["method"],
            tuple(review["facts"]),
            tuple(review["missing"]),
            review["draft"],
            review["error"],
        ),
    )


def load_artifact(path: Path) -> Artifact:
    """Read an artifact from JSON.

    Raises:
        ValueError: If the file holds an unknown kind.
    """
    data = json.loads(path.read_text(encoding="utf-8"))
    kind = data.get("kind")
    if kind == "note":
        return _note_from_json(data)
    if kind == "facts":
        return _facts_from_json(data)
    if kind == "audio":
        return AudioFile(Path(data["path"]))
    segments = tuple(
        Segment(
            entry["text"],
            entry.get("speaker"),
            entry.get("start"),
            entry.get("end"),
            entry.get("role"),
        )
        for entry in data.get("segments", [])
    )
    if kind == "transcript":
        return Transcript(segments)
    if kind == "diarized_transcript":
        return DiarizedTranscript(segments)
    raise ValueError(f"Unknown artifact in {path}: {kind!r}")
