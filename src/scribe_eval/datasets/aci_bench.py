"""Convert ACI-BENCH: role-played visits with transcripts and notes, and no audio.

Yim et al., "ACI-BENCH: a Novel Ambient Clinical Intelligence Dataset for
Benchmarking Automatic Visit Note Generation", Scientific Data 10, 586 (2023).
https://doi.org/10.1038/s41597-023-02487-3

The converter reads the challenge files: the ones behind MEDIQA-Chat 2023,
MEDIQA-Sum 2023, the paper's result tables, and MedHELM. Their transcripts are human
for the `virtassist` and `virtscribe` subsets and uncorrected ASR for `aci`. The
human-corrected ASR in `src_experiment_data` isn't converted; it is only compared
with the default, to record which `aci` visits have errors it fixes.
"""

import csv
import difflib
import json
import re
import urllib.request
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from ..artifacts import DiarizedTranscript, Note, Segment
from .prepared import write_dataset, write_sample

REPOSITORY = "wyim/aci-bench"
# The commit MedHELM pins. Data files are unchanged up to the January 2026 head.
COMMIT = "e75b383172195414a7a68843ec4876e83e5409f7"
_RAW_URL = f"https://raw.githubusercontent.com/{REPOSITORY}/{COMMIT}"
_CHALLENGE_DATA = "data/challenge_data"
_SOURCE_EXPERIMENTS = "data/src_experiment_data"

# Official split, and the prefix of its files in the challenge data.
SPLIT_FILES = {
    "train": "train",
    "valid": "valid",
    "test1": "clinicalnlp_taskB_test1",
    "test2": "clinicalnlp_taskC_test2",
    "test3": "clef_taskC_test3",
}
# How each subset's challenge transcript was made, per the paper's Methods.
TRANSCRIPTION = {"virtassist": "human", "virtscribe": "human", "aci": "asr"}

# How many of three language models flagged swapped speaker tags, by visit; see
# docs/datasets.md. Only IDs and counts are kept from that review.
_SPEAKER_REVIEW = Path(__file__).parent / "assets" / "aci_bench_speaker_review.json"

# A turn starts with a speaker tag, such as `[doctor]` or `[patient_guest]`. A
# transcriber's note like `[ inaudible 00:09:25 ]` has spaces, so it isn't one.
_TAGGED_LINE = re.compile(r"\[([^\s\]]+)\]\s*(.*)")


@dataclass(frozen=True)
class Encounter:
    """One visit as the challenge files give it, before conversion."""

    id: str
    split: str
    subset: str
    source_id: str
    dialogue: str
    note: str
    chief_complaint: str
    secondary_complaints: tuple[str, ...]


def parse_dialogue(text: str) -> DiarizedTranscript:
    """Split a dialogue into turns, one per line, keeping each line's speaker tag.

    A few lines have no tag. Most continue the doctor's previous turn, but not all,
    so they stay unattributed rather than guessed. Blank lines, and tags with no
    words after them, are dropped.

    Args:
        text: Lines such as `[doctor] hi , martha . how are you ?`.

    Returns:
        Turns without times; the dataset has none.
    """
    segments = []
    for line in text.splitlines():
        stripped = line.strip()
        tagged = _TAGGED_LINE.fullmatch(stripped)
        if tagged and tagged[2]:
            segments.append(Segment(tagged[2], tagged[1]))
        elif stripped and not tagged:
            segments.append(Segment(stripped))
    return DiarizedTranscript(tuple(segments))


def _fetch(url: str) -> bytes:
    """Download a small file."""
    request = urllib.request.Request(url, headers={"User-Agent": "scribe-eval"})
    with urllib.request.urlopen(request, timeout=120) as response:
        return response.read()


def _split_paths(source: Path, split: str) -> tuple[Path, Path]:
    """Locate a split's data and metadata files in the repository layout."""
    directory = source / _CHALLENGE_DATA
    prefix = SPLIT_FILES[split]
    return directory / f"{prefix}.csv", directory / f"{prefix}_metadata.csv"


def _corrected_path(source: Path, split: str) -> Path:
    """Locate a split's human-corrected ASR for the `aci` subset."""
    return source / _SOURCE_EXPERIMENTS / f"{split}_aci_asrcorr.csv"


def _download(source: Path) -> None:
    """Download the files the converter reads from the pinned commit, if missing."""
    for split in SPLIT_FILES:
        for path in (*_split_paths(source, split), _corrected_path(source, split)):
            if path.exists():
                continue
            relative = path.relative_to(source).as_posix()
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(_fetch(f"{_RAW_URL}/{relative}"))


def _read_csv(path: Path) -> list[dict[str, str]]:
    """Read a CSV file whose quoted fields span several lines."""
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def read_split(source: Path, split: str) -> list[Encounter]:
    """Read one official split, joining each encounter with its metadata.

    Args:
        source: A copy of the repository, or at least of `data/challenge_data`.
        split: One of `SPLIT_FILES`.

    Returns:
        Encounters in file order.

    Raises:
        ValueError: If the data and metadata files list different encounters or
            subsets, or a subset is unknown.
    """
    data_path, metadata_path = _split_paths(source, split)
    rows = _read_csv(data_path)
    metadata = {row["encounter_id"]: row for row in _read_csv(metadata_path)}
    if sorted(metadata) != sorted(row["encounter_id"] for row in rows):
        raise ValueError(f"{metadata_path.name} doesn't match {data_path.name}.")

    encounters = []
    for row in rows:
        details = metadata[row["encounter_id"]]
        subset = row["dataset"]
        if subset not in TRANSCRIPTION or details["dataset"] != subset:
            raise ValueError(f"Unexpected subset for {row['encounter_id']}: {subset}")
        complaints = details["2nd_complaints"].split(";")
        encounters.append(
            Encounter(
                id=row["encounter_id"],
                split=split,
                subset=subset,
                source_id=details["id"],
                dialogue=row["dialogue"],
                note=row["note"].strip(),
                chief_complaint=details["cc"].strip(),
                secondary_complaints=tuple(c.strip() for c in complaints if c.strip()),
            )
        )
    return encounters


def read_corrected_asr(source: Path) -> dict[str, str]:
    """Read the human-corrected ASR dialogues of the `aci` subset.

    Returns:
        Dialogues by source ID, such as `ACI001`.
    """
    corrected = {}
    for split in SPLIT_FILES:
        for row in _read_csv(_corrected_path(source, split)):
            corrected[row["id"]] = row["dialogue"]
    return corrected


def asr_corrections(asr: str, corrected: str) -> list[dict[str, str]]:
    """List the word edits that turn an ASR dialogue into its corrected version.

    Returns:
        One `{"asr": ..., "corrected": ...}` per edit, in dialogue order. Either side
        may be empty. The list is empty when both agree word for word.
    """
    asr_words = asr.split()
    corrected_words = corrected.split()
    matcher = difflib.SequenceMatcher(None, asr_words, corrected_words, autojunk=False)
    edits = []
    for operation, asr_start, asr_end, start, end in matcher.get_opcodes():
        if operation != "equal":
            edits.append(
                {
                    "asr": " ".join(asr_words[asr_start:asr_end]),
                    "corrected": " ".join(corrected_words[start:end]),
                }
            )
    return edits


def read_speaker_review(path: Path = _SPEAKER_REVIEW) -> dict[str, int]:
    """Read how many models flagged each visit's speaker tags; absent means none."""
    review = json.loads(path.read_text(encoding="utf-8"))
    return review["models_flagging"]


def speaker_tags(models_flagging: int) -> str:
    """Label a visit's speaker tags by how many of the three models flagged them.

    Returns:
        `ok` for none, `doubtful` for one, and `suspect` for two or three.
    """
    if models_flagging == 0:
        return "ok"
    if models_flagging == 1:
        return "doubtful"
    return "suspect"


def _select(
    encounters: list[Encounter], ids: Sequence[str] | None, limit: int | None
) -> list[Encounter]:
    """Apply `ids` and `limit`, in ID order.

    Raises:
        ValueError: If a requested ID doesn't exist.
    """
    available = {encounter.id for encounter in encounters}
    unknown = sorted(set(ids or ()) - available)
    if unknown:
        raise ValueError(f"Unknown encounters: {', '.join(unknown)}")
    ordered = sorted(encounters, key=lambda encounter: encounter.id)
    selected = [encounter for encounter in ordered if not ids or encounter.id in ids]
    if limit is not None:
        selected = selected[:limit]
    return selected


def _convert(
    encounter: Encounter,
    output: Path,
    *,
    corrected: dict[str, str],
    flags: dict[str, int],
) -> None:
    """Write one encounter in the common format.

    Args:
        encounter: The visit to write.
        output: Prepared dataset directory.
        corrected: Corrected ASR dialogues by source ID. An `aci` visit's metadata
            lists the edits between its transcript and this version.
        flags: How many models flagged swapped speaker tags, by encounter ID.

    Raises:
        ValueError: If an `aci` visit has no corrected version.
    """
    metadata: dict[str, object] = {
        "subset": encounter.subset,
        "transcription": TRANSCRIPTION[encounter.subset],
        "speaker_tags": speaker_tags(flags.get(encounter.id, 0)),
        "source_id": encounter.source_id,
        "chief_complaint": encounter.chief_complaint,
        "secondary_complaints": list(encounter.secondary_complaints),
    }
    if encounter.subset == "aci":
        if encounter.source_id not in corrected:
            raise ValueError(f"No corrected ASR for {encounter.id}.")
        fixed = corrected[encounter.source_id]
        metadata["asr_corrections"] = asr_corrections(encounter.dialogue, fixed)
    write_sample(
        output,
        encounter.id,
        [parse_dialogue(encounter.dialogue), Note(encounter.note)],
        metadata,
    )


def prepare(
    output: Path,
    *,
    source: Path | None = None,
    ids: Sequence[str] | None = None,
    limit: int | None = None,
) -> None:
    """Convert ACI-BENCH with its official splits, downloading what is missing.

    Each encounter becomes a sample named after its MEDIQA ID, such as `D2N001`,
    with a diarized transcript, a reference note, and its subset in metadata, with
    `speaker_tags` saying whether language models found its tags swapped. `aci`
    samples also list `asr_corrections`, the edits the corrected ASR makes.

    Args:
        output: Prepared dataset directory.
        source: A copy of the repository. Defaults to `<output>/raw`, where the
            challenge files and the corrected `aci` transcripts are downloaded from
            a pinned commit when missing.
        ids: Encounters to convert; all by default.
        limit: Keep only the first encounters, in ID order.

    Raises:
        ValueError: If a requested ID doesn't exist or the files disagree.
    """
    if source is None:
        source = output / "raw"
        _download(source)
    encounters = [
        encounter for split in SPLIT_FILES for encounter in read_split(source, split)
    ]
    corrected = read_corrected_asr(source)
    flags = read_speaker_review()
    for encounter in _select(encounters, ids, limit):
        _convert(encounter, output, corrected=corrected, flags=flags)

    splits = {split: [] for split in SPLIT_FILES}
    for encounter in encounters:
        splits[encounter.split].append(encounter.id)
    write_dataset(
        output,
        name="aci_bench",
        version=COMMIT,
        language="en",
        license="CC-BY-4.0",
        source=f"https://github.com/{REPOSITORY}",
        splits=splits,
    )
