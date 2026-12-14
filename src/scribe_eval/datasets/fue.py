"""Convert FUE's synthetic consultations in Egyptian Arabic with English terms.

Future University in Egypt (FUE) published the materials of a feasibility test with
IRYCIS: 8 fictional case cards, each to be role-played by 3 doctor and patient-actor
pairs, 24 consultations in all. No real recording exists at the pinned commit, so only
the synthetic material is converted:

- `fue_eg_synthetic`: the 24 written dialogues in `transcripts/synthetic/`, one
  TextGrid per speaker as in PriMock57. No audio.
- `fue_eg_synthetic_audio`: 3 of those dialogues voiced by a text-to-speech model in
  `audio/synthetic/`, doctor and patient on one track, with TextGrids re-timed to it.

They are two datasets, not two splits, because validation checks an input against the
whole dataset: audio input on 24 samples, 3 with audio, would pass and then fail
mid-run.

There are no reference notes. Each sample keeps its case card's structured fields,
`case_cards/sNN_fields.json`, as `reference_fields` metadata.

The repository states no licence. Its files are downloaded at prepare time from a
pinned commit, checked against their Git hashes, and must not be redistributed.
"""

import hashlib
import json
import re
import shutil
import urllib.request
import wave
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from ..artifacts import DiarizedTranscript
from .prepared import sample_directory, write_dataset, write_sample
from .primock57 import parse_textgrid

REPOSITORY = "Mohamed19590/spanish-project"
COMMIT = "3a332086751038ce3e7ede88014e98a08e966f0b"
SOURCE_URL = f"https://github.com/{REPOSITORY}/tree/{COMMIT}"
LICENSE = "None stated; do not redistribute"
_RAW_URL = f"https://raw.githubusercontent.com/{REPOSITORY}/{COMMIT}"
_TREE_URL = f"https://api.github.com/repos/{REPOSITORY}/git/trees/{COMMIT}?recursive=1"

_TRANSCRIPTS = "transcripts/synthetic"
_AUDIO = "audio/synthetic"
_RECORDING = re.compile(r"eg_s(\d\d)_(p\d)")
_SPEAKERS = ("doctor", "patient")
# PriMock57's parser already removes <UNSURE>, <UNIN/>, and <INAUDIBLE_SPEECH/>.
_PII = re.compile(r"<PII\s*/>", re.IGNORECASE)
_SAMPLE_RATE = 16000


@dataclass(frozen=True)
class _Recording:
    """One consultation's raw files, as paths relative to the repository root."""

    id: str
    case_id: str
    pair_id: str
    textgrids: dict[str, str]
    fields: str
    audio: str | None

    @property
    def files(self) -> list[str]:
        """Every file its conversion reads."""
        audio = [self.audio] if self.audio else []
        return [*self.textgrids.values(), self.fields, *audio]


def prepare_synthetic(
    output: Path,
    *,
    source: Path | None = None,
    ids: Sequence[str] | None = None,
    limit: int | None = None,
) -> None:
    """Convert the 24 written dialogues, downloading what is missing.

    Args:
        output: Prepared dataset directory.
        source: Raw files, in the repository's layout, such as a clone. Defaults to
            `<output>/raw`, where missing files are downloaded from a pinned commit.
        ids: Dialogues to convert, such as `eg_s01_p1`; all by default.
        limit: Keep only the first dialogues, in name order.

    Raises:
        ValueError: If a requested ID does not exist or a download is corrupt.
    """
    _prepare(
        output,
        name="fue_eg_synthetic",
        voiced=False,
        source=source,
        ids=ids,
        limit=limit,
    )


def prepare_synthetic_audio(
    output: Path,
    *,
    source: Path | None = None,
    ids: Sequence[str] | None = None,
    limit: int | None = None,
) -> None:
    """Convert the voiced dialogues, about 19 MB, downloading what is missing.

    Args:
        output: Prepared dataset directory.
        source: Raw files, in the repository's layout, such as a clone. Defaults to
            `<output>/raw`, where missing files are downloaded from a pinned commit.
        ids: Dialogues to convert, such as `eg_s01_p1`; all by default.
        limit: Keep only the first dialogues, in name order.

    Raises:
        ValueError: If a requested ID does not exist, a download is corrupt, or the
            audio isn't mono PCM16 at 16 kHz.
    """
    _prepare(
        output,
        name="fue_eg_synthetic_audio",
        voiced=True,
        source=source,
        ids=ids,
        limit=limit,
    )


def _prepare(
    output: Path,
    *,
    name: str,
    voiced: bool,
    source: Path | None,
    ids: Sequence[str] | None,
    limit: int | None,
) -> None:
    """Convert the written or the voiced dialogues.

    Args:
        output: Prepared dataset directory.
        name: Dataset name, for `dataset.json`.
        voiced: Convert the text-to-speech recordings and their re-timed TextGrids.
        source: Local raw files; the pinned commit, through `<output>/raw`, if None.
        ids: Recording IDs to convert; all by default.
        limit: Keep only the first recordings.
    """
    directory, prefix = (_AUDIO, "syn_") if voiced else (_TRANSCRIPTS, "")
    hashes = _remote_files() if source is None else None
    root = source or output / "raw"
    if hashes is None:
        paths = [f"{directory}/{path.name}" for path in (root / directory).iterdir()]
    else:
        paths = list(hashes)
    available = _recording_ids(paths, directory, prefix)

    for recording_id in _select(available, ids, limit):
        recording = _recording(recording_id, directory, prefix, voiced=voiced)
        if hashes is not None:
            for relative in recording.files:
                _download(relative, root, hashes)
        _convert(recording, root, output)
    write_dataset(
        output,
        name=name,
        version=COMMIT,
        language="ar",
        license=LICENSE,
        source=SOURCE_URL,
    )


def _recording_ids(paths: Sequence[str], directory: str, prefix: str) -> list[str]:
    """Find recordings, such as `eg_s01_p1`, from their doctor TextGrids.

    Args:
        paths: Repository-relative file paths.
        directory: Folder to look in; subfolders don't count.
        prefix: File name prefix before the recording ID.
    """
    pattern = re.compile(
        rf"{re.escape(directory)}/{re.escape(prefix)}({_RECORDING.pattern})"
        r"_doctor\.TextGrid"
    )
    return sorted(match[1] for path in paths if (match := pattern.fullmatch(path)))


def _select(
    available: list[str], ids: Sequence[str] | None, limit: int | None
) -> list[str]:
    """Apply `ids` and `limit`, keeping name order.

    Raises:
        ValueError: If a requested ID is not available.
    """
    unknown = sorted(set(ids or ()) - set(available))
    if unknown:
        raise ValueError(f"Unknown dialogues: {', '.join(unknown)}")
    selected = [recording for recording in available if not ids or recording in ids]
    if limit is not None:
        selected = selected[:limit]
    return selected


def _recording(
    recording_id: str, directory: str, prefix: str, *, voiced: bool
) -> _Recording:
    """Name a recording's files after the repository's conventions.

    Args:
        recording_id: Such as `eg_s01_p1`: case card `s01`, pair `p1`.
        directory: Folder with its TextGrids, and its WAV file if voiced.
        prefix: File name prefix before the recording ID.
        voiced: Whether there is a WAV file.
    """
    case_number, pair_id = _RECORDING.fullmatch(recording_id).groups()
    stem = f"{directory}/{prefix}{recording_id}"
    return _Recording(
        id=recording_id,
        case_id=f"s{case_number}",
        pair_id=pair_id,
        textgrids={speaker: f"{stem}_{speaker}.TextGrid" for speaker in _SPEAKERS},
        fields=f"case_cards/s{case_number}_fields.json",
        audio=f"{stem}.wav" if voiced else None,
    )


def _convert(recording: _Recording, root: Path, output: Path) -> None:
    """Write one recording in the common format.

    Doctor and patient TextGrids share a timeline, so their utterances merge by start
    time. A WAV file is copied as it is: both speakers are already on one track.

    Args:
        recording: The recording's files.
        root: Raw files, in the repository's layout.
        output: Prepared dataset directory.
    """
    segments = []
    for speaker, relative in recording.textgrids.items():
        text = _PII.sub(" ", (root / relative).read_text(encoding="utf-8"))
        segments += parse_textgrid(text, speaker)
    segments.sort(key=lambda segment: segment.start)

    fields = (root / recording.fields).read_text(encoding="utf-8")
    metadata: dict[str, object] = {
        "case_id": recording.case_id,
        "pair_id": recording.pair_id,
        "synthetic": True,
        "reference_fields": json.loads(fields),
    }
    if recording.audio is not None:
        audio = root / recording.audio
        metadata["audio_seconds"] = _audio_seconds(audio)
        metadata["synthetic_audio"] = "tts"
        directory = sample_directory(output, recording.id)
        directory.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(audio, directory / "audio.wav")
    write_sample(output, recording.id, [DiarizedTranscript(tuple(segments))], metadata)


def _audio_seconds(path: Path) -> float:
    """Measure a recording, which must be mono PCM16 at 16 kHz with both speakers.

    Raises:
        ValueError: If the format differs.
    """
    with wave.open(str(path), "rb") as audio:
        params = (audio.getnchannels(), audio.getsampwidth(), audio.getframerate())
        if params != (1, 2, _SAMPLE_RATE):
            raise ValueError(f"Unexpected audio format {params} in {path}.")
        return audio.getnframes() / audio.getframerate()


def _fetch(url: str) -> bytes:
    """Download a file of a few megabytes at most."""
    request = urllib.request.Request(url, headers={"User-Agent": "scribe-eval"})
    with urllib.request.urlopen(request, timeout=120) as response:
        return response.read()


def _remote_files() -> dict[str, str]:
    """List the files of the pinned commit with their Git blob hashes.

    Raises:
        ValueError: If GitHub truncated the listing.
    """
    tree = json.loads(_fetch(_TREE_URL))
    if tree["truncated"]:
        raise ValueError(f"GitHub truncated the file list of {REPOSITORY}.")
    return {entry["path"]: entry["sha"] for entry in tree["tree"]}


def _git_blob_hash(data: bytes) -> str:
    """Hash file contents as Git does, so downloads can be checked against a tree."""
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def _download(relative: str, root: Path, hashes: dict[str, str]) -> None:
    """Download a file unless it is already there, checking its Git hash.

    Args:
        relative: Repository-relative path.
        root: Where the repository's layout is mirrored.
        hashes: Git blob hashes of the pinned commit, by path.

    Raises:
        ValueError: If the file isn't in the commit or its contents differ.
    """
    target = root / relative
    if target.exists():
        return
    if relative not in hashes:
        raise ValueError(f"{relative} is not in {REPOSITORY} at {COMMIT}.")
    data = _fetch(f"{_RAW_URL}/{relative}")
    if _git_blob_hash(data) != hashes[relative]:
        raise ValueError(f"Checksum mismatch for {relative}.")
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f"{target.name}.part")
    temporary.write_bytes(data)
    temporary.replace(target)
