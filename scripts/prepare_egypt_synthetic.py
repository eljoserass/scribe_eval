"""Convert the synthetic Egyptian Arabic consultations to the common format.

The source is a local clone of https://github.com/Mohamed19590/spanish-project, the
Egyptian side's materials for a feasibility test with IRYCIS. Its consultations are
role-plays of 8 fictional case cards, each by 3 doctor and patient pairs. No real
recording exists yet; this script reads only the synthetic files:

- `transcripts/synthetic/`: written dialogues for all 24 consultations, one Praat
  TextGrid per speaker, as in PriMock57. They become `egypt_synthetic`, for
  transcript-to-note runs.
- `audio/synthetic/`: 3 of those dialogues voiced by a text-to-speech model, doctor and
  patient mixed on one track, with TextGrids re-timed to the audio. They become
  `egypt_synthetic_audio`, for audio-to-note runs.

There are no reference notes yet. Each sample keeps its case card's reference fields
(diagnoses, medications, allergies, vitals) in its metadata, for a field metric.

The repository states no licence, so keep the converted data local.

Usage:
    uv run python scripts/prepare_egypt_synthetic.py path/to/spanish-project
"""

import argparse
import json
import re
import shutil
import subprocess
import wave
from pathlib import Path

from scribe_eval.artifacts import DiarizedTranscript, Segment
from scribe_eval.datasets.prepared import write_dataset, write_sample
from scribe_eval.datasets.primock57 import parse_textgrid

_SOURCE_URL = "https://github.com/Mohamed19590/spanish-project"
_RECORDING = re.compile(r"(eg_s(\d\d)_(p\d))_doctor\.TextGrid")
_SPEAKERS = ("doctor", "patient")
# PriMock57's parser already removes <UNSURE>, <UNIN/> and <INAUDIBLE_SPEECH/>.
_PII = re.compile(r"<PII/>")


def _commit(source: Path) -> str:
    """Return the clone's commit, the dataset version."""
    result = subprocess.run(
        ["git", "-C", str(source), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    )
    return result.stdout.strip()


def _segments(directory: Path, prefix: str) -> tuple[Segment, ...]:
    """Merge one recording's doctor and patient TextGrids in time order.

    Args:
        directory: Folder with `<prefix>_doctor.TextGrid` and `<prefix>_patient.TextGrid`.
        prefix: Recording file prefix, such as `eg_s01_p1` or `syn_eg_s01_p1`.
    """
    segments = []
    for speaker in _SPEAKERS:
        text = (directory / f"{prefix}_{speaker}.TextGrid").read_text(encoding="utf-8")
        segments += parse_textgrid(_PII.sub(" ", text), speaker)
    segments.sort(key=lambda segment: segment.start)
    return tuple(segments)


def _metadata(source: Path, case_id: str, pair_id: str) -> dict[str, object]:
    """Describe a recording with its case card's reference fields."""
    fields_path = source / "case_cards" / f"s{case_id}_fields.json"
    return {
        "case_id": f"s{case_id}",
        "pair_id": pair_id,
        "synthetic": True,
        "reference_fields": json.loads(fields_path.read_text(encoding="utf-8")),
    }


def _audio_seconds(path: Path) -> float:
    """Measure a WAV file, checking it is PCM16 mono at 16 kHz.

    Raises:
        ValueError: If the format differs.
    """
    with wave.open(str(path), "rb") as audio:
        params = (audio.getnchannels(), audio.getsampwidth(), audio.getframerate())
        if params != (1, 2, 16000):
            raise ValueError(f"{path.name} is not PCM16 mono at 16 kHz: {params}")
        return audio.getnframes() / audio.getframerate()


def _describe(root: Path, name: str, version: str) -> None:
    """Write `dataset.json` for converted samples."""
    write_dataset(
        root,
        name=name,
        version=version,
        language="ar",
        license="None stated; keep local",
        source=_SOURCE_URL,
    )


def convert_transcripts(source: Path, root: Path, version: str) -> int:
    """Convert the 24 synthetic dialogues; return how many were written."""
    directory = source / "transcripts" / "synthetic"
    count = 0
    for path in sorted(directory.glob("eg_s*_doctor.TextGrid")):
        match = _RECORDING.fullmatch(path.name)
        if match is None:
            continue
        recording, case_id, pair_id = match.groups()
        write_sample(
            root,
            recording,
            [DiarizedTranscript(_segments(directory, recording))],
            _metadata(source, case_id, pair_id),
        )
        count += 1
    _describe(root, "egypt_synthetic", version)
    return count


def convert_audio(source: Path, root: Path, version: str) -> int:
    """Convert the voiced dialogues; return how many were written."""
    directory = source / "audio" / "synthetic"
    count = 0
    for path in sorted(directory.glob("syn_eg_s*.wav")):
        recording = path.stem.removeprefix("syn_")
        match = _RECORDING.fullmatch(f"{recording}_doctor.TextGrid")
        if match is None:
            continue
        _, case_id, pair_id = match.groups()
        metadata = _metadata(source, case_id, pair_id)
        metadata["audio_seconds"] = _audio_seconds(path)
        write_sample(
            root,
            recording,
            [DiarizedTranscript(_segments(directory, path.stem))],
            metadata,
        )
        shutil.copyfile(path, root / "samples" / recording / "audio.wav")
        count += 1
    _describe(root, "egypt_synthetic_audio", version)
    return count


def main() -> None:
    """Convert both synthetic sets into `data/`."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("source", type=Path, help="Clone of spanish-project")
    parser.add_argument("--data", type=Path, default=Path("data"))
    arguments = parser.parse_args()
    version = _commit(arguments.source)
    transcripts = convert_transcripts(
        arguments.source, arguments.data / "egypt_synthetic", version
    )
    audio = convert_audio(
        arguments.source, arguments.data / "egypt_synthetic_audio", version
    )
    print(f"egypt_synthetic: {transcripts} samples; egypt_synthetic_audio: {audio}")


if __name__ == "__main__":
    main()
