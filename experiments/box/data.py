"""Prepare the text datasets the box evaluation needs, from data already on the machine.

    python experiments/box/data.py translated ROWS.jsonl NAME [--split SPLIT]
    python experiments/box/data.py plain SOURCE NAME
    python experiments/box/data.py heard RUN SOURCE NAME

`translated` converts rows of the translated PriMock57 format. `plain` copies a dataset
without its speakers or audio, which is what Scribnic's live page gives the note model.
`heard` keeps the reference notes but takes the text one speech run understood, so each
recording is transcribed once and read by every note model.
"""

import argparse
import json
import os
from pathlib import Path

from scribe_eval.artifacts import (
    Artifact,
    DiarizedTranscript,
    Note,
    Segment,
    Transcript,
    load_artifact,
)
from scribe_eval.datasets import omissionbench
from scribe_eval.datasets.prepared import sample_directory, write_dataset, write_sample

DATA = Path(os.getenv("SCRIBE_EVAL_DATA", "data"))


def _describe(name: str, like: dict, split: str = "all") -> None:
    """Describe a dataset, taking everything but its samples from another description."""
    root = DATA / name
    ids = sorted(path.name for path in (root / "samples").iterdir())
    write_dataset(
        root,
        name=name,
        version=like["version"],
        language=like["language"],
        license=like["license"],
        source=like["source"],
        splits={split: ids},
    )
    print(name, len(ids), "samples")


def translated(rows: Path, name: str, split: str) -> None:
    """Convert translated dialogues and notes, one JSON row per consultation."""
    entries = [json.loads(line) for line in rows.read_text("utf-8").splitlines()]
    for row in entries:
        # Speech nobody could make out is an empty turn.
        turns = [turn for turn in row["turns"] if turn["text"].strip()]
        said = Transcript(tuple(Segment(turn["text"]) for turn in turns))
        spoken = DiarizedTranscript(
            tuple(Segment(turn["text"], turn["speaker"]) for turn in turns)
        )
        write_sample(DATA / name, row["id"], [said, spoken, Note(row["note"])], {})
    _describe(
        name,
        {
            "version": entries[0]["source_revision"],
            # Metrics choose their rules by "es", not "es-ES".
            "language": entries[0]["language"].split("-")[0],
            "license": "CC-BY-4.0",
            "source": "machine translation of the original dataset",
        },
        split,
    )


def _write_texts(source: str, name: str, texts: dict[str, Transcript]) -> None:
    """Write texts with the reference note and the facts of their consultation."""
    stratum = {"primock57": "primock", "aci_bench": "aci"}[source]
    facts = omissionbench.load_facts(stratum, DATA / "omissionbench", download=True)
    for sample_id, text in texts.items():
        reference = sample_directory(DATA / source, sample_id) / "note.json"
        artifacts: list[Artifact] = [text, load_artifact(reference)]
        if sample_id in facts:
            artifacts.append(facts[sample_id])
        write_sample(DATA / name, sample_id, artifacts, {})
    _describe(name, json.loads((DATA / source / "dataset.json").read_text("utf-8")))


def plain(source: str, name: str) -> None:
    """Drop speakers and audio."""
    texts = {}
    for sample in sorted((DATA / source / "samples").iterdir()):
        spoken = load_artifact(sample / "diarized_transcript.json")
        assert isinstance(spoken, DiarizedTranscript)
        turns = tuple(Segment(segment.text) for segment in spoken.segments)
        texts[sample.name] = Transcript(turns)
    _write_texts(source, name, texts)


def heard(run: Path, source: str, name: str) -> None:
    """Use the text of a finished speech run, leaving out the samples that failed."""
    texts = {}
    predictions = run / "datasets" / source / "predictions.jsonl"
    for line in predictions.read_text("utf-8").splitlines():
        row = json.loads(line)
        if row["status"] != "success":
            print("left out", row["sample_id"], row["error"])
            continue
        text = load_artifact(run / row["run_directory"] / "transcript.json")
        assert isinstance(text, Transcript)
        texts[row["sample_id"]] = text
    _write_texts(source, name, texts)


def main() -> None:
    """Read the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    command = commands.add_parser("translated")
    command.add_argument("rows", type=Path)
    command.add_argument("name")
    command.add_argument("--split", default="all")
    command = commands.add_parser("plain")
    command.add_argument("source")
    command.add_argument("name")
    command = commands.add_parser("heard")
    command.add_argument("run", type=Path)
    command.add_argument("source")
    command.add_argument("name")
    options = vars(parser.parse_args())
    {"translated": translated, "plain": plain, "heard": heard}[options.pop("command")](
        **options
    )


if __name__ == "__main__":
    main()
