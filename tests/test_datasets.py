"""Check conversion from raw formats to the common one."""

import csv
import json
import shutil
import subprocess
import tempfile
import unittest
import wave
import zipfile
from pathlib import Path
from unittest import mock

import numpy as np

from scribe_eval.artifacts import Note
from scribe_eval.datasets import aci_bench, primock57, teme
from scribe_eval.datasets.prepared import PreparedDataset, write_dataset, write_sample

TEXTGRID = """
        intervals [1]:
            xmin = 0
            xmax = 1.5
            text = ""
        intervals [2]:
            xmin = 1.5
            xmax = 3.25
            text = "Hello <UNSURE>doctor</UNSURE> <UNIN/> <INAUDIBLE_SPEECH/> ""yes""."
        intervals [3]:
            xmin = 3.25
            xmax = 4
            text = "<UNIN/>"
"""


def write_wav(path: Path, samples: list[int]) -> None:
    """Write a short mono PCM16 file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as audio:
        audio.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        audio.writeframes(np.array(samples, dtype="<i2").tobytes())


class AciBenchSpeakerReviewTests(unittest.TestCase):
    def test_labels_follow_how_many_models_flagged(self):
        labels = [aci_bench.speaker_tags(count) for count in range(4)]
        self.assertEqual(labels, ["ok", "doubtful", "suspect", "suspect"])

    def test_review_labels_167_ok_12_doubtful_and_28_suspect(self):
        flags = aci_bench.read_speaker_review()
        visits = [f"D2N{number:03d}" for number in range(1, 208)]
        self.assertLessEqual(set(flags), set(visits))
        labels = [aci_bench.speaker_tags(flags.get(visit, 0)) for visit in visits]
        counts = {label: labels.count(label) for label in set(labels)}
        self.assertEqual(counts, {"ok": 167, "doubtful": 12, "suspect": 28})
        self.assertEqual(flags["D2N034"], 3)
        self.assertEqual(flags["D2N172"], 3)


class PreparedSplitTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def test_official_splits_keep_only_samples_on_disk(self):
        root = self.root / "split"
        for sample_id in ("a", "b"):
            write_sample(root, sample_id, [Note("x")], {})
        splits = {"train": ["a", "missing"], "test": ["b"], "valid": ["gone"]}
        write_dataset(
            root,
            name="split",
            version="1",
            language="en",
            license="t",
            source="t",
            splits=splits,
        )
        self.assertEqual(PreparedDataset(root).splits, {"train": ["a"], "test": ["b"]})

    def test_sample_in_no_official_split_is_an_error(self):
        root = self.root / "orphan"
        write_sample(root, "a", [Note("x")], {})
        with self.assertRaisesRegex(ValueError, "in no split: a"):
            write_dataset(
                root,
                name="orphan",
                version="1",
                language="en",
                license="t",
                source="t",
                splits={"train": ["b"]},
            )


class PriMockTests(unittest.TestCase):
    def test_textgrid_keeps_unsure_words_and_drops_empty_intervals(self):
        segments = primock57.parse_textgrid(TEXTGRID, "doctor")
        self.assertEqual(len(segments), 1)
        self.assertEqual(segments[0].text, 'Hello doctor "yes".')
        self.assertEqual((segments[0].start, segments[0].end), (1.5, 3.25))
        self.assertEqual(segments[0].role, "doctor")

    def test_mix_averages_channels_and_pads_the_shorter_one(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_wav(root / "d.wav", [100, 200, 300])
            write_wav(root / "p.wav", [300])
            duration = primock57.mix_channels(
                root / "d.wav", root / "p.wav", root / "m.wav"
            )
            with wave.open(str(root / "m.wav"), "rb") as audio:
                mixed = np.frombuffer(audio.readframes(3), dtype="<i2")
        self.assertEqual(mixed.tolist(), [200, 100, 150])
        self.assertEqual(duration, 3 / 16000)

    def test_local_copy_converts_without_network(self):
        with tempfile.TemporaryDirectory() as directory:
            raw = Path(directory) / "raw"
            sample = "day1_consultation01"
            note = {"note": "Imp: gastroenteritis", "presenting_complaint": "x"}
            note["highlights"] = []
            (raw / "notes").mkdir(parents=True)
            (raw / "transcripts").mkdir()
            (raw / "notes" / f"{sample}.json").write_text(json.dumps(note), "utf-8")
            for speaker in ("doctor", "patient"):
                path = raw / "transcripts" / f"{sample}_{speaker}.TextGrid"
                path.write_text(TEXTGRID, "utf-8")
                write_wav(raw / "audio" / f"{sample}_{speaker}.wav", [1, 2])

            output = Path(directory) / "primock57"
            primock57.prepare(output, source=raw)
            dataset = PreparedDataset(output)
            loaded = dataset.sample(sample)
            self.assertEqual(dataset.provides, {"audio", "diarized_transcript", "note"})
            self.assertEqual(loaded.language, "en")
            self.assertEqual(loaded.artifact("note").text, "Imp: gastroenteritis")
            self.assertEqual(len(loaded.artifact("transcript").segments), 2)


class TemeTests(unittest.TestCase):
    def test_turns_keep_speakers_but_not_estimated_times(self):
        dialogue = {
            "turns": [{"speaker": "Doctor", "text": "Hola", "duration_estimate": 3}]
        }
        segment = teme.dialogue_transcript(dialogue).segments[0]
        self.assertEqual(segment.speaker, "Doctor")
        self.assertIsNone(segment.start)


def write_teme_zip(path: Path, numbers: list[int]) -> None:
    """Write an archive in TEME-v1's layout, with placeholder MP3 bytes."""
    with zipfile.ZipFile(path, "w") as bundle:
        for number in numbers:
            dialogue = {
                "scenario_id": f"consulta_{number}",
                "title": "Consulta",
                "context": "Resumen que no es una nota",
                "turns": [
                    {"speaker": "Doctor", "text": "¿Qué le pasa?"},
                    {"speaker": "PacienteMujer", "text": "Me duele la cabeza."},
                ],
            }
            name = f"dialogues/dialogue{number}_original.json"
            bundle.writestr(name, json.dumps(dialogue))
            bundle.writestr(f"audio_dialogues/dialogue{number}.modify.mp3", b"mp3")


def fake_decode(data: bytes, output: Path) -> None:
    """Stand in for ffmpeg with half a second of silence."""
    write_wav(output, [0] * 8000)


class TemeArchiveTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.archive = self.root / "teme.zip"
        write_teme_zip(self.archive, [1, 2, 10])

    def prepare(self, **selection) -> PreparedDataset:
        """Convert the fake archive without ffmpeg."""
        output = self.root / "teme"
        with (
            mock.patch.object(teme, "decode_mp3", fake_decode),
            mock.patch.object(teme.shutil, "which", return_value="/usr/bin/ffmpeg"),
        ):
            teme.prepare(output, source=self.archive, **selection)
        return PreparedDataset(output)

    def test_converts_audio_and_script_without_a_note(self):
        dataset = self.prepare()
        sample = dataset.sample("dialogue2")
        self.assertEqual(dataset.provides, {"audio", "diarized_transcript"})
        self.assertEqual(dataset.language, "es")
        self.assertEqual(
            sample.artifact("diarized_transcript").segments[1].speaker, "PacienteMujer"
        )
        self.assertEqual(sample.metadata["audio_seconds"], 0.5)
        self.assertEqual(sample.metadata["scenario_id"], "consulta_2")

    def test_limit_follows_numeric_order(self):
        dataset = self.prepare(limit=2)
        self.assertEqual(dataset.splits["all"], ["dialogue1", "dialogue2"])

    def test_ids_select_dialogues(self):
        dataset = self.prepare(ids=["dialogue10"])
        self.assertEqual(dataset.splits["all"], ["dialogue10"])

    def test_unknown_id_is_an_error(self):
        with self.assertRaisesRegex(ValueError, "dialogue99"):
            self.prepare(ids=["dialogue99"])

    def test_missing_ffmpeg_is_explained(self):
        with mock.patch.object(teme.shutil, "which", return_value=None):
            with self.assertRaisesRegex(FileNotFoundError, "ffmpeg"):
                teme.prepare(self.root / "teme", source=self.archive)

    @unittest.skipUnless(shutil.which("ffmpeg"), "needs ffmpeg")
    def test_decode_writes_16_khz_mono_pcm(self):
        mp3 = subprocess.run(
            [
                "ffmpeg",
                "-hide_banner",
                "-loglevel",
                "error",
                "-f",
                "lavfi",
                "-i",
                "sine=frequency=440:sample_rate=8000:duration=0.5",
                "-f",
                "mp3",
                "pipe:1",
            ],
            capture_output=True,
            check=True,
        ).stdout
        output = self.root / "audio.wav"
        teme.decode_mp3(mp3, output)
        with wave.open(str(output), "rb") as audio:
            params = (audio.getnchannels(), audio.getsampwidth(), audio.getframerate())
        self.assertEqual(params, (1, 2, 16000))

    @unittest.skipUnless(shutil.which("ffmpeg"), "needs ffmpeg")
    def test_undecodable_audio_is_an_error(self):
        with self.assertRaisesRegex(ValueError, "could not decode"):
            teme.decode_mp3(b"not audio", self.root / "audio.wav")


ACI_DIALOGUE = """[doctor] hi , martha . how are you ?

[patient] i'm doing okay .
all right . any other questions for me ?
[patient_guest] she has n't slept .
[doctor]
[ inaudible 00:09:25 ] sick every month .
"""


class AciBenchDialogueTests(unittest.TestCase):
    def setUp(self):
        self.segments = aci_bench.parse_dialogue(ACI_DIALOGUE).segments

    def test_speaker_tags_become_speakers(self):
        speakers = [segment.speaker for segment in self.segments]
        self.assertEqual(speakers, ["doctor", "patient", None, "patient_guest", None])
        self.assertEqual(self.segments[0].text, "hi , martha . how are you ?")
        self.assertIsNone(self.segments[0].start)

    def test_untagged_lines_stay_unattributed_with_their_words(self):
        self.assertEqual(
            self.segments[2].text, "all right . any other questions for me ?"
        )
        self.assertEqual(
            self.segments[4].text, "[ inaudible 00:09:25 ] sick every month ."
        )

    def test_corrections_include_deleted_words(self):
        edits = aci_bench.asr_corrections(
            "take fifty by mouth daily", "take 15 by daily"
        )
        self.assertEqual(
            edits,
            [{"asr": "fifty", "corrected": "15"}, {"asr": "mouth", "corrected": ""}],
        )

    def test_blank_lines_and_bare_tags_leave_no_empty_turn(self):
        self.assertEqual(len(self.segments), 5)
        self.assertTrue(all(segment.text for segment in self.segments))


# Split, file prefix in the repository, and subset of the one fake encounter.
ACI_FILES = [
    ("train", "train", "virtassist"),
    ("valid", "valid", "virtscribe"),
    ("test1", "clinicalnlp_taskB_test1", "aci"),
    ("test2", "clinicalnlp_taskC_test2", "aci"),
    ("test3", "clef_taskC_test3", "aci"),
]


# Columns of the challenge metadata files, in the repository's order.
ACI_METADATA = [
    "dataset",
    "encounter_id",
    "id",
    "doctor_name",
    "patient_gender",
    "patient_age",
    "patient_firstname",
    "patient_familyname",
    "cc",
    "2nd_complaints",
]


def write_csv(path: Path, header: list[str], rows: list[list[str]]) -> None:
    """Write a CSV file as the repository does, with quoted multi-line fields."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)


def write_aci_checkout(root: Path) -> None:
    """Write the files of a fake checkout: one encounter per split.

    The `aci` encounters also get a corrected ASR file; test1's fixes one word.
    """
    challenge = root / "data" / "challenge_data"
    experiments = root / "data" / "src_experiment_data"
    for number, (split, prefix, subset) in enumerate(ACI_FILES, 1):
        encounter = f"D2N{number:03d}"
        source_id = f"X{number}"
        dialogue = f"[doctor] hello {split} .\n[patient] hi ."
        note = f"  NOTE {split}\n\nPLAN\n"
        row = [subset, encounter, dialogue, note]
        write_csv(
            challenge / f"{prefix}.csv",
            ["dataset", "encounter_id", "dialogue", "note"],
            [row],
        )
        details = [subset, encounter, source_id, "", "male", "50", "Ann", "Lee"]
        details += [f"pain {number}", "gout; "]
        write_csv(challenge / f"{prefix}_metadata.csv", ACI_METADATA, [details])
        if subset == "aci":
            fixed = dialogue.replace("hello test1", "hello test one")
            row = [subset, source_id, fixed, note]
            header = ["dataset", "id", "dialogue", "note"]
            write_csv(experiments / f"{split}_aci_asrcorr.csv", header, [row])
        else:
            write_csv(
                experiments / f"{split}_aci_asrcorr.csv",
                ["dataset", "id", "dialogue", "note"],
                [],
            )


class AciBenchTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        write_aci_checkout(self.root / "checkout")

    def prepare(self, **selection) -> PreparedDataset:
        """Convert the fake checkout without network."""
        output = self.root / "aci_bench"
        aci_bench.prepare(output, source=self.root / "checkout", **selection)
        return PreparedDataset(output)

    def test_official_splits_and_subsets_are_kept(self):
        dataset = self.prepare()
        self.assertEqual(
            dataset.splits,
            {
                "train": ["D2N001"],
                "valid": ["D2N002"],
                "test1": ["D2N003"],
                "test2": ["D2N004"],
                "test3": ["D2N005"],
            },
        )
        sample = dataset.sample("D2N002")
        self.assertEqual(sample.split, "valid")
        self.assertEqual(sample.metadata["subset"], "virtscribe")
        self.assertEqual(sample.metadata["source_id"], "X2")
        self.assertEqual(sample.metadata["chief_complaint"], "pain 2")
        self.assertEqual(sample.metadata["secondary_complaints"], ["gout"])

    def test_only_aci_transcripts_are_asr(self):
        dataset = self.prepare()
        made = {
            sample_id: dataset.sample(sample_id).metadata["transcription"]
            for sample_id in ("D2N001", "D2N002", "D2N003")
        }
        self.assertEqual(made, {"D2N001": "human", "D2N002": "human", "D2N003": "asr"})

    def test_aci_visits_list_what_the_corrected_asr_fixes(self):
        dataset = self.prepare()
        self.assertEqual(
            dataset.sample("D2N003").metadata["asr_corrections"],
            [{"asr": "test1", "corrected": "test one"}],
        )
        self.assertEqual(dataset.sample("D2N004").metadata["asr_corrections"], [])
        self.assertNotIn("asr_corrections", dataset.sample("D2N001").metadata)

    def test_every_visit_has_a_speaker_tag_label(self):
        dataset = self.prepare()
        labels = {
            sample_id: dataset.sample(sample_id).metadata["speaker_tags"]
            for ids in dataset.splits.values()
            for sample_id in ids
        }
        # The review flags D2N004 with one model; the others aren't flagged.
        expected = {"D2N001": "ok", "D2N002": "ok", "D2N003": "ok"}
        expected |= {"D2N004": "doubtful", "D2N005": "ok"}
        self.assertEqual(labels, expected)

    def test_downloads_every_file_from_the_pinned_commit(self):
        checkout = self.root / "checkout"
        requested = []

        def fetch(url: str) -> bytes:
            """Serve the fake checkout, recording what was asked for."""
            requested.append(url)
            prefix = "https://raw.githubusercontent.com/wyim/aci-bench/"
            commit = "e75b383172195414a7a68843ec4876e83e5409f7/"
            self.assertTrue(url.startswith(prefix + commit), url)
            return (checkout / url.removeprefix(prefix + commit)).read_bytes()

        with mock.patch.object(aci_bench, "_fetch", fetch):
            aci_bench.prepare(self.root / "downloaded")
        files = {url.rsplit("/", 1)[1] for url in requested}
        expected = {f"{prefix}.csv" for _, prefix, _ in ACI_FILES}
        expected |= {f"{prefix}_metadata.csv" for _, prefix, _ in ACI_FILES}
        expected |= {f"{split}_aci_asrcorr.csv" for split, _, _ in ACI_FILES}
        self.assertEqual(files, expected)
        self.assertEqual(len(requested), 15)
        self.assertEqual(
            PreparedDataset(self.root / "downloaded").splits["test3"], ["D2N005"]
        )

    def test_transcript_and_note_without_audio(self):
        dataset = self.prepare()
        sample = dataset.sample("D2N001")
        self.assertEqual(dataset.provides, {"diarized_transcript", "note"})
        self.assertEqual(sample.artifact("note").text, "NOTE train\n\nPLAN")
        speakers = [s.speaker for s in sample.artifact("diarized_transcript").segments]
        self.assertEqual(speakers, ["doctor", "patient"])

    def test_ids_keep_only_splits_with_samples(self):
        dataset = self.prepare(ids=["D2N004"])
        self.assertEqual(dataset.splits, {"test2": ["D2N004"]})

    def test_limit_follows_id_order(self):
        dataset = self.prepare(limit=2)
        self.assertEqual(dataset.splits, {"train": ["D2N001"], "valid": ["D2N002"]})

    def test_unknown_id_is_an_error(self):
        with self.assertRaisesRegex(ValueError, "D2N999"):
            self.prepare(ids=["D2N999"])

    def test_subsets_that_disagree_are_an_error(self):
        path = self.root / "checkout/data/challenge_data/train_metadata.csv"
        path.write_text(path.read_text().replace("virtassist", "virtscribe"))
        with self.assertRaisesRegex(ValueError, "subset for D2N001"):
            self.prepare()

    def test_metadata_for_another_encounter_is_an_error(self):
        path = self.root / "checkout/data/challenge_data/valid_metadata.csv"
        path.write_text(path.read_text().replace("D2N002", "D2N099"))
        with self.assertRaisesRegex(ValueError, "valid_metadata.csv"):
            self.prepare()
