"""Check conversion from raw formats to the common one."""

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

from scribe_eval.datasets import fue, primock57, teme
from scribe_eval.datasets.prepared import PreparedDataset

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


def textgrid(*intervals: tuple[float, float, str]) -> str:
    """Write the intervals of one speaker's TextGrid tier."""
    lines = []
    for number, (start, end, text) in enumerate(intervals, start=1):
        lines += [
            f"        intervals [{number}]:",
            f"            xmin = {start} ",
            f"            xmax = {end} ",
            f'            text = "{text}" ',
        ]
    return "\n".join(lines) + "\n"


FUE_DOCTOR = textgrid(
    (0, 1.5, "Okay، صباح الخير يا <PII/>."), (1.5, 3, ""), (3, 4, "قست ال BP؟")
)
FUE_PATIENT = textgrid((1.5, 3, "<UNSURE>مش</UNSURE> عارف <UNIN/>"))
FUE_FIELDS = {"case_id": "s01", "medications": [{"brand": "Concor"}]}


def fue_files(voiced: list[str]) -> dict[str, bytes]:
    """Lay out FUE's repository: two written dialogues, some voiced.

    Voiced dialogues get re-timed TextGrids; their WAV files are left to the caller.
    """
    files = {
        "case_cards/s01_fields.json": json.dumps(FUE_FIELDS).encode(),
        "case_cards/s04_fields.json": b'{"case_id": "s04"}',
        # The transcriber's two-tier files, which the converter must not read.
        "transcripts/synthetic/raw/eg_s01_p1_doctor.TextGrid": b"",
    }
    stems = ["transcripts/synthetic/eg_s01_p1", "transcripts/synthetic/eg_s04_p2"]
    stems += [f"audio/synthetic/syn_{recording}" for recording in voiced]
    for stem in stems:
        files[f"{stem}_doctor.TextGrid"] = FUE_DOCTOR.encode()
        files[f"{stem}_patient.TextGrid"] = FUE_PATIENT.encode()
    return files


class FueTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.raw = self.root / "raw"
        for relative, data in fue_files(voiced=["eg_s01_p1"]).items():
            (self.raw / relative).parent.mkdir(parents=True, exist_ok=True)
            (self.raw / relative).write_bytes(data)
        write_wav(self.raw / "audio/synthetic/syn_eg_s01_p1.wav", [0] * 8000)

    def test_written_dialogues_merge_speakers_and_keep_case_fields(self):
        output = self.root / "fue_eg_synthetic"
        fue.prepare_synthetic(output, source=self.raw)
        dataset = PreparedDataset(output)
        self.assertEqual(dataset.splits, {"all": ["eg_s01_p1", "eg_s04_p2"]})
        self.assertEqual(dataset.provides, {"diarized_transcript"})
        self.assertEqual(dataset.language, "ar")
        self.assertIn("do not redistribute", dataset.license)
        self.assertEqual(dataset.version, fue.COMMIT)

        sample = dataset.sample("eg_s01_p1")
        segments = sample.artifact("diarized_transcript").segments
        self.assertEqual(
            [(s.speaker, s.text) for s in segments],
            [
                ("doctor", "Okay، صباح الخير يا ."),
                ("patient", "مش عارف"),
                ("doctor", "قست ال BP؟"),
            ],
        )
        self.assertEqual(
            sample.metadata,
            {
                "case_id": "s01",
                "pair_id": "p1",
                "synthetic": True,
                "reference_fields": FUE_FIELDS,
            },
        )

    def test_voiced_dialogues_copy_their_single_track(self):
        output = self.root / "fue_eg_synthetic_audio"
        fue.prepare_synthetic_audio(output, source=self.raw)
        dataset = PreparedDataset(output)
        self.assertEqual(dataset.splits, {"all": ["eg_s01_p1"]})
        self.assertEqual(dataset.provides, {"audio", "diarized_transcript"})
        sample = dataset.sample("eg_s01_p1")
        self.assertEqual(
            sample.artifact("audio").path.read_bytes(),
            (self.raw / "audio/synthetic/syn_eg_s01_p1.wav").read_bytes(),
        )
        self.assertEqual(sample.metadata["audio_seconds"], 0.5)
        self.assertEqual(sample.metadata["synthetic_audio"], "tts")
        self.assertEqual(len(sample.artifact("diarized_transcript").segments), 3)

    def test_audio_must_be_one_track_at_16_khz(self):
        path = self.raw / "audio/synthetic/syn_eg_s01_p1.wav"
        with wave.open(str(path), "wb") as audio:
            audio.setparams((2, 2, 16000, 0, "NONE", "not compressed"))
            audio.writeframes(b"\0" * 16)
        with self.assertRaisesRegex(ValueError, "Unexpected audio format"):
            fue.prepare_synthetic_audio(self.root / "out", source=self.raw)

    def test_ids_and_limit_select_dialogues(self):
        output = self.root / "fue_eg_synthetic"
        fue.prepare_synthetic(output, source=self.raw, limit=1)
        self.assertEqual(PreparedDataset(output).splits["all"], ["eg_s01_p1"])
        with self.assertRaisesRegex(ValueError, "eg_s09_p1"):
            fue.prepare_synthetic(output, source=self.raw, ids=["eg_s09_p1"])

    def test_git_hash_matches_git(self):
        expected = "ce013625030ba8dba906f756967f9e9ca394464a"
        self.assertEqual(fue._git_blob_hash(b"hello\n"), expected)

    def serve(self, files: dict[str, bytes], hashes: dict[str, str]):
        """Stand in for GitHub: a tree with `hashes`, and raw `files`."""
        tree = {
            "truncated": False,
            "tree": [{"path": path, "sha": sha} for path, sha in hashes.items()],
        }

        def fetch(url: str) -> bytes:
            """Answer one request."""
            if url.startswith("https://api.github.com/"):
                return json.dumps(tree).encode()
            prefix = f"https://raw.githubusercontent.com/{fue.REPOSITORY}/{fue.COMMIT}/"
            return files[url.removeprefix(prefix)]

        return mock.patch.object(fue, "_fetch", fetch)

    def test_downloads_from_the_pinned_commit_and_checks_hashes(self):
        files = fue_files(voiced=[])
        hashes = {path: fue._git_blob_hash(data) for path, data in files.items()}
        output = self.root / "downloaded"
        with self.serve(files, hashes):
            fue.prepare_synthetic(output, ids=["eg_s04_p2"])
        self.assertEqual(PreparedDataset(output).splits["all"], ["eg_s04_p2"])
        self.assertEqual(
            sorted(p.name for p in (output / "raw").rglob("*") if p.is_file()),
            [
                "eg_s04_p2_doctor.TextGrid",
                "eg_s04_p2_patient.TextGrid",
                "s04_fields.json",
            ],
        )

        hashes["case_cards/s01_fields.json"] = "0" * 40
        with self.serve(files, hashes):
            with self.assertRaisesRegex(ValueError, "Checksum mismatch"):
                fue.prepare_synthetic(output, ids=["eg_s01_p1"])
