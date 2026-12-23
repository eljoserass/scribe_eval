"""Check the ACI-BENCH converter and ROUGE against the dataset's own paper and files.

Opt-in, since it needs the data: set `ACI_BENCH_CHECKOUT` to a clone of
wyim/aci-bench at `aci_bench.COMMIT`. It takes about fifteen seconds.

Yim et al., Scientific Data 10, 586 (2023): Table 3 has the corpus statistics and
Table 6 the full-note scores on test1. `results/` holds the authors' own scores.
"""

import csv
import json
import os
import re
import tempfile
import unittest
from pathlib import Path
from statistics import fmean

from scribe_eval.artifacts import Note
from scribe_eval.datasets import aci_bench
from scribe_eval.datasets.prepared import PreparedDataset
from scribe_eval.metrics import METRICS
from scribe_eval.telemetry import SampleTelemetry
from scribe_eval.types import Prediction

CHECKOUT = os.environ.get("ACI_BENCH_CHECKOUT")

# Table 3: encounters, mean turns, mean dialogue tokens, and encounters per subset.
TABLE_3 = {
    "train": (67, 56, 1301, {"virtassist": 20, "virtscribe": 12, "aci": 35}),
    "valid": (20, 53, 1221, {"virtassist": 5, "virtscribe": 4, "aci": 11}),
    "test1": (40, 52, 1231, {"virtassist": 10, "virtscribe": 8, "aci": 22}),
    "test2": (40, 56, 1382, {"virtassist": 10, "virtscribe": 8, "aci": 22}),
    "test3": (40, 58, 1334, {"virtassist": 10, "virtscribe": 8, "aci": 22}),
}

# Table 6, test1: ROUGE-1, ROUGE-2, and the column labelled ROUGE-L, in percent.
TABLE_6 = {
    "bart-large-xsum-samsum_clinicalnlp_taskB_test1_division_combined": (
        53.46,
        25.08,
        48.62,
    ),
    "test1GPT-4_": (51.76, 22.58, 45.97),
    "LED_clinicalnlp_taskB_test1_full": (28.37, 5.52, 22.78),
    "transcript_clinicalnlp_taskB_test1": (32.84, 12.53, 30.61),
}
# Visits whose ASR differs from data/src_experiment_data/*_aci_asrcorr.csv, found with a
# word diff written apart from the converter.
CORRECTED_VISITS = sorted(
    "D2N036 D2N037 D2N049 D2N050 D2N060 D2N061 D2N081 D2N116 D2N149 D2N150 D2N156 "
    "D2N157 D2N159 D2N187 D2N198 D2N205 D2N206".split()
)
# Half a unit in the last printed digit.
ROUNDING = 0.005 + 1e-9

# Paper's turn rule, from evaluation/data_statistics.py, and the lines it splits into.
PAPER_TURN = re.compile(r"\[\S+\]")
SPOKEN_TAG = re.compile(r"^[ \t]*\[(\S+)\][ \t]*\S", re.MULTILINE)
BARE_TAG = re.compile(r"^[ \t]*\[\S+\][ \t]*$", re.MULTILINE)


def read_rows(path: Path) -> list[dict[str, str]]:
    """Read a CSV file from the checkout."""
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


@unittest.skipUnless(CHECKOUT, "set ACI_BENCH_CHECKOUT to a clone of wyim/aci-bench")
class AciBenchPublishedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        """Convert the checkout once for every test."""
        cls.checkout = Path(CHECKOUT)
        temporary = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temporary.cleanup)
        output = Path(temporary.name) / "aci_bench"
        aci_bench.prepare(output, source=cls.checkout)
        cls.dataset = PreparedDataset(output)

    def raw_split(self, split: str) -> list[dict[str, str]]:
        """Read a split's challenge file directly, without the converter."""
        prefix = aci_bench.SPLIT_FILES[split]
        return read_rows(self.checkout / "data" / "challenge_data" / f"{prefix}.csv")

    def test_counts_turns_and_tokens_match_table_3(self):
        for split, (count, turns, tokens, subsets) in TABLE_3.items():
            samples = [self.dataset.sample(i) for i in self.dataset.splits[split]]
            turn_counts, token_counts, found = [], [], {}
            for sample in samples:
                segments = sample.artifact("diarized_transcript").segments
                tagged = sum(segment.speaker is not None for segment in segments)
                words = sum(len(segment.text.split()) for segment in segments)
                turn_counts.append(tagged)
                token_counts.append(words + tagged)
                subset = sample.metadata["subset"]
                found[subset] = found.get(subset, 0) + 1
            with self.subTest(split=split):
                self.assertEqual(len(samples), count)
                self.assertEqual(found, subsets)
                self.assertLessEqual(abs(fmean(turn_counts) - turns), 0.5)
                self.assertLessEqual(abs(fmean(token_counts) - tokens), 0.5)

    def test_every_sample_keeps_its_speakers_words_and_note(self):
        for split in aci_bench.SPLIT_FILES:
            for row in self.raw_split(split):
                sample = self.dataset.sample(row["encounter_id"])
                segments = sample.artifact("diarized_transcript").segments
                dialogue = row["dialogue"]
                bare = len(BARE_TAG.findall(dialogue))
                speakers = [s.speaker for s in segments if s.speaker is not None]
                words = sum(len(segment.text.split()) for segment in segments)
                with self.subTest(sample=sample.id):
                    self.assertEqual(sample.split, split)
                    self.assertEqual(speakers, SPOKEN_TAG.findall(dialogue))
                    self.assertEqual(
                        len(PAPER_TURN.findall(dialogue)), len(speakers) + bare
                    )
                    self.assertEqual(
                        words + len(speakers) + bare, len(dialogue.split())
                    )
                    self.assertTrue(all(segment.text for segment in segments))
                    self.assertEqual(sample.artifact("note").text, row["note"].strip())
                    self.assertTrue(sample.artifact("note").text)

    def score(self, stem: str, metric: str) -> float:
        """Average one note metric over a published prediction file, in percent."""
        path = self.checkout / "baselines" / "predictions" / f"{stem}.csv"
        scores = []
        for row in read_rows(path):
            sample = self.dataset.sample(row["encounter_id"])
            prediction = Prediction(
                "aci_bench",
                sample.id,
                "published",
                0,
                "transcript",
                "success",
                None,
                {"note": Note(row["note"])},
                SampleTelemetry(),
                "",
                "",
            )
            scores.append(METRICS[metric].score(prediction, sample))
        return 100 * METRICS[metric].aggregate(scores)["mean"]

    def test_rouge_1_and_2_match_table_6(self):
        for stem, (rouge_1, rouge_2, _) in TABLE_6.items():
            with self.subTest(predictions=stem):
                self.assertLessEqual(
                    abs(self.score(stem, "rouge_1") - rouge_1), ROUNDING
                )
                self.assertLessEqual(
                    abs(self.score(stem, "rouge_2") - rouge_2), ROUNDING
                )

    def test_rouge_lsum_matches_table_6_rouge_l(self):
        # evaluation/manuscript_table.ipynb fills the ROUGE-L column with rougeLsum.
        for stem, (_, _, rouge_l) in TABLE_6.items():
            with self.subTest(predictions=stem):
                score = self.score(stem, "rouge_lsum")
                self.assertLessEqual(abs(score - rouge_l), ROUNDING)

    def test_corrections_are_listed_for_the_17_visits_they_change(self):
        corrected = {}
        for ids in self.dataset.splits.values():
            for sample_id in ids:
                metadata = self.dataset.sample(sample_id).metadata
                if metadata.get("asr_corrections"):
                    corrected[sample_id] = metadata["asr_corrections"]
        self.assertEqual(sorted(corrected), CORRECTED_VISITS)
        self.assertEqual(corrected["D2N036"], [{"asr": "right", "corrected": "left"}])
        self.assertEqual(corrected["D2N159"], [{"asr": "mouth", "corrected": ""}])
        self.assertEqual(len(corrected["D2N081"]), 6)

    def test_speaker_tag_labels_by_split(self):
        expected = {
            "train": {"ok": 53, "doubtful": 5, "suspect": 9},
            "valid": {"ok": 16, "doubtful": 0, "suspect": 4},
            "test1": {"ok": 31, "doubtful": 1, "suspect": 8},
            "test2": {"ok": 35, "doubtful": 2, "suspect": 3},
            "test3": {"ok": 32, "doubtful": 4, "suspect": 4},
        }
        for split, counts in expected.items():
            labels = [
                self.dataset.sample(sample_id).metadata["speaker_tags"]
                for sample_id in self.dataset.splits[split]
            ]
            with self.subTest(split=split):
                self.assertEqual({k: labels.count(k) for k in counts}, counts)

    def test_rouge_l_matches_the_authors_own_rouge_l(self):
        stem = "LED_clinicalnlp_taskC_test2_division_combined"
        results = json.loads((self.checkout / "results" / f"{stem}.json").read_text())
        expected = 100 * results["ALL"]["rougeL"]
        self.assertAlmostEqual(self.score(stem, "rouge_l"), expected, places=6)
