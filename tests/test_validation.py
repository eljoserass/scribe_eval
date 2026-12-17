"""Check that bad combinations are caught before loading any model."""

import json
import tempfile
import unittest
from pathlib import Path

from scribe_eval.artifacts import Note, Transcript
from scribe_eval.config import DatasetEntry
from scribe_eval.datasets.prepared import (
    PreparedDataset,
    sample_directory,
    write_dataset,
    write_sample,
)
from scribe_eval.metrics import METRICS
from scribe_eval.validation import plan_dataset

from .helpers import FakePipeline, write_tiny_dataset


class ValidationTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name) / "tiny"
        write_tiny_dataset(self.root, ["a"])
        self.dataset = PreparedDataset(self.root)

    def plan(self, input_kind: str, metrics: tuple[str, ...]):
        """Validate one entry against the fake pipeline."""
        entry = DatasetEntry("tiny", "all", input_kind, metrics)
        return plan_dataset(entry, self.dataset, FakePipeline())

    def test_transcript_input_makes_wer_not_applicable(self):
        plan = self.plan("transcript", ("wer", "note_words"))
        self.assertEqual([metric.name for metric in plan.metrics], ["note_words"])
        self.assertIn("does not produce transcript", plan.not_applicable["wer"])

    def test_audio_input_allows_wer(self):
        self.assertEqual(self.plan("audio", ("wer",)).not_applicable, {})

    def test_missing_reference_is_an_error(self):
        root = self.root.parent / "no_notes"
        sample_directory(root, "a").mkdir(parents=True)
        (sample_directory(root, "a") / "audio.wav").touch()
        write_sample(root, "a", [Transcript.from_text("x")], {})
        write_dataset(
            root, name="no_notes", version="1", language="en", license="t", source="t"
        )
        entry = DatasetEntry("no_notes", "all", "audio", ("rouge_l",))
        with self.assertRaisesRegex(ValueError, "'note' reference"):
            plan_dataset(entry, PreparedDataset(root), FakePipeline())

    def test_missing_input_is_an_error(self):
        root = self.root.parent / "text_only"
        write_sample(root, "a", [Note("x")], {})
        write_dataset(
            root, name="text_only", version="1", language="en", license="t", source="t"
        )
        entry = DatasetEntry("text_only", "all", "audio", ())
        with self.assertRaisesRegex(ValueError, "no 'audio' input; it provides note"):
            plan_dataset(entry, PreparedDataset(root), FakePipeline())

    def test_unknown_split_lists_the_available_ones(self):
        entry = DatasetEntry("tiny", "test1", "audio", ())
        with self.assertRaisesRegex(ValueError, "no split 'test1'; it has all"):
            plan_dataset(entry, self.dataset, FakePipeline())

    def test_judged_metrics_need_a_judge(self):
        for metrics in (("link_correct",), ("grounding",)):
            with self.subTest(metrics=metrics):
                with self.assertRaisesRegex(ValueError, "judge"):
                    self.plan("audio", metrics)

    def test_judged_metric_without_prompts_for_the_language_is_an_error(self):
        root = self.root.parent / "german"
        write_tiny_dataset(root, ["a"])
        description = json.loads((root / "dataset.json").read_text())
        (root / "dataset.json").write_text(
            json.dumps({**description, "language": "de"})
        )
        entry = DatasetEntry("german", "all", "audio", ("grounding",))
        metrics = {"grounding": METRICS["grounding"].with_judge(object())}
        with self.assertRaisesRegex(ValueError, "not 'de'"):
            plan_dataset(entry, PreparedDataset(root), FakePipeline(), metrics=metrics)

    def test_unprepared_dataset_explains_what_to_do(self):
        with self.assertRaisesRegex(ValueError, "scribe-eval prepare"):
            PreparedDataset(self.root.parent / "missing")


class WhereTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name) / "tagged"
        tags = {"a": "ok", "b": "suspect", "c": "ok", "d": "doubtful", "e": "ok"}
        tags["f"] = "suspect"
        for sample_id, tag in tags.items():
            write_sample(
                root,
                sample_id,
                [Transcript.from_text("x"), Note("y")],
                {"speaker_tags": tag},
            )
        splits = {"train": ["a", "b", "c", "d"], "test": ["e", "f"]}
        write_dataset(
            root,
            name="tagged",
            version="1",
            language="en",
            license="t",
            source="t",
            splits=splits,
        )
        self.dataset = PreparedDataset(root)

    def plan(self, split: str = "train", **selection):
        """Select samples of a split that have good speaker tags."""
        selection.setdefault("where", {"speaker_tags": "ok"})
        entry = DatasetEntry("tagged", split, "transcript", (), **selection)
        return plan_dataset(entry, self.dataset, FakePipeline())

    def test_where_filters_inside_the_split(self):
        self.assertEqual(self.plan("train").sample_ids, ("a", "c"))
        self.assertEqual(self.plan("test").sample_ids, ("e",))

    def test_limit_applies_after_where(self):
        self.assertIn(self.plan(limit=1).sample_ids, (("a",), ("c",)))
        self.assertEqual(self.plan(limit=3).sample_ids, ("a", "c"))

    def test_ids_must_pass_where(self):
        self.assertEqual(self.plan(ids=("c",)).sample_ids, ("c",))
        with self.assertRaisesRegex(ValueError, "not in split 'train' with where"):
            self.plan(ids=("b",))

    def test_unknown_field_lists_the_fields(self):
        with self.assertRaisesRegex(
            ValueError, "has metadata 'tags'; it has speaker_tags"
        ):
            self.plan(where={"tags": "ok"})

    def test_no_match_lists_the_values(self):
        expected = (
            'speaker_tags values: "doubtful" \\(1\\), "ok" \\(2\\), "suspect" \\(1\\)'
        )
        with self.assertRaisesRegex(ValueError, expected):
            self.plan(where={"speaker_tags": "clean"})

    def test_frozen_ids_skip_the_filter(self):
        entry = DatasetEntry(
            "tagged", "train", "transcript", (), where={"speaker_tags": "ok"}
        )
        plan = plan_dataset(entry, self.dataset, FakePipeline(), sample_ids=["b"])
        self.assertEqual(plan.sample_ids, ("b",))
