"""Check the note review artifact and the metrics that read it."""

import json
import tempfile
import unittest
from pathlib import Path

from scribe_eval.artifacts import Note, NoteReview, load_artifact, save_artifact

REVIEW = NoteReview("check", ("Allergic to penicillin.", "Smokes."), ("Smokes.",), "d")


class NoteReviewArtifactTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.path = Path(temporary.name) / "note.json"

    def test_a_review_survives_saving_and_loading(self):
        reviews = (None, REVIEW, NoteReview("revise", draft="d", error="stopped"))
        for review in reviews:
            with self.subTest(review=review):
                save_artifact(Note("n", review), self.path)
                self.assertEqual(load_artifact(self.path), Note("n", review))

    def test_notes_saved_before_reviews_still_load(self):
        self.path.write_text(json.dumps({"kind": "note", "text": "n"}))
        self.assertEqual(load_artifact(self.path), Note("n"))
