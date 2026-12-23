"""Check the note review artifact and the metrics that read it."""

import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from scribe_eval import run_experiment
from scribe_eval.artifacts import (
    DiarizedTranscript,
    Fact,
    Facts,
    Note,
    NoteReview,
    Segment,
    load_artifact,
    save_artifact,
)
from scribe_eval.datasets.prepared import write_dataset, write_sample
from scribe_eval.judge import Judge, JudgeConfig
from scribe_eval.metrics import GROUPS, METRICS, needs_judge
from scribe_eval.telemetry import SampleTelemetry
from scribe_eval.types import Prediction, Sample

from .helpers import EXPERIMENT, FakePipeline, write_tiny_dataset

ALLERGY = "Allergic to penicillin."
SMOKES = "Smokes ten a day."
SISTER = "Lives with his sister."
COUGH = "Cough for two weeks."
LISTED = (ALLERGY, SMOKES, SISTER, COUGH)
DRAFT = "The draft."
# Reports two of four listed facts.
REVIEW = NoteReview("check", LISTED, (SMOKES, SISTER), DRAFT)

FACTS = Facts(
    (Fact("a", ALLERGY, "critical"), Fact("b", "Diarrhoea for four days.")),
    "en",
    "test",
    "1",
    "CC-BY-4.0",
)
TRANSCRIPT = DiarizedTranscript(
    (Segment("Any allergies?", "Doctor"), Segment("Penicillin.", "Patient"))
)


class ScriptedJudge:
    """Label facts by text, "full" by default, and support all but `invented`."""

    def __init__(self, labels: dict[str, str] | None = None, invented: str = ""):
        """Keep the scripted answers and record every prompt."""
        self.labels = labels or {}
        self.invented = invented
        self.prompts: list[str] = []

    def ask(self, prompt: str, schema: dict) -> dict:
        """Answer a batch of facts, or the support of one, told apart by schema."""
        self.prompts.append(prompt)
        if "supported" in schema["properties"]:
            invented = bool(self.invented) and self.invented in prompt
            return {"explanation": "", "supported": "NO" if invented else "YES"}
        texts = dict(
            line.split(": ", 1) for line in prompt.splitlines() if ": " in line
        )
        keys = [key for key in schema["required"] if key != "quotes"]
        return {**{k: self.labels.get(texts[k], "full") for k in keys}, "quotes": {}}


def score(metric: str, review: NoteReview | None, judge: ScriptedJudge | None = None):
    """Score a note that carries a review."""
    prediction = Prediction(
        "d",
        "s",
        "clean",
        0,
        "audio",
        "success",
        None,
        {"note": Note("The final note.", review)},
        SampleTelemetry(wall_seconds=1.0),
        "x",
        "t",
    )
    artifacts = {"facts": FACTS, "diarized_transcript": TRANSCRIPT}
    configured = METRICS[metric]
    if needs_judge(configured):
        configured = configured.with_judge(judge or ScriptedJudge())
    return configured.score(prediction, Sample("s", "all", "en", artifacts))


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


class CountTests(unittest.TestCase):
    def test_counts_come_from_the_review(self):
        self.assertEqual(score("listed_facts", REVIEW).value, 4)
        reported = score("reported_missing", REVIEW)
        self.assertEqual((reported.value, reported.details["listed"]), (2, 4))
        self.assertEqual(score("review_failed", REVIEW).value, 0)

    def test_an_empty_list_counts_only_if_the_review_finished(self):
        silent = NoteReview("check", draft=DRAFT)
        self.assertEqual(score("listed_facts", silent).value, 0)
        self.assertEqual(score("reported_missing", silent).value, 0)

        failed = replace(silent, error="stopped")
        self.assertIsNone(score("listed_facts", failed))
        self.assertIsNone(score("reported_missing", failed))
        self.assertEqual(score("review_failed", failed).value, 1)

    def test_a_check_that_broke_is_not_read_as_nothing_missing(self):
        broken = NoteReview("check", LISTED, (), DRAFT, "stopped")
        self.assertEqual(score("listed_facts", broken).value, 4)
        for metric in (
            "reported_missing",
            "missing_fact_precision",
            "missing_fact_recall",
        ):
            self.assertIsNone(score(metric, broken))

    def test_a_correction_that_broke_keeps_its_warnings(self):
        broken = replace(REVIEW, error="stopped")
        self.assertEqual(score("reported_missing", broken).value, 2)
        self.assertIsNotNone(score("missing_fact_precision", broken))

    def test_methods_without_a_check_report_nothing(self):
        first = NoteReview("facts_first", LISTED)
        self.assertEqual(score("listed_facts", first).value, 4)
        for metric in ("reported_missing", "missing_fact_precision"):
            self.assertIsNone(score(metric, first))
        revised = NoteReview("revise", draft=DRAFT)
        for metric in ("listed_facts", "reported_missing", "listed_fact_coverage"):
            self.assertIsNone(score(metric, revised))

    def test_counts_are_averaged_and_pooled(self):
        short = NoteReview("check", (ALLERGY,), (), DRAFT)
        listed = [score("listed_facts", review) for review in (REVIEW, short)]
        self.assertEqual(
            METRICS["listed_facts"].aggregate(listed), {"mean": 2.5, "total": 5}
        )
        reported = [score("reported_missing", review) for review in (REVIEW, short)]
        self.assertEqual(
            METRICS["reported_missing"].aggregate(reported),
            {"mean": 1, "total": 2, "share_of_listed": 0.4},
        )
        failed = replace(short, error="stopped")
        failures = [score("review_failed", review) for review in (REVIEW, failed)]
        self.assertEqual(
            METRICS["review_failed"].aggregate(failures), {"mean": 0.5, "total": 1}
        )


class ListedFactTests(unittest.TestCase):
    def test_coverage_reads_the_list_and_not_the_note(self):
        judge = ScriptedJudge({"Diarrhoea for four days.": "absent"})
        result = score("listed_fact_coverage", REVIEW, judge)
        self.assertEqual(result.value, 0.5)
        self.assertEqual(result.details["critical_stated"], 1)
        self.assertIn(f"- {ALLERGY}\n- {SMOKES}", judge.prompts[0])
        self.assertNotIn("The final note.", judge.prompts[0])

    def test_an_empty_list_covers_nothing_without_asking(self):
        judge = ScriptedJudge()
        result = score("listed_fact_coverage", NoteReview("facts_first"), judge)
        self.assertEqual((result.value, result.details["absent"]), (0, 2))
        self.assertEqual(judge.prompts, [])

    def test_grounding_checks_each_listed_fact_against_the_transcript(self):
        judge = ScriptedJudge(invented=SISTER)
        result = score("listed_fact_grounding", REVIEW, judge)
        self.assertEqual(result.value, 0.75)
        self.assertEqual(result.details["unsupported_facts"], [SISTER])
        self.assertEqual(len(judge.prompts), 4)
        self.assertIn("Patient: Penicillin.", judge.prompts[0])
        self.assertEqual(
            METRICS["listed_fact_grounding"].aggregate([result]),
            {"mean": 0.75, "pooled": 0.75},
        )

    def test_grounding_of_an_empty_list_has_no_score(self):
        self.assertIsNone(score("listed_fact_grounding", NoteReview("facts_first")))


class DraftTests(unittest.TestCase):
    def test_coverage_reads_the_draft(self):
        judge = ScriptedJudge({ALLERGY: "partial"})
        self.assertEqual(score("draft_fact_coverage", REVIEW, judge).value, 0.5)
        self.assertIn(DRAFT, judge.prompts[0])
        self.assertNotIn("The final note.", judge.prompts[0])

    def test_no_draft_means_no_score(self):
        first = NoteReview("facts_first", LISTED)
        self.assertIsNone(score("draft_fact_coverage", first))


class MissingFactTests(unittest.TestCase):
    # The draft lacks three listed facts. Two are reported, one of them wrongly.
    LABELS = {ALLERGY: "absent", SMOKES: "partial", COUGH: "absent"}

    def test_warnings_are_compared_with_the_draft(self):
        judge = ScriptedJudge(self.LABELS)
        result = score("missing_fact_precision", REVIEW, judge)
        details = result.details
        self.assertEqual(result.value, 0.5)
        self.assertAlmostEqual(details["recall"], 1 / 3)
        self.assertEqual(details["wrong_warnings"], [SISTER])
        self.assertEqual(details["unreported_facts"], [ALLERGY, COUGH])
        # The only right warning is about a partly stated fact.
        self.assertEqual((details["confirmed"], details["confirmed_absent"]), (1, 0))
        self.assertEqual((details["missing"], details["absent"]), (3, 2))
        self.assertEqual(len(judge.prompts), 1)
        self.assertIn(DRAFT, judge.prompts[0])

    def test_precision_and_recall_ask_the_same_questions(self):
        judge = ScriptedJudge(self.LABELS)
        precision = score("missing_fact_precision", REVIEW, judge)
        recall = score("missing_fact_recall", REVIEW, judge)
        self.assertEqual(judge.prompts[0], judge.prompts[1])
        self.assertEqual(precision.details, recall.details)
        self.assertAlmostEqual(recall.value, 1 / 3)

    def test_silence_has_no_precision_but_its_recall_is_kept(self):
        silent = replace(REVIEW, missing=())
        judge = ScriptedJudge(self.LABELS)
        self.assertIsNone(score("missing_fact_precision", silent, judge))
        recall = score("missing_fact_recall", silent, judge)
        self.assertEqual(recall.value, 0)
        self.assertEqual(recall.details["missing"], 3)

    def test_a_complete_draft_has_no_recall_and_every_warning_is_wrong(self):
        self.assertIsNone(score("missing_fact_recall", REVIEW))
        precision = score("missing_fact_precision", REVIEW)
        self.assertEqual(precision.value, 0)
        self.assertNotIn("recall", precision.details)

    def test_repeated_facts_count_once(self):
        repeated = replace(REVIEW, facts=LISTED * 2, missing=(SMOKES, SMOKES))
        result = score("missing_fact_precision", repeated, ScriptedJudge(self.LABELS))
        self.assertEqual((result.value, result.details["listed"]), (1, 4))

    def test_aggregates_pool_facts_and_tell_partial_from_absent(self):
        # One note with one right warning in two, one with a single right warning.
        single = NoteReview("check", (COUGH,), (COUGH,), DRAFT)
        for metric, expected in (
            (
                "missing_fact_precision",
                {
                    "mean": 0.75,
                    "pooled": 2 / 3,
                    "pooled_absent_only": 1 / 3,
                    "reported": 3,
                },
            ),
            (
                "missing_fact_recall",
                {
                    "mean": 2 / 3,
                    "pooled": 2 / 4,
                    "pooled_absent_only": 1 / 3,
                    "missing": 4,
                },
            ),
        ):
            scores = [
                score(metric, review, ScriptedJudge(self.LABELS))
                for review in (REVIEW, single)
            ]
            found = METRICS[metric].aggregate(scores)
            self.assertEqual(set(found), set(expected))
            for key, value in expected.items():
                self.assertAlmostEqual(found[key], value, msg=f"{metric} {key}")

    def test_absent_only_is_left_out_without_absent_facts(self):
        judge = ScriptedJudge({SMOKES: "partial"})
        recall = score("missing_fact_recall", REVIEW, judge)
        aggregates = METRICS["missing_fact_recall"].aggregate([recall])
        self.assertEqual(aggregates, {"mean": 1, "pooled": 1, "missing": 1})


class ReviewingPipeline(FakePipeline):
    """A fake pipeline whose notes carry a review."""

    def run(self, source, output_directory):
        """Attach the review to the fake note."""
        result = super().run(source, output_directory)
        note = Note(result.artifacts["note"].text, REVIEW)
        return replace(result, artifacts={**result.artifacts, "note": note})


class CountingJudge(Judge):
    """The real judge and its cache, with a scripted model behind it."""

    def __init__(self, cache_path: Path):
        """Label the reported facts absent."""
        config = JudgeConfig("http://127.0.0.1:1/v1", "fake", context_tokens=8192)
        super().__init__(config, cache_path)
        self.model = ScriptedJudge({SMOKES: "absent", SISTER: "absent"})

    def _request(self, prompt: str, schema: dict) -> dict:
        """Ask the script instead of a server."""
        return self.model.ask(prompt, schema)


class NoteReviewRunTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def run_group(self, pipeline, metrics: str, judge=None) -> dict:
        """Run one sample with facts and return its aggregated metrics."""
        dataset = self.root / "data" / "tiny"
        write_tiny_dataset(dataset, ["a"])
        write_sample(dataset, "a", [FACTS], {"audio_seconds": 1.0})
        write_dataset(
            dataset, name="tiny", version="1", language="en", license="t", source="t"
        )
        experiment = self.root / "experiment.toml"
        experiment.write_text(EXPERIMENT.replace('"resources"', metrics))
        _, results = run_experiment(
            experiment,
            data_directory=self.root / "data",
            run_directory=self.root / "run",
            pipeline=pipeline,
            judge=judge,
        )
        return results["datasets"]["tiny"]["metrics"]

    def test_a_review_is_scored_through_a_whole_run(self):
        judge = CountingJudge(self.root / "cache.jsonl")
        found = self.run_group(ReviewingPipeline(), '"note_review"', judge)
        for metric in GROUPS["note_review"]:
            self.assertEqual(found[metric.name]["n"], 1, metric.name)
        self.assertEqual(found["missing_fact_precision"]["pooled"], 1)
        self.assertEqual(found["missing_fact_recall"]["pooled"], 1)
        # One for the list, one for the draft, one for the warnings, and four for
        # grounding: recall reuses the answers of precision.
        self.assertEqual(len(judge.model.prompts), 7)

    def test_a_workflow_without_a_review_gets_no_scores(self):
        judge = ScriptedJudge()
        found = self.run_group(FakePipeline(), '"note_review"', judge)
        self.assertIn("note_words", found)
        self.assertFalse({m.name for m in GROUPS["note_review"]} & set(found))
        self.assertEqual(judge.prompts, [])

    def test_counts_need_no_judge(self):
        names = '"listed_facts", "reported_missing", "review_failed"'
        found = self.run_group(ReviewingPipeline(), names)
        self.assertEqual(found["listed_facts"]["total"], 4)
        self.assertEqual(found["reported_missing"]["total"], 2)
        self.assertEqual(found["review_failed"]["total"], 0)
