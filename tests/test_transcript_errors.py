"""Check transcript_errors and transcript_errors_in_note with a scripted judge."""

import json
import tempfile
import unittest
from pathlib import Path

from scribe_eval.artifacts import Note, Segment, Transcript
from scribe_eval.judge import Judge, JudgeConfig, check_answer
from scribe_eval.metrics import METRICS
from scribe_eval.metrics.alignment import LinePair, pair_lines
from scribe_eval.metrics.transcript_errors import find_errors, mark_changes
from scribe_eval.telemetry import SampleTelemetry
from scribe_eval.types import Prediction, Sample

SAID = (
    "Um, any allergies?",
    "No, I take lisinopril.",
    "How often?",
    "Two tablets a day.",
)
WRITTEN = "Any allergies? I take loratadine. How often? Ten tablets a day."


def error(line: int, said: str, written: str, kind: str, severity: int) -> dict:
    """Write an error as the judge answers it."""
    return {
        "line": line,
        "said": said,
        "written": written,
        "type": kind,
        "why": "because",
        "severity": severity,
    }


DRUG = error(1, "lisinopril", "loratadine", "medication", 2)
DOSE = error(3, "Two", "Ten", "number_or_dose", 2)
DENIAL = error(1, "No", "", "negation", 1)
NOTHING = error(0, "Um", "", "other", 0)


class ScriptedJudge:
    """Give fixed answers, and keep the prompts."""

    def __init__(self, errors: list[dict], outcomes: list[str] | None = None):
        """Keep the errors to report, and the outcome of each in the note."""
        self.errors = errors
        self.outcomes = outcomes or []
        self.prompts = []

    def ask(self, prompt: str, schema: dict) -> dict:
        """List the errors on the lines asked about, or trace them to the note."""
        self.prompts.append(prompt)
        if "errors" not in schema["properties"]:
            answer = {
                name: {"explanation": "", "outcome": outcome}
                for name, outcome in zip(schema["required"], self.outcomes, strict=True)
            }
        else:
            item = schema["properties"]["errors"]["items"]
            lines = item["properties"]["line"]["enum"]
            answer = {"errors": [e for e in self.errors if e["line"] in lines]}
        check_answer(answer, schema)
        return answer


def score(name: str, judge: ScriptedJudge, *, said=SAID, written=WRITTEN, **settings):
    """Score a transcript and a note against what was said."""
    prediction = Prediction(
        "d",
        "s",
        "clean",
        0,
        "audio",
        "success",
        None,
        {"transcript": Transcript.from_text(written), "note": Note("the note")},
        SampleTelemetry(wall_seconds=1.0),
        "x",
        "t",
    )
    segments = tuple(Segment(text) for text in said)
    sample = Sample("s", "all", "en", {"transcript": Transcript(segments)})
    metric = METRICS[name].with_judge(judge).with_settings(settings)
    return metric, metric.score(prediction, sample)


class AlignmentTests(unittest.TestCase):
    def test_each_line_gets_its_words_as_written(self):
        written = [pair.written for pair in pair_lines(SAID, WRITTEN)]
        self.assertEqual(
            written,
            [
                "Any allergies?",
                "I take loratadine.",
                "How often?",
                "Ten tablets a day.",
            ],
        )

    def test_words_nobody_said_join_the_line_before(self):
        pairs = pair_lines(["Any pain?", "No."], "Any pain? No. Thanks for watching")
        self.assertEqual(pairs[1].written, "No. Thanks for watching")

    def test_a_lost_line_is_kept_empty(self):
        pairs = pair_lines(["Any pain?", "No."], "Any pain?")
        self.assertEqual(pairs[1], LinePair(1, "No.", ""))

    def test_a_line_without_words_is_skipped_and_the_rest_keep_their_number(self):
        pairs = pair_lines(["Any pain?", "...", "No."], "Any pain? No.")
        self.assertEqual([pair.index for pair in pairs], [0, 2])

    def test_changes_are_tagged_and_punctuation_is_not_one(self):
        pair = LinePair(0, "No, I take lisinopril daily.", "I take, loratadine daily")
        self.assertEqual(
            mark_changes(pair),
            "[-No,-] I take [-lisinopril-] {+loratadine+} daily.",
        )


class FindErrorsTests(unittest.TestCase):
    def test_asks_in_parts_with_the_lines_before(self):
        judge = ScriptedJudge([DOSE])
        pairs = pair_lines(SAID, WRITTEN)
        errors = find_errors(judge, pairs, "en", lines_per_question=2, context_lines=1)
        self.assertEqual([found.said for found in errors], ["Two"])
        self.assertEqual(len(judge.prompts), 2)
        context, lines = judge.prompts[1].split("for context only:\n")[1].split("\n\n")
        self.assertEqual(context, "No, I take lisinopril.")
        self.assertIn("2: How often?\n3: [-Two-] {+Ten+} tablets a day.", lines)

    def test_a_part_wer_sees_as_equal_is_not_asked(self):
        judge = ScriptedJudge([])
        pairs = pair_lines(["Um, two tablets."], "2 tablets")
        self.assertEqual(find_errors(judge, pairs, "en"), [])
        self.assertEqual(judge.prompts, [])

    def test_braces_in_a_transcript_are_only_text(self):
        judge = ScriptedJudge([])
        find_errors(judge, [LinePair(0, "a {b} c", "a {d} c")], "en")
        self.assertIn("{b}", judge.prompts[0])


class TranscriptErrorsTests(unittest.TestCase):
    def test_counts_serious_errors_by_type(self):
        judge = ScriptedJudge([DRUG, DOSE, DENIAL, NOTHING])
        metric, result = score("transcript_errors", judge)
        self.assertEqual(result.value, 2)
        self.assertEqual(result.details["errors"], 3)
        self.assertEqual(result.details["serious_medication"], 1)
        self.assertEqual(result.details["serious_negation"], 0)
        self.assertEqual([e["line"] for e in result.details["found"]], [1, 1, 3])
        words = result.details["reference_words"]
        totals = metric.aggregate([result, result])
        self.assertEqual(totals["serious_per_consultation"], 2)
        self.assertAlmostEqual(totals["serious_per_1000_words"], 2000 / words)
        self.assertAlmostEqual(
            totals["serious_number_or_dose_per_1000_words"], 1000 / words
        )

    def test_scores_are_json(self):
        _, result = score("transcript_errors", ScriptedJudge([DRUG]))
        self.assertIn("lisinopril", json.dumps(result.details))

    def test_a_perfect_transcript_scores_zero_without_asking(self):
        judge = ScriptedJudge([DRUG])
        _, result = score("transcript_errors", judge, written=" ".join(SAID))
        self.assertEqual(result.value, 0)
        self.assertEqual(judge.prompts, [])

    def test_an_empty_reference_has_no_score(self):
        _, result = score("transcript_errors", ScriptedJudge([]), said=("",))
        self.assertIsNone(result)

    def test_settings_are_checked(self):
        with self.assertRaises(ValueError):
            score("transcript_errors", ScriptedJudge([]), lines_per_question=0)
        with self.assertRaises(ValueError):
            score("transcript_errors", ScriptedJudge([]), unknown=1)

    def test_only_english_is_marked_as_checked(self):
        metric = METRICS["transcript_errors"]
        self.assertTrue(metric.describe("en")["checked_in_this_language"])
        self.assertFalse(metric.describe("es")["checked_in_this_language"])


class InNoteTests(unittest.TestCase):
    def test_counts_what_the_note_did_with_each_error(self):
        judge = ScriptedJudge(
            [DENIAL, DRUG, DOSE], outcomes=["absent", "repeated", "corrected"]
        )
        metric, result = score("transcript_errors_in_note", judge)
        self.assertEqual(result.value, 1)
        self.assertEqual(result.details["serious_absent"], 0)
        self.assertEqual(result.details["traced"][1]["outcome"], "repeated")
        self.assertIn("the note", judge.prompts[-1])
        totals = metric.aggregate([result])
        self.assertAlmostEqual(totals["repeated_share"], 1 / 3)
        self.assertAlmostEqual(totals["serious_repeated_share"], 1 / 2)

    def test_no_errors_scores_zero_and_reports_no_share(self):
        judge = ScriptedJudge([])
        metric, result = score("transcript_errors_in_note", judge)
        self.assertEqual(result.value, 0)
        self.assertEqual(len(judge.prompts), 1)
        self.assertNotIn("repeated_share", metric.aggregate([result]))


class AnswerTests(unittest.TestCase):
    SCHEMA = {
        "type": "object",
        "properties": {
            "errors": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {"severity": {"type": "integer", "enum": [0, 1]}},
                    "required": ["severity"],
                },
            }
        },
        "required": ["errors"],
    }

    def test_accepts_a_valid_answer(self):
        check_answer({"errors": [{"severity": 1}]}, self.SCHEMA)

    def test_rejects_what_breaks_the_schema(self):
        for answer in (
            [],
            {},
            {"errors": "none"},
            {"errors": [{}]},
            {"errors": [{"severity": 3}]},
            {"errors": [{"severity": "1"}]},
            {"errors": [{"severity": True}]},
        ):
            with self.subTest(answer=answer), self.assertRaises(ValueError):
                check_answer(answer, self.SCHEMA)

    def test_a_bad_answer_is_not_cached(self):
        class FlakyJudge(Judge):
            """Answer badly, then well."""

            answers = [{}, {"errors": []}]

            def _request(self, prompt: str, schema: dict) -> dict:
                """Give the next answer instead of reaching a server."""
                return self.answers.pop(0)

        with tempfile.TemporaryDirectory() as directory:
            config = JudgeConfig("http://localhost/v1", "m")
            judge = FlakyJudge(config, Path(directory) / "cache.jsonl")
            with self.assertRaises(ValueError):
                judge.ask("q", self.SCHEMA)
            self.assertEqual(judge.ask("q", self.SCHEMA), {"errors": []})


if __name__ == "__main__":
    unittest.main()
