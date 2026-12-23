"""Check the facts artifact, OmissionBench's sheets, and fact coverage."""

import hashlib
import tempfile
import unittest
from pathlib import Path

from scribe_eval import run_experiment
from scribe_eval.artifacts import (
    DiarizedTranscript,
    Fact,
    Facts,
    Note,
    Segment,
    Transcript,
    load_artifact,
    save_artifact,
)
from scribe_eval.datasets.omissionbench import SHEETS, facts_from_sheet, load_facts
from scribe_eval.datasets.prepared import PreparedDataset, write_dataset, write_sample
from scribe_eval.metrics import METRICS, configure_metrics
from scribe_eval.metrics import facts as facts_module
from scribe_eval.storage import read_jsonl
from scribe_eval.telemetry import SampleTelemetry
from scribe_eval.types import Prediction, Sample

from .helpers import EXPERIMENT, FakePipeline, write_tiny_dataset

FACTS = Facts(
    (
        Fact("a", "Allergic to penicillin.", "critical"),
        Fact("b", "Diarrhoea for four days.", "supporting"),
        Fact("c", "Lives with his sister.", None),
        Fact("d", "Non-smoker.", "peripheral"),
        Fact("x", "Patient is a smoker.", None, must_say=False),
    ),
    "en",
    "test",
    "1",
    "CC-BY-4.0",
)


class ScriptedJudge:
    """Answer from fixed labels by fact text, "full" by default, recording prompts.

    `labels` maps a fact's text to "partial" or "absent"; `quotes` maps a fact's
    text to the quote given with a partial label.
    """

    def __init__(
        self, labels: dict[str, str] | None = None, quotes: dict[str, str] | None = None
    ):
        """Keep the scripted answers."""
        self.labels = labels or {}
        self.quotes = quotes or {}
        self.prompts: list[str] = []

    def ask(self, prompt: str, schema: dict) -> dict:
        """Answer every fact the prompt lists, keyed as the schema asks."""
        self.prompts.append(prompt)
        texts = _listed_facts(prompt)
        keys = [key for key in schema["required"] if key != "quotes"]
        answer = {key: self.labels.get(texts[key], "full") for key in keys}
        answer["quotes"] = {
            key: self.quotes[texts[key]] for key in keys if texts[key] in self.quotes
        }
        return answer


def _listed_facts(prompt: str) -> dict[str, str]:
    """Read the `fN: text` lines a prompt lists."""
    listed = {}
    for line in prompt.splitlines():
        key, _, text = line.partition(": ")
        if key.startswith("f") and key[1:].isdigit():
            listed[key] = text
    return listed


class FixedJudge:
    """Return one fixed answer, or raise, whatever the question."""

    def __init__(self, answer: dict | Exception):
        """Keep the answer."""
        self.answer = answer

    def ask(self, prompt: str, schema: dict) -> dict:
        """Return the fixed answer, or raise it."""
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer


def prediction(**artifacts) -> Prediction:
    """Wrap what a pipeline produced."""
    return Prediction(
        "d",
        "s",
        "clean",
        0,
        "audio",
        "success",
        None,
        artifacts,
        SampleTelemetry(wall_seconds=1.0),
        "x",
        "t",
    )


def sample(facts: Facts | None = FACTS) -> Sample:
    """A sample with the given facts."""
    artifacts = {"note": Note("reference")}
    if facts is not None:
        artifacts["facts"] = facts
    return Sample("s", "all", "en", artifacts)


def score(judge, text: str = "the note", metric: str = "fact_coverage", **settings):
    """Score a note, or a transcript, with a judge."""
    configured = METRICS[metric].with_judge(judge)
    if settings:
        configured = configured.with_settings(settings)
    if metric == "fact_coverage":
        return configured.score(prediction(note=Note(text)), sample())
    produced = prediction(transcript=Transcript.from_text(text))
    return configured.score(produced, sample())


class FactsArtifactTests(unittest.TestCase):
    def test_round_trip_through_a_prepared_dataset(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "tiny"
            write_sample(root, "s1", [Note("n"), FACTS], {})
            write_sample(root, "s2", [Note("n")], {})
            write_dataset(
                root, name="tiny", version="1", language="es", license="t", source="t"
            )
            dataset = PreparedDataset(root)
            self.assertIn("facts", dataset.provides)
            self.assertEqual(dataset.sample("s1").artifact("facts"), FACTS)
            self.assertNotIn("facts", dataset.sample("s2").artifacts)

    def test_unknown_severity_or_repeated_ids_fail_to_load(self):
        for facts in (
            (Fact("a", "t", "severe"),),
            (Fact("a", "t"), Fact("a", "u")),
        ):
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "facts.json"
                save_artifact(Facts(facts, "en", "s", "1", "l"), path)
                with self.assertRaises(ValueError):
                    load_artifact(path)


SHEET = {
    "id": "day1_consultation01",
    "fact_sheet": {
        "must_contain": [
            {"fact": "F0", "evidence": "e0", "load_bearing": "high", "scope": "core"},
            {"fact": "F1", "evidence": "e1", "load_bearing": "medium", "scope": "core"},
            {
                "fact": "F2",
                "evidence": "e2",
                "load_bearing": "medium",
                "scope": "contextual",
            },
        ],
        "salience_traps": [
            {
                "trap": "T0",
                "correct_handling": "Record H0.",
                "mode": "omission",
                "importance": "critical",
                "pair_eligible": True,
            },
            {
                "trap": "T1",
                "correct_handling": "Record H1.",
                "mode": "negation",
                "importance": "critical",
                "pair_eligible": True,
            },
            {
                "trap": "T2",
                "correct_handling": "Omit H2.",
                "mode": "omission",
                "importance": "peripheral",
                "pair_eligible": False,
            },
            {
                "trap": "T3",
                "correct_handling": "Record H3.",
                "mode": "omission",
                "importance": "critical",
                "pair_eligible": True,
            },
        ],
        "must_not_contain": [{"assertion": "N0", "why_wrong": "W0"}],
    },
}


class OmissionBenchTests(unittest.TestCase):
    def test_sheet_items_become_facts_with_the_benchmark_severity(self):
        grades = {
            "day1_consultation01|mc|1": "critical",
            "day1_consultation01|trap|3": "supporting",
        }
        facts = facts_from_sheet(SHEET, grades, source="s").facts
        found = {fact.id: (fact.text, fact.severity, fact.must_say) for fact in facts}
        self.assertEqual(
            found,
            {
                "mc-0": ("F0", None, True),
                "mc-1": ("F1", "critical", True),
                "mc-2": ("F2", None, True),
                "trap-0": ("T0 (correct handling: Record H0.)", "critical", True),
                "trap-3": ("T3 (correct handling: Record H3.)", "supporting", True),
                "not-0": ("N0", None, False),
            },
        )

    def test_files_other_than_the_pinned_ones_fail(self):
        with tempfile.TemporaryDirectory() as directory:
            cache = Path(directory)
            self.assertEqual(load_facts("primock", cache, download=False), {})
            for name in (SHEETS["primock"], "pairs/factorial_severity.json"):
                (cache / name).parent.mkdir(parents=True, exist_ok=True)
                (cache / name).write_text('{"records": [], "facts": {}}')
            with self.assertRaisesRegex(ValueError, "doesn't match"):
                load_facts("primock", cache, download=False)

    def test_where_each_grade_came_from_is_kept(self):
        grades = {"day1_consultation01|trap|3": "supporting"}
        facts = {f.id: f for f in facts_from_sheet(SHEET, grades, source="s").facts}
        self.assertEqual(
            facts["trap-0"].attributes["severity_source"], "trap importance"
        )
        self.assertEqual(
            facts["trap-3"].attributes["severity_source"], "rubric consensus"
        )
        self.assertEqual(facts["trap-3"].attributes["importance"], "critical")
        self.assertNotIn("severity_source", facts["mc-0"].attributes)
        self.assertEqual(facts["mc-0"].evidence, "e0")


class FactCoverageTests(unittest.TestCase):
    def test_outcomes_are_counted_by_severity_and_partial_is_never_stated(self):
        judge = ScriptedJudge(
            {
                "Allergic to penicillin.": "partial",
                "Lives with his sister.": "absent",
            },
            {"Allergic to penicillin.": "the NOTE"},
        )
        result = score(judge)
        details = result.details
        self.assertEqual(result.value, 0.5)
        self.assertEqual(
            (details["stated"], details["partial"], details["absent"]), (2, 1, 1)
        )
        self.assertEqual(
            (details["critical_facts"], details["critical_stated"]), (1, 0)
        )
        self.assertEqual(
            (details["ungraded_facts"], details["ungraded_stated"]), (1, 0)
        )
        self.assertEqual(details["not_stated_ungraded"], 1.0)
        self.assertEqual(
            details["missing_graded_critical"],
            ["a: Allergic to penicillin. | quote: 'the NOTE'"],
        )
        self.assertEqual(details["absent_facts"], ["c: Lives with his sister."])
        self.assertEqual(len(details["partial_facts"]), 1)

    def test_a_partial_quote_the_text_lacks_is_marked(self):
        judge = ScriptedJudge(
            {"Non-smoker.": "partial"}, {"Non-smoker.": "never smoked, he said"}
        )
        partial = score(judge).details["partial_facts"]
        self.assertEqual(
            partial,
            ["d: Non-smoker. | quote not found in the text: 'never smoked, he said'"],
        )

    def test_wrong_claims_are_not_checked_and_severity_is_never_shown(self):
        judge = ScriptedJudge()
        score(judge)
        self.assertNotIn("Patient is a smoker.", "".join(judge.prompts))
        self.assertNotIn("critical", judge.prompts[0].split("REFERENCE FACTS")[1])

    def test_every_batch_counts(self):
        judge = ScriptedJudge(
            {"Allergic to penicillin.": "absent", "Non-smoker.": "absent"}
        )
        details = score(judge, facts_per_call=3).details
        self.assertEqual(len(judge.prompts), 2)
        self.assertEqual(list(_listed_facts(judge.prompts[1])), ["f1"])
        self.assertEqual(
            details["absent_facts"],
            ["a: Allergic to penicillin.", "d: Non-smoker."],
        )

    def test_labels_are_read_by_key_not_by_position(self):
        facts = tuple(Fact(f"m{n}", f"Fact number {n}.") for n in range(12))
        labels = {f"Fact number {n}.": "absent" for n in (1, 9, 10)}
        metric = METRICS["fact_coverage"].with_judge(ScriptedJudge(labels))
        many = Facts(facts, "en", "t", "1", "l")
        result = metric.score(prediction(note=Note("n")), sample(many))
        absent = [name.split(":")[0] for name in result.details["absent_facts"]]
        self.assertEqual(absent, ["m1", "m9", "m10"])

    def test_invalid_or_failed_answers_fail_instead_of_counting(self):
        full = {f"f{n}": "full" for n in range(1, 5)}
        answers = (
            {"f1": "full", "quotes": {}},
            {**full, "f3": "maybe", "quotes": {}},
            {**full, "f2": None, "quotes": {}},
            ValueError("The judge gave no valid answer"),
        )
        for answer in answers:
            with self.subTest(answer=answer), self.assertRaises(ValueError):
                score(FixedJudge(answer))

    def test_a_failure_in_a_later_batch_fails_the_sample(self):
        class FailsSecondCall(ScriptedJudge):
            def ask(self, prompt, schema):
                """Answer once, then fail."""
                if self.prompts:
                    raise ValueError("The judge gave no valid answer")
                return super().ask(prompt, schema)

        with self.assertRaises(ValueError):
            score(FailsSecondCall(), facts_per_call=3)

    def test_samples_without_facts_get_no_score(self):
        metric = METRICS["fact_coverage"].with_judge(ScriptedJudge())
        self.assertIsNone(metric.score(prediction(note=Note("n")), sample(None)))

    def test_transcripts_keep_speakers_and_come_first(self):
        judge = ScriptedJudge({"Non-smoker.": "absent"})
        diarized = DiarizedTranscript(
            (Segment("Any allergies?", "doctor"), Segment("Penicillin.", "patient"))
        )
        metric = METRICS["transcript_fact_coverage"].with_judge(judge)
        result = metric.score(prediction(diarized_transcript=diarized), sample())
        self.assertEqual(result.value, 0.75)
        prefix = (
            "TRANSCRIPT UNDER REVIEW:\ndoctor: Any allergies?\npatient: Penicillin."
        )
        self.assertTrue(judge.prompts[0].startswith(prefix))

    def test_text_that_looks_like_a_template_field_stays_text(self):
        judge = ScriptedJudge()
        score(judge, "Note with {facts_block} and {note} in it.")
        self.assertIn("Note with {facts_block} and {note} in it.", judge.prompts[0])

    def test_aggregate_counts_only_samples_with_a_graded_critical_fact(self):
        metric = METRICS["fact_coverage"]
        no_critical = Facts((Fact("z", "Lives alone."),), "en", "t", "1", "l")
        quiet = metric.with_judge(ScriptedJudge({"Lives alone.": "absent"}))
        scores = [
            score(ScriptedJudge({"Allergic to penicillin.": "partial"})),
            score(ScriptedJudge()),
            score(ScriptedJudge({"Lives with his sister.": "absent"})),
            quiet.score(prediction(note=Note("n")), sample(no_critical)),
        ]
        result = metric.aggregate(scores)
        self.assertAlmostEqual(result["mean"], (0.75 + 1 + 0.75 + 0) / 4)
        self.assertAlmostEqual(result["stated"], 10 / 13)
        self.assertAlmostEqual(result["partial"], 1 / 13)
        self.assertAlmostEqual(result["critical_stated"], 2 / 3)
        self.assertAlmostEqual(result["ungraded_stated"], 2 / 4)
        self.assertAlmostEqual(result["missing_graded_critical"], 1 / 3)

    def test_settings_are_checked(self):
        with self.assertRaises(ValueError):
            configure_metrics({"fact_coverage": {"facts_per_call": 0}}, judge=None)
        with self.assertRaises(ValueError):
            configure_metrics({"fact_coverage": {"batch": 3}}, judge=None)

    def test_note_instructions_are_omissionbench_verbatim(self):
        # SHA-256 of pipeline_check_tri.txt in composo-ai/omission-bench at bd64b4e,
        # up to "Answer with one entry"; the whole file's is 47406081...
        published = "62e3948448350d9fef6cae652e107e942e09f9890a9b9ee4f4f6eca7bd0ad8e7"
        folder = Path(facts_module.__file__).parent / "assets" / "omissionbench"
        text = (folder / "note_check.txt").read_text(encoding="utf-8")
        head = text.partition("Answer with one entry per fact ID")[0]
        self.assertEqual(hashlib.sha256(head.encode()).hexdigest(), published)


class FactCoverageRunTests(unittest.TestCase):
    def test_a_whole_run_scores_notes_and_transcripts_and_reports_the_names(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_tiny_dataset(root / "data" / "tiny", ["a", "b"])
            write_sample(root / "data" / "tiny", "a", [FACTS], {"audio_seconds": 1.0})
            write_dataset(
                root / "data" / "tiny",
                name="tiny",
                version="1",
                language="en",
                license="test",
                source="test",
            )
            experiment = root / "experiment.toml"
            experiment.write_text(
                EXPERIMENT.replace('"resources"]', '"resources", "facts"]'),
                encoding="utf-8",
            )
            run, results = run_experiment(
                experiment,
                data_directory=root / "data",
                run_directory=root / "run",
                pipeline=FakePipeline(),
                judge=ScriptedJudge({"Allergic to penicillin.": "absent"}),
            )
            metrics = results["datasets"]["tiny"]["metrics"]
            for name in ("fact_coverage", "transcript_fact_coverage"):
                self.assertEqual(metrics[name]["n"], 1)
                self.assertEqual(metrics[name]["missing_graded_critical"], 1.0)
            rows = read_jsonl(run / "datasets" / "tiny" / "scores.jsonl")
            named = {
                row["metric"]: row["details"]["missing_graded_critical"]
                for row in rows
                if "missing_graded_critical" in row["details"]
            }
            self.assertEqual(
                named,
                {
                    "fact_coverage": ["a: Allergic to penicillin."],
                    "transcript_fact_coverage": ["a: Allergic to penicillin."],
                },
            )
            self.assertTrue((run / "report.html").exists())
