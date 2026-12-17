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
from scribe_eval.metrics.facts import quote_in_text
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
    """Answer from fixed sets of fact texts, recording every prompt.

    Facts in `absent` are called absent by the check. The second look finds those in
    `quotes`, answering with the given quote.
    """

    def __init__(
        self, absent: set[str], quotes: dict[str, tuple[str, str]] | None = None
    ):
        """Keep the scripted answers."""
        self.absent = absent
        self.quotes = quotes or {}
        self.prompts: list[str] = []

    def ask(self, prompt: str, schema: dict) -> dict:
        """Answer a check or a second look, telling them apart by schema."""
        self.prompts.append(prompt)
        keys = schema["properties"]["verdicts"]["required"]
        texts = _listed_facts(prompt)
        verdict_schema = schema["properties"]["verdicts"]["properties"][keys[0]]
        if verdict_schema["type"] == "string":
            answer = {key: _check(texts[key], self.absent) for key in keys}
        else:
            answer = {key: self._second_look(texts[key]) for key in keys}
        return {"verdicts": answer}

    def _second_look(self, text: str) -> dict:
        """Return the scripted rescue, or none."""
        found, quote = self.quotes.get(text, ("no", ""))
        return {"found": found, "quote": quote}


def _check(text: str, absent: set[str]) -> str:
    """Give the scripted check verdict for one fact."""
    return "absent" if text in absent else "present"


def _listed_facts(prompt: str) -> dict[str, str]:
    """Read the `fN: text` lines a prompt lists."""
    listed = {}
    for line in prompt.splitlines():
        key, _, text = line.partition(": ")
        if key.startswith("f") and key[1:].isdigit():
            listed[key] = text
    return listed


class FixedJudge:
    """Return one fixed answer, whatever the question."""

    def __init__(self, answer: dict):
        """Keep the answer."""
        self.answer = answer

    def ask(self, prompt: str, schema: dict) -> dict:
        """Return the fixed answer."""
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
    def test_missing_facts_are_counted_by_severity_and_critical_ones_named(self):
        judge = ScriptedJudge({"Allergic to penicillin.", "Lives with his sister."})
        result = score(judge)
        self.assertEqual(result.value, 0.5)
        details = result.details
        self.assertEqual(details["facts"], 4.0)
        self.assertEqual(
            (details["critical_facts"], details["critical_present"]), (1, 0)
        )
        self.assertEqual(
            (details["ungraded_facts"], details["ungraded_present"]), (1, 0)
        )
        self.assertEqual(details["supporting_present"], 1.0)
        self.assertEqual(details["missing_critical"], ["a: Allergic to penicillin."])
        self.assertEqual(details["missing_ids"], ["a", "c"])

    def test_wrong_claims_are_not_checked_and_severity_is_never_shown(self):
        judge = ScriptedJudge(set())
        score(judge)
        self.assertNotIn("Patient is a smoker.", "".join(judge.prompts))
        self.assertNotIn("critical", judge.prompts[0].split("REFERENCE FACTS")[1])

    def test_a_second_look_rescues_only_with_a_quote_from_the_text(self):
        judge = ScriptedJudge(
            {"Allergic to penicillin.", "Diarrhoea for four days.", "Non-smoker."},
            {
                "Allergic to penicillin.": ("full", "PENICILLIN   allergy"),
                "Diarrhoea for four days.": ("partial", "loose stools"),
                "Non-smoker.": ("full", "never smoked, he said"),
            },
        )
        result = score(judge, "Penicillin allergy. Loose stools since Monday.")
        self.assertEqual(result.details["missing_ids"], ["d"])
        self.assertEqual(result.details["rescued"], 2.0)
        self.assertEqual(result.details["rescued_partial"], 1.0)
        self.assertEqual(result.details["unverified_rescues"], 1.0)
        self.assertEqual(result.details["missing_critical"], [])

    def test_quotes_need_eight_characters_or_a_verbatim_head(self):
        text = (
            "Plan: amoxicillin 500 mg three times a day for five days, "
            "with paracetamol as needed for fever."
        )
        self.assertTrue(quote_in_text("AMOXICILLIN 500  mg", text))
        self.assertFalse(quote_in_text("500 mg", text))
        self.assertFalse(quote_in_text("amoxicillin 250 mg", text))
        head = text[6:66]
        self.assertTrue(quote_in_text(head + " and something never said", text))
        self.assertFalse(quote_in_text(head[1:] + " and something never said", text))

    def test_facts_go_in_batches(self):
        judge = ScriptedJudge(set())
        score(judge, facts_per_call=3)
        self.assertEqual(len(judge.prompts), 2)
        self.assertEqual(list(_listed_facts(judge.prompts[1])), ["f1"])

    def test_invalid_answers_fail_instead_of_counting(self):
        answers = (
            {"verdicts": {"f1": "present"}},
            {"verdicts": {f"f{n}": "present" for n in range(1, 6)}},
            {"verdicts": {f"f{n}": "maybe" for n in range(1, 5)}},
            {"answer": "present"},
        )
        for answer in answers:
            with self.subTest(answer=answer), self.assertRaises(ValueError):
                score(FixedJudge(answer))

    def test_a_failed_second_look_fails_too(self):
        class BrokenSecondLook(ScriptedJudge):
            def ask(self, prompt, schema):
                """Check normally, then give a second look with a bad label."""
                answer = super().ask(prompt, schema)
                if "CLAIMED-MISSING" in prompt:
                    answer["verdicts"]["f1"]["found"] = "yes"
                return answer

        with self.assertRaises(ValueError):
            score(BrokenSecondLook({"Non-smoker."}))

    def test_samples_without_facts_get_no_score(self):
        metric = METRICS["fact_coverage"].with_judge(ScriptedJudge(set()))
        self.assertIsNone(metric.score(prediction(note=Note("n")), sample(None)))

    def test_transcripts_keep_speakers_and_come_first_in_every_prompt(self):
        judge = ScriptedJudge({"Non-smoker."})
        diarized = DiarizedTranscript(
            (Segment("Any allergies?", "doctor"), Segment("Penicillin.", "patient"))
        )
        metric = METRICS["transcript_fact_coverage"].with_judge(judge)
        result = metric.score(prediction(diarized_transcript=diarized), sample())
        self.assertEqual(result.value, 0.75)
        prefix = (
            "TRANSCRIPT UNDER REVIEW:\ndoctor: Any allergies?\npatient: Penicillin."
        )
        self.assertEqual(len(judge.prompts), 2)
        for prompt in judge.prompts:
            self.assertTrue(prompt.startswith(prefix))

    def test_text_that_looks_like_a_template_field_stays_text(self):
        judge = ScriptedJudge(set())
        score(judge, "Note with {facts_block} and {note} in it.")
        self.assertIn("Note with {facts_block} and {note} in it.", judge.prompts[0])

    def test_aggregate_pools_facts_and_counts_samples_missing_a_critical_one(self):
        metric = METRICS["fact_coverage"]
        scores = [
            score(ScriptedJudge({"Allergic to penicillin."})),
            score(ScriptedJudge(set())),
            score(ScriptedJudge({"Lives with his sister.", "Non-smoker."})),
        ]
        result = metric.aggregate(scores)
        self.assertAlmostEqual(result["pooled"], 9 / 12)
        self.assertAlmostEqual(result["mean"], (0.75 + 1 + 0.5) / 3)
        self.assertAlmostEqual(result["critical"], 2 / 3)
        self.assertAlmostEqual(result["ungraded"], 2 / 3)
        self.assertAlmostEqual(result["missing_critical"], 1 / 3)

    def test_settings_are_checked(self):
        with self.assertRaises(ValueError):
            configure_metrics({"fact_coverage": {"facts_per_call": 0}}, judge=None)
        with self.assertRaises(ValueError):
            configure_metrics({"fact_coverage": {"batch": 3}}, judge=None)

    def test_note_prompts_are_omissionbench_verbatim(self):
        # SHA-256 from w2_prompts/PROMPTS.sha256 in composo-ai/omission-bench, bd64b4e.
        published = {
            "pipeline_check_binary.txt": (
                "b5338cc78e684e96db6fcd8f03d430d9116e3945713e685cf1fc709e8a538c2d"
            ),
            "pipeline_refute.txt": (
                "0d28769d43e8a49eee1dcdf192150694f78578143d31c519df781820ab838417"
            ),
        }
        folder = Path(facts_module.__file__).parent / "assets" / "omissionbench"
        for name, digest in published.items():
            data = (folder / name).read_bytes()
            self.assertEqual(hashlib.sha256(data).hexdigest(), digest)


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
                judge=ScriptedJudge({"Allergic to penicillin."}),
            )
            metrics = results["datasets"]["tiny"]["metrics"]
            for name in ("fact_coverage", "transcript_fact_coverage"):
                self.assertEqual(metrics[name]["n"], 1)
                self.assertEqual(metrics[name]["missing_critical"], 1.0)
            rows = read_jsonl(run / "datasets" / "tiny" / "scores.jsonl")
            named = {
                row["metric"]: row["details"]["missing_critical"]
                for row in rows
                if "missing_critical" in row["details"]
            }
            self.assertEqual(
                named,
                {
                    "fact_coverage": ["a: Allergic to penicillin."],
                    "transcript_fact_coverage": ["a: Allergic to penicillin."],
                },
            )
            self.assertTrue((run / "report.html").exists())
