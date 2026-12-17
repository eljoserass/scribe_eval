"""Check the facts artifact and OmissionBench's sheets."""

import tempfile
import unittest
from pathlib import Path

from scribe_eval.artifacts import (
    Fact,
    Facts,
    Note,
    load_artifact,
    save_artifact,
)
from scribe_eval.datasets.omissionbench import SHEETS, facts_from_sheet, load_facts
from scribe_eval.datasets.prepared import PreparedDataset, write_dataset, write_sample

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
                "trap-0": ("Record H0.", "critical", True),
                "trap-3": ("Record H3.", "supporting", True),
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
        self.assertNotIn("severity_source", facts["mc-0"].attributes)
        self.assertEqual(facts["mc-0"].evidence, "e0")
