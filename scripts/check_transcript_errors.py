"""Check a judge on transcript_errors, where the right answer is already known.

    uv run python scripts/check_transcript_errors.py --model MODEL --base-url URL

Three checks, each with the metric's own code and prompts:

- `clinicians`: 175 PriMock57 utterances that two clinicians of WER is Unaware rated
  0-2 and then agreed on. Downloaded once from a pinned commit (MIT).
- `planted`: whole PriMock57 consultations rewritten with harmless changes on every
  line and some planted errors, whose line, words, and type are known.
- `note`: planted errors against a reference note that is kept, changed to repeat the
  error, or stripped of the sentence.

Answers are cached in the output directory, so a stopped check resumes. This isn't a
unit test: it needs a judge, the prepared PriMock57, and the network once.
"""

import argparse
import csv
import hashlib
import io
import random
import re
import urllib.request
from collections import Counter
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from scribe_eval.artifacts import load_artifact
from scribe_eval.judge import Judge, JudgeConfig
from scribe_eval.metrics.alignment import LinePair, pair_lines
from scribe_eval.metrics.transcript_errors import (
    SERIOUS,
    TranscriptError,
    find_errors,
    trace_to_note,
)

LABELS_URL = (
    "https://raw.githubusercontent.com/Ufonia/wer-is-unaware/"
    "9844cb0ecb2592f338f47f6745a433aed699aa82/"
    "llm_judge/dataset/primock_data_final_outcomes.csv"
)
LABELS_SHA256 = "209e867a686cf5d4cfbfd87725f8a644f2010b57a5d195dedd62e3fac9dc1989"

# What each planted word becomes: another drug, number, symptom, or place.
SWAPS = {
    "medication": {
        "amoxicillin": "amlodipine",
        "antihistamines": "antipsychotics",
        "codeine": "clonidine",
        "ibuprofen": "bisoprolol",
        "lisinopril": "loratadine",
        "metformin": "methotrexate",
        "paracetamol": "propranolol",
        "penicillin": "prednisolone",
        "salbutamol": "sertraline",
        "trimethoprim": "trazodone",
        "ventolin": "ventavis",
    },
    "number_or_dose": {
        "eight": "eighty",
        "five": "fifty",
        "four": "forty",
        "six": "sixty",
        "ten": "two",
        "three": "thirty",
        "twice": "once",
        "two": "ten",
    },
    "symptom_or_diagnosis": {
        "asthma": "eczema",
        "cough": "rash",
        "diabetes": "arthritis",
        "diarrhea": "constipation",
        "diarrhoea": "constipation",
        "fever": "fatigue",
        "headache": "toothache",
        "headaches": "toothaches",
        "nausea": "numbness",
        "vomiting": "coughing",
        "wheezing": "sneezing",
    },
    "body_site": {
        "arm": "ankle",
        "chest": "back",
        "knee": "neck",
        "leg": "ear",
        "neck": "knee",
        "stomach": "shoulder",
        "throat": "foot",
        "tummy": "thumb",
    },
}
UNIT = r"(?=\s+(?:tablets?|days?|weeks?|months?|times|years?|hours?|a day|daily)\b)"
NEGATION = r"\b(do|does|did|have|has|is|are|was)n't\b"
# Set phrases and questions, where turning the verb round changes little.
NOT_PLANTED = re.compile(r"\?|know|think so|mind")


@dataclass(frozen=True)
class Planted:
    """A known error: `said` became `written` on a line."""

    line: int
    said: str
    written: str
    type: str


def harmless(text: str) -> str:
    """Change an utterance as transcripts do, without touching its content.

    Fillers, repeated words, commas, and capitals go, and some words change spelling.
    """
    text = re.sub(r"\b(?:um|uh|erm|er|eh|ah)\b[,.]?\s*", "", text, flags=re.I)
    text = re.sub(r"\b(\w+)[, ]+\1\b", r"\1", text, flags=re.I)
    for spoken, spelled in {
        "gonna": "going to",
        "OK": "okay",
        "'cause": "because",
    }.items():
        text = text.replace(spoken, spelled)
    return " ".join(text.replace(",", "").lower().split())


def plant(text: str, kind: str, rng: random.Random) -> tuple[str, str, str] | None:
    """Plant one error of a kind in an utterance, if it has a word for it.

    Three swaps in ten lose the word instead of changing it.

    Returns:
        The new utterance, the words said, and the words written; or None.
    """
    if kind == "negation":
        match = re.search(NEGATION, text)
        if not match or NOT_PLANTED.search(text):
            return None
        return (
            text[: match.start()] + match[1] + text[match.end() :],
            match[0],
            match[1],
        )
    for said, other in SWAPS[kind].items():
        pattern = rf"\b{said}\b" + (UNIT if kind == "number_or_dose" else "")
        if re.search(pattern, text):
            written = "" if rng.random() < 0.3 else other
            return re.sub(pattern, written, text), said, written
    return None


def plant_consultation(
    utterances: Sequence[str], rng: random.Random
) -> tuple[str, list[Planted]]:
    """Rewrite a consultation, with at most one planted error of each type."""
    lines = [harmless(text) for text in utterances]
    planted: list[Planted] = []
    for kind in (*SWAPS, "negation"):
        for line in rng.sample(range(len(lines)), len(lines)):
            # Keep planted lines apart, so each stays a separate error.
            if any(abs(line - other.line) < 2 for other in planted):
                continue
            result = plant(lines[line], kind, rng)
            if result:
                lines[line], said, written = result
                planted.append(Planted(line, said, written, kind))
                break
    return "\n".join(lines), planted


def kappa(first: Sequence[int], second: Sequence[int]) -> float:
    """Cohen's kappa, unweighted."""
    total = len(first)
    counts, others = Counter(first), Counter(second)
    chance = sum(counts[label] * others[label] for label in counts) / total**2
    agreed = sum(a == b for a, b in zip(first, second, strict=True)) / total
    return (agreed - chance) / (1 - chance)


def load_labels(directory: Path) -> list[dict[str, str]]:
    """Read the clinicians' ratings, downloading them once.

    Raises:
        ValueError: If the file isn't the expected one.
    """
    path = directory / "primock_data_final_outcomes.csv"
    if not path.exists():
        with urllib.request.urlopen(LABELS_URL, timeout=60) as response:
            path.write_bytes(response.read())
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != LABELS_SHA256:
        raise ValueError(f"{path} has changed; delete it and try again.")
    return list(csv.DictReader(io.StringIO(data.decode("utf-8"))))


def check_clinicians(judge: Judge, args: argparse.Namespace, run: Callable) -> None:
    """Compare the worst severity found in each utterance with the clinicians'."""
    rows = load_labels(args.output)

    def rate(row: dict[str, str]) -> int:
        """Return the worst severity, with the doctor's line before as context."""
        pairs = [
            LinePair(0, row["doctor"], row["doctor"]),
            LinePair(1, row["patient_ground_truth"], row["patient_hypothesis"]),
        ]
        errors = find_errors(judge, pairs, "en", lines_per_question=1, context_lines=1)
        return max((error.severity for error in errors), default=0)

    rated = run(rate, rows)
    labels = [int(float(row["final_outcome"])) for row in rows]
    print(f"clinicians: {len(rows)} utterances, kappa {kappa(labels, rated):.2f}")
    for threshold in (SERIOUS, 1):
        serious, others = [], []
        for label, rating in zip(labels, rated, strict=True):
            group = serious if label == SERIOUS else others
            group.append(rating >= threshold)
        print(
            f"  rated {threshold} or more: {sum(serious)}/{len(serious)} serious, "
            f"{sum(others)}/{len(others)} of the rest"
        )
    both = [[int(float(row[f"clinician_{x}"])) for row in rows] for x in "ab"]
    print(f"  clinician against clinician: kappa {kappa(*both):.2f}")


def check_planted(judge: Judge, args: argparse.Namespace, run: Callable) -> None:
    """Look for the planted errors in whole consultations, and for false alarms."""
    rng = random.Random(args.seed)
    paths = sorted(args.dataset.glob("samples/*/diarized_transcript.json"))
    jobs = []
    for path in rng.sample(paths, args.consultations):
        utterances = [segment.text for segment in load_artifact(path).segments]
        transcript, planted = plant_consultation(utterances, rng)
        jobs.append((pair_lines(utterances, transcript), planted))
    results = run(lambda job: find_errors(judge, job[0], "en"), jobs)

    found, typed, serious, total = Counter(), Counter(), Counter(), Counter()
    alarms = lines = 0
    for (pairs, planted), errors in zip(jobs, results, strict=True):
        lines += len(pairs) - len(planted)
        places = {error.line for error in planted}
        alarms += sum(error.line not in places for error in errors)
        for known in planted:
            hits = [
                error
                for error in errors
                if error.line == known.line and known.said in error.said.lower()
            ]
            total[known.type] += 1
            found[known.type] += bool(hits)
            typed[known.type] += any(hit.type == known.type for hit in hits)
            serious[known.type] += any(hit.severity == SERIOUS for hit in hits)
            if not hits:
                print("  missed:", known)
    print(f"planted: {total.total()} errors in {len(jobs)} consultations")
    for kind in total:
        print(
            f"  {kind}: {found[kind]}/{total[kind]} found, {typed[kind]} with the "
            f"right type, {serious[kind]} rated serious"
        )
    print(f"  false alarms: {alarms} on {lines} lines with only harmless changes")


def _without_sentences(note: str, word: str) -> str:
    """Drop the sentences of a note that hold a word."""
    sentences = re.split(r"(?<=[.\n])", note)
    return "".join(s for s in sentences if not re.search(rf"\b{word}\b", s, re.I))


def check_note(judge: Judge, args: argparse.Namespace, run: Callable) -> None:
    """Trace a planted error into a note known to repeat, correct, or lack it."""
    jobs = []
    for path in sorted(args.dataset.glob("samples/*/note.json")):
        note = load_artifact(path).text
        segments = load_artifact(path.with_name("diarized_transcript.json")).segments
        swaps = {**SWAPS["medication"], **SWAPS["symptom_or_diagnosis"]}
        for said, written in swaps.items():
            word = rf"\b{said}\b"
            lines = [s.text for s in segments if re.search(word, s.text, re.I)]
            if not lines or not re.search(word, note, re.I):
                continue
            pair = LinePair(0, lines[0], re.sub(word, written, lines[0], flags=re.I))
            error = TranscriptError(0, said, written, "other", SERIOUS, "")
            versions = {
                "corrected": note,
                "repeated": re.sub(word, written, note, flags=re.I),
                "absent": _without_sentences(note, said),
            }
            jobs.extend((error, pair, *version) for version in versions.items())
            break
    jobs = jobs[: 3 * args.consultations]
    verdicts = run(
        lambda job: trace_to_note(judge, [job[0]], [job[1]], job[3])[0], jobs
    )
    right, total = Counter(), Counter()
    for (error, _, expected, _), verdict in zip(jobs, verdicts, strict=True):
        total[expected] += 1
        right[expected] += verdict["outcome"] == expected
        if verdict["outcome"] != expected:
            print(f"  {expected} read as {verdict['outcome']}: {error.said},", verdict)
    print("note:", ", ".join(f"{k} {right[k]}/{total[k]}" for k in total))


CHECKS = {"clinicians": check_clinicians, "planted": check_planted, "note": check_note}


def main() -> None:
    """Run the checks and print their tables."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("checks", nargs="*", default=list(CHECKS), metavar="check")
    parser.add_argument("--model", required=True)
    parser.add_argument("--base-url", default="http://127.0.0.1:8090/v1")
    parser.add_argument("--allow-remote", action="store_true")
    parser.add_argument("--dataset", type=Path, default=Path("data/primock57"))
    parser.add_argument("--output", type=Path, default=Path("runs/transcript_errors"))
    parser.add_argument("--consultations", type=int, default=12)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    config = JudgeConfig(args.base_url, args.model, allow_remote=args.allow_remote)
    judge = Judge(config, args.output / "judge_cache.jsonl")

    def run(function: Callable, items: Sequence) -> list:
        """Ask in parallel, keeping the order."""
        with ThreadPoolExecutor(args.workers) as pool:
            return list(pool.map(function, items))

    for name in args.checks:
        CHECKS[name](judge, args, run)


if __name__ == "__main__":
    main()
