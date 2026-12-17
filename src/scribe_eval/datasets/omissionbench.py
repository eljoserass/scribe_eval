"""Read OmissionBench's fact sheets: what each consultation established.

OmissionBench publishes an audited fact sheet for 53 PriMock57 and 45 ACI-Bench
consultations, built from the transcript alone and checked by three critics. Each
sheet lists what a correct note must contain, wrong claims it must not make, and
"salience traps", the moments a scribe tends to get wrong. Converters attach the
sheets to their samples as a `Facts` artifact; nothing here runs a model.

Which items become facts:

- Every `must_contain` item, core and contextual, as `mc-<index>`.
- Every omission trap the benchmark uses for pairs, as `trap-<index>`. Its text is
  the trap, then its correct handling, as the benchmark writes them in its own
  severity file: the handling alone often names nothing, as in "Record both
  safety-net triggers explicitly".
- Every `must_not_contain` item, as `not-<index>`, with `must_say = False`.

Severity comes from the benchmark: the two-grader rubric consensus in
`pairs/factorial_severity.json` where it graded the item, then a trap's own grade.
The two disagree on some traps; both are kept. Required facts it never graded stay
ungraded.

Reference:
    "LLM Judges Verify Presence, Not Absence: Omission Blindness in AI Clinical Notes
    and What Recovers It", 2026. https://arxiv.org/abs/2608.31016
    Data: https://huggingface.co/datasets/ComposoAI/OmissionBench, CC BY 4.0.
"""

import hashlib
import json
import urllib.request
from pathlib import Path

from ..artifacts import Fact, Facts, Severity

REPOSITORY = "ComposoAI/OmissionBench"
REVISION = "d49793ee333db3c879377741c992db489c75acd2"
LICENSE = "CC-BY-4.0"
_URL = f"https://huggingface.co/datasets/{REPOSITORY}/resolve/{REVISION}"
_SEVERITY_FILE = "pairs/factorial_severity.json"
# Fact sheets by stratum. The core view is the full sheet plus a core or contextual
# label on each required fact, so it loses nothing.
SHEETS = {
    "primock": "fact_sheets/primock_core.json",
    "aci": "fact_sheets/aci_core.json",
}
# SHA-256 of each file at REVISION, so a changed file fails instead of mixing in.
_SHA256 = {
    "fact_sheets/primock_core.json": (
        "67ee7162b2b38781d396230667a6e286b97f7d700728f18d0a166a33e8d91e45"
    ),
    "fact_sheets/aci_core.json": (
        "f0c0c5530e5e97a8e21cab2f53407f5e9650f1d1c530941f93538c388eca394b"
    ),
    _SEVERITY_FILE: "25c163230be5541ccd544d5eef0bfa2ee718b61a6d430a178a53ccf3892cf8f1",
}


def _download(relative: str, cache: Path) -> Path:
    """Fetch one file at the pinned revision unless cached, checking its digest.

    Raises:
        ValueError: If the file differs from the pinned one.
    """
    target = cache / relative
    if not target.exists():
        request = urllib.request.Request(
            f"{_URL}/{relative}", headers={"User-Agent": "scribe-eval"}
        )
        with urllib.request.urlopen(request, timeout=120) as response:
            data = response.read()
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_suffix(".part")
        temporary.write_bytes(data)
        temporary.replace(target)
    digest = hashlib.sha256(target.read_bytes()).hexdigest()
    if digest != _SHA256[relative]:
        raise ValueError(f"{target} doesn't match OmissionBench at {REVISION[:7]}.")
    return target


def _grades(stratum: str, path: Path) -> dict[str, Severity]:
    """Read the rubric consensus grades of one stratum, by `<id>|<kind>|<index>`."""
    entries = json.loads(path.read_text(encoding="utf-8"))["facts"]
    grades = {}
    for uid, entry in entries.items():
        prefix, _, rest = uid.partition("|")
        if prefix == stratum:
            grades[rest] = entry["consensus"]["grade"]
    return grades


def facts_from_sheet(
    record: dict, grades: dict[str, Severity], *, source: str
) -> Facts:
    """Turn one consultation's fact sheet into facts.

    Args:
        record: One entry of a sheet's `records`.
        grades: Rubric grades by `<id>|<kind>|<index>`, as `_grades` reads them.
        source: Where the sheet comes from, recorded with the facts.

    Returns:
        The facts, required ones first, then traps, then wrong claims.
    """
    sheet = record["fact_sheet"]
    consultation = record["id"]
    facts = []
    for index, item in enumerate(sheet["must_contain"]):
        grade = grades.get(f"{consultation}|mc|{index}")
        attributes = {"scope": item["scope"], "load_bearing": item["load_bearing"]}
        if grade is not None:
            attributes["severity_source"] = "rubric consensus"
        facts.append(
            Fact(f"mc-{index}", item["fact"], grade, True, item["evidence"], attributes)
        )

    for index, trap in enumerate(sheet["salience_traps"]):
        if trap["mode"] != "omission" or not trap["pair_eligible"]:
            continue
        grade = grades.get(f"{consultation}|trap|{index}")
        source_of_grade = "rubric consensus" if grade else "trap importance"
        attributes = {
            "importance": trap["importance"],
            "severity_source": source_of_grade,
        }
        severity = grade or trap["importance"]
        text = f"{trap['trap']} (correct handling: {trap['correct_handling']})"
        facts.append(
            Fact(
                f"trap-{index}",
                text,
                severity,
                True,
                None,
                attributes,
            )
        )

    for index, item in enumerate(sheet["must_not_contain"]):
        attributes = {"why_wrong": item["why_wrong"]}
        facts.append(
            Fact(f"not-{index}", item["assertion"], None, False, None, attributes)
        )
    return Facts(tuple(facts), "en", source, REVISION, LICENSE)


def load_facts(stratum: str, cache: Path, *, download: bool) -> dict[str, Facts]:
    """Read every consultation's facts in one stratum.

    Args:
        stratum: `primock` or `aci`.
        cache: Directory with the benchmark's files, in its layout.
        download: Fetch missing files, about 3 MB, at the pinned revision. Without
            it, a missing file means no facts.

    Returns:
        Facts by the benchmark's consultation ID, such as `day1_consultation01` or
        `D2N072`. Consultations whose sheet failed its quality gate are absent.

    Raises:
        ValueError: If the stratum is unknown or a file differs from the pinned one.
    """
    if stratum not in SHEETS:
        raise ValueError(f"Unknown OmissionBench stratum: {stratum!r}")
    needed = (SHEETS[stratum], _SEVERITY_FILE)
    if not download and not all((cache / name).exists() for name in needed):
        return {}
    sheet, severity = (_download(name, cache) for name in needed)
    records = json.loads(sheet.read_text(encoding="utf-8"))["records"]
    grades = _grades(stratum, severity)
    source = f"https://huggingface.co/datasets/{REPOSITORY}: {', '.join(needed)}"
    return {
        record["id"]: facts_from_sheet(record, grades, source=source)
        for record in records
    }
