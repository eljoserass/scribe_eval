"""Translate what the pipeline measures into the telemetry contract.

Open Medical Scribe reports no timings or token counts, so the pipeline times its
two requests itself. llama-server's cumulative counters, read before and after a
sample, split the note into prefill and generation and count the generated tokens.
Each sample's timeline is kept in a JSONL file in the telemetry directory, so the
report can draw it later.
"""

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from ...storage import append_jsonl, read_jsonl
from ...telemetry import MemorySeries, ModelUsage, Phase, SampleTelemetry
from ..base import Timeline
from ..berta.sampling import ProcessSampler
from ..berta.telemetry import Devices, NoteTimings

TIMELINE_FILE = "open-medical-scribe-timeline.jsonl"


@dataclass(frozen=True)
class RequestTimes:
    """When each request ran, as start and end seconds from the sample's start.

    A request that wasn't sent, such as transcription for a transcript input, is
    None. One that failed keeps its times.
    """

    transcription: tuple[float, float] | None = None
    note: tuple[float, float] | None = None


def generated_tokens(before: dict[str, float], after: dict[str, float]) -> int | None:
    """Count the tokens llama-server generated between two counter snapshots."""
    name = "tokens_predicted_total"
    if name not in before or name not in after:
        return None
    return int(after[name] - before[name])


def _phases(
    times: RequestTimes, timings: NoteTimings | None, devices: Devices
) -> tuple[Phase, ...]:
    """Name the two requests with the shared phase names."""
    phases = []
    if times.transcription is not None:
        start, end = times.transcription
        phases.append(Phase("transcription", end - start, device=devices.transcription))
    if times.note is not None:
        start, end = times.note
        phases.append(Phase("note", end - start, device=devices.note))
        if timings is not None:
            phases.append(
                Phase("prefill", timings.prefill_seconds, "note", device=devices.note)
            )
            phases.append(
                Phase(
                    "generation",
                    timings.generation_seconds,
                    "note",
                    device=devices.note,
                )
            )
    return tuple(phases)


def sample_telemetry(
    times: RequestTimes,
    *,
    timings: NoteTimings | None,
    completion_tokens: int | None,
    sampler: ProcessSampler,
    devices: Devices,
    run_id: str,
) -> SampleTelemetry:
    """Build the contract for one sample, complete or failed.

    Args:
        times: When each request ran.
        timings: llama-server's measurement of the note, if available.
        completion_tokens: Tokens the note model generated, if known. Open Medical
            Scribe drops the server's usage, so prompt tokens stay unknown.
        sampler: The sampler that ran during the sample, already stopped.
        devices: Where each task ran.
        run_id: This sample's identifier, linking it to its timeline row.
    """
    models = ()
    if times.note is not None:
        models = (
            ModelUsage(
                "note",
                None,
                completion_tokens,
                timings.prefill_tokens_per_second if timings else None,
                timings.generation_tokens_per_second if timings else None,
            ),
        )
    return SampleTelemetry(
        phases=_phases(times, timings, devices),
        processes=sampler.usage(),
        models=models,
        peak_rss_bytes=sampler.peak_rss_bytes(),
        run_id=run_id,
    )


def save_timeline(
    directory: Path,
    times: RequestTimes,
    *,
    sampler: ProcessSampler,
    run_id: str,
    started_at: float,
) -> None:
    """Append one sample's memory and request windows to the telemetry directory.

    Args:
        directory: The telemetry directory of the current pipeline opening.
        times: When each request ran.
        sampler: The stopped sampler for the sample.
        run_id: The sample's identifier.
        started_at: When the sample started, in Unix seconds.
    """
    windows = []
    if times.transcription is not None:
        windows.append(("transcription", *times.transcription))
    if times.note is not None:
        windows.append(("note", *times.note))
    memory = [
        {"process": series.process, "seconds": series.seconds, "bytes": series.bytes}
        for series in sampler.memory()
    ]
    row = {
        "run_id": run_id,
        "started_at": started_at,
        "windows": windows,
        "memory": memory,
    }
    append_jsonl(directory / TIMELINE_FILE, row)


def read_timeline(directories: Iterable[Path], telemetry: SampleTelemetry) -> Timeline:
    """Find one sample's timeline among the saved rows, or an empty one."""
    for directory in directories:
        for row in read_jsonl(directory / TIMELINE_FILE):
            if row["run_id"] != telemetry.run_id:
                continue
            memory = tuple(
                MemorySeries(
                    entry["process"], tuple(entry["seconds"]), tuple(entry["bytes"])
                )
                for entry in row["memory"]
            )
            windows = tuple((name, start, end) for name, start, end in row["windows"])
            return Timeline(memory, windows, row["started_at"])
    return Timeline()
