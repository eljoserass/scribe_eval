"""Translate what the Node bridge and llama-server report into the telemetry contract.

The bridge times OpenScribe's two tasks and passes on the timings llama-server
returns with the note, which split it into prefill and generation. Memory and CPU
come from sampling the owned processes. Each sample's timeline is kept in a JSONL
file in the telemetry directory, so the report can draw it later.
"""

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from ...storage import append_jsonl, read_jsonl
from ...telemetry import MemorySeries, ModelUsage, Phase, SampleTelemetry
from ..base import Timeline
from ..berta.sampling import ProcessSampler

TIMELINE_FILE = "openscribe-timeline.jsonl"


@dataclass(frozen=True)
class Devices:
    """Where each task runs: `cpu`, `accelerator`, or None when unknown."""

    transcription: str | None
    note: str | None


@dataclass(frozen=True)
class NoteTimings:
    """llama-server's own measurement of one note, from the `timings` it returns."""

    prefill_seconds: float
    generation_seconds: float
    prefill_tokens_per_second: float | None
    generation_tokens_per_second: float | None


def note_timings(server_timings: dict | None) -> NoteTimings | None:
    """Read llama-server's timings of one completion.

    Prefill counts only the prompt tokens the server evaluated, not those it
    reused from its cache, so its speed is evaluated tokens per second.

    Args:
        server_timings: The `timings` object of llama-server's reply, with
            `prompt_n`, `prompt_ms`, `predicted_n`, and `predicted_ms`.

    Returns:
        The timings, or None if the reply had none.
    """
    names = ("prompt_n", "prompt_ms", "predicted_n", "predicted_ms")
    if not server_timings or not all(name in server_timings for name in names):
        return None
    prompt_seconds = server_timings["prompt_ms"] / 1000
    predicted_seconds = server_timings["predicted_ms"] / 1000
    prefill_speed = None
    if prompt_seconds > 0:
        prefill_speed = server_timings["prompt_n"] / prompt_seconds
    generation_speed = None
    if predicted_seconds > 0:
        generation_speed = server_timings["predicted_n"] / predicted_seconds
    return NoteTimings(
        prompt_seconds, predicted_seconds, prefill_speed, generation_speed
    )


def _phases(reply: dict, devices: Devices) -> tuple[Phase, ...]:
    """Name OpenScribe's tasks with the shared phase names."""
    phases = []
    if "transcription_seconds" in reply:
        phases.append(
            Phase(
                "transcription",
                reply["transcription_seconds"],
                device=devices.transcription,
            )
        )
    if "note_seconds" not in reply:
        return tuple(phases)
    phases.append(Phase("note", reply["note_seconds"], device=devices.note))
    timings = note_timings(reply.get("server_timings"))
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
    reply: dict,
    *,
    sampler: ProcessSampler,
    devices: Devices,
    run_id: str,
) -> SampleTelemetry:
    """Build the contract for one sample, complete or failed.

    Args:
        reply: The bridge's reply, with each task's seconds, token counts, and
            llama-server's timings.
        sampler: The sampler that ran during the sample, already stopped.
        devices: Where each task ran.
        run_id: This sample's identifier, linking it to its timeline row.
    """
    models = ()
    if "note" in reply:
        timings = note_timings(reply.get("server_timings"))
        models = (
            ModelUsage(
                "note",
                reply.get("prompt_tokens"),
                reply.get("completion_tokens"),
                timings.prefill_tokens_per_second if timings else None,
                timings.generation_tokens_per_second if timings else None,
            ),
        )
    return SampleTelemetry(
        phases=_phases(reply, devices),
        processes=sampler.usage(),
        models=models,
        peak_rss_bytes=sampler.peak_rss_bytes(),
        run_id=run_id,
    )


def _windows(reply: dict) -> list[tuple[str, float, float]]:
    """Place each task on the sample's timeline; the note follows transcription."""
    windows = []
    start = 0.0
    if "transcription_seconds" in reply:
        start = reply["transcription_seconds"]
        windows.append(("transcription", 0.0, start))
    if "note_seconds" in reply:
        windows.append(("note", start, start + reply["note_seconds"]))
    return windows


def save_timeline(
    directory: Path,
    reply: dict,
    *,
    sampler: ProcessSampler,
    run_id: str,
    started_at: float,
) -> None:
    """Append one sample's memory and task windows to the telemetry directory.

    Args:
        directory: The telemetry directory of the current pipeline opening.
        reply: The bridge's reply.
        sampler: The stopped sampler for the sample.
        run_id: The sample's identifier.
        started_at: When the sample started, in Unix seconds.
    """
    memory = [
        {"process": series.process, "seconds": series.seconds, "bytes": series.bytes}
        for series in sampler.memory()
    ]
    row = {
        "run_id": run_id,
        "started_at": started_at,
        "windows": _windows(reply),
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
