"""Load experiment definitions from TOML."""

import tomllib
from dataclasses import dataclass, field
from pathlib import Path

from .artifacts import ArtifactKind, artifact_kind
from .judge import JudgeConfig

_EXPERIMENT_KEYS = {
    "name",
    "pipeline",
    "datasets",
    "isolate_samples",
    "judge",
    "metric_settings",
}
_JUDGE_KEYS = {"base_url", "model", "allow_remote", "options", "context_tokens"}
_DATASET_KEYS = {
    "name",
    "split",
    "input",
    "metrics",
    "limit",
    "fraction",
    "ids",
    "seed",
    "where",
}
# A value that `where` can require of a sample's metadata.
MetadataValue = str | int | float | bool


@dataclass(frozen=True)
class DatasetEntry:
    """One dataset in an experiment: what enters the workflow and what is measured."""

    name: str
    split: str
    input: ArtifactKind
    metrics: tuple[str, ...]
    limit: int | None = None
    fraction: float | None = None
    ids: tuple[str, ...] | None = None
    seed: int = 42
    where: dict[str, MetadataValue] | None = None


@dataclass(frozen=True)
class ExperimentConfig:
    """One pipeline evaluated on one or more datasets."""

    name: str
    pipeline_type: str
    pipeline_settings: dict[str, object]
    datasets: tuple[DatasetEntry, ...]
    isolate_samples: bool = False
    judge: JudgeConfig | None = None
    metric_settings: dict[str, dict[str, object]] = field(default_factory=dict)


def _check_keys(data: dict, allowed: set[str], label: str) -> None:
    """Reject unknown keys, so a typo cannot silently change an experiment."""
    unknown = sorted(set(data) - allowed)
    if unknown:
        raise ValueError(f"Unknown {label} keys: {', '.join(unknown)}")


def _dataset_entry(data: dict) -> DatasetEntry:
    """Build and check one `[[datasets]]` table."""
    _check_keys(data, _DATASET_KEYS, "dataset")
    selectors = [key for key in ("limit", "fraction", "ids") if key in data]
    if len(selectors) > 1:
        raise ValueError(f"Use only one of: {', '.join(selectors)}.")
    fraction = data.get("fraction")
    if fraction is not None and not 0 < fraction <= 1:
        raise ValueError("fraction must be above 0 and at most 1.")
    limit = data.get("limit")
    if limit is not None and limit < 1:
        raise ValueError("limit must be at least 1.")
    ids = data.get("ids")
    where = data.get("where")
    if where is not None:
        _check_where(where)
    return DatasetEntry(
        name=data["name"],
        split=data["split"],
        input=artifact_kind(data["input"]),
        metrics=tuple(data["metrics"]),
        limit=limit,
        fraction=fraction,
        ids=tuple(ids) if ids is not None else None,
        seed=data.get("seed", 42),
        where=where,
    )


def _check_where(where: object) -> None:
    """Accept a non-empty table of plain values, which samples must equal.

    Raises:
        ValueError: If `where` isn't a table, is empty, or holds a list or table.
    """
    if not isinstance(where, dict) or not where:
        raise ValueError('where must be a table such as { subset = "aci" }.')
    for name, value in where.items():
        if not isinstance(value, MetadataValue):
            raise ValueError(f"where.{name} must be a string, number, or boolean.")


def _judge_config(data: dict | None) -> JudgeConfig | None:
    """Build the optional `[judge]` table."""
    if data is None:
        return None
    _check_keys(data, _JUDGE_KEYS, "judge")
    if not isinstance(data.get("context_tokens"), int):
        raise ValueError(
            "[judge] needs context_tokens, the server's context in tokens: a server "
            "may cut a longer prompt without saying so."
        )
    return JudgeConfig(
        data["base_url"],
        data["model"],
        data.get("allow_remote", False),
        data.get("options", {}),
        data.get("context_tokens"),
    )


def load_experiment(path: str | Path) -> ExperimentConfig:
    """Read and check an experiment file.

    Args:
        path: TOML file.

    Returns:
        The parsed experiment.

    Raises:
        ValueError: If the file is incomplete or contains unknown settings.
    """
    path = Path(path).expanduser().resolve(strict=True)
    with path.open("rb") as stream:
        data = tomllib.load(stream)
    try:
        _check_keys(data, _EXPERIMENT_KEYS, "experiment")
        datasets = tuple(_dataset_entry(entry) for entry in data["datasets"])
        settings = dict(data["pipeline"])
        pipeline_type = settings.pop("type")
        name = data["name"]
        judge = _judge_config(data.get("judge"))
    except KeyError as error:
        raise ValueError(f"Missing setting in {path}: {error}") from error
    names = [entry.name for entry in datasets]
    if not names:
        raise ValueError("An experiment needs at least one dataset.")
    if len(names) != len(set(names)):
        raise ValueError("Each dataset can appear only once in an experiment.")
    isolate_samples = data.get("isolate_samples", False)
    metric_settings = {
        metric: dict(values)
        for metric, values in data.get("metric_settings", {}).items()
    }
    return ExperimentConfig(
        name, pipeline_type, settings, datasets, isolate_samples, judge, metric_settings
    )
