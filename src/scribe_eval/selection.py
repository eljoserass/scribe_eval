"""Turn a dataset entry's selection into concrete sample IDs."""

import json
import math
import random
from collections import Counter
from collections.abc import Mapping, Sequence

from .config import DatasetEntry, MetadataValue


def filter_by_metadata(
    available: Sequence[str],
    metadata: Mapping[str, Mapping[str, object]],
    where: Mapping[str, MetadataValue],
    *,
    label: str,
) -> list[str]:
    """Keep the samples whose metadata equals every value in `where`.

    Args:
        available: Sample IDs, such as a split's.
        metadata: Each sample's metadata, by ID.
        where: Fields and the values they must equal. A sample without a field
            doesn't match it.
        label: Names the samples in errors, such as `split 'test1' of 'aci_bench'`.

    Returns:
        The matching IDs, in their original order.

    Raises:
        ValueError: If no sample has a field, or none matches; the message lists
            the fields or the values that exist.
    """
    for field in where:
        if not any(field in metadata[sample_id] for sample_id in available):
            fields = sorted(
                {key for sample_id in available for key in metadata[sample_id]}
            )
            raise ValueError(
                f"No sample in {label} has metadata {field!r}; "
                f"it has {', '.join(fields)}."
            )
    kept = [
        sample_id
        for sample_id in available
        if all(
            _equals(metadata[sample_id], field, value) for field, value in where.items()
        )
    ]
    if not kept:
        values = "; ".join(_values(available, metadata, field) for field in where)
        raise ValueError(
            f"No sample in {label} matches where = {dict(where)}. {values}."
        )
    return kept


def _equals(metadata: Mapping[str, object], field: str, value: MetadataValue) -> bool:
    """Tell whether a sample has a field equal to the value."""
    return field in metadata and metadata[field] == value


def _values(
    available: Sequence[str], metadata: Mapping[str, Mapping[str, object]], field: str
) -> str:
    """Describe the values of a field and how many samples have each."""
    counts = Counter(
        json.dumps(metadata[sample_id][field])
        for sample_id in available
        if field in metadata[sample_id]
    )
    listed = ", ".join(f"{value} ({count})" for value, count in sorted(counts.items()))
    return f"{field} values: {listed}"


def select_ids(entry: DatasetEntry, available: Sequence[str]) -> tuple[str, ...]:
    """Choose which samples of a split to evaluate.

    Args:
        entry: Selection settings; `ids`, `limit`, and `fraction` are exclusive.
        available: Every sample ID in the split, after any `where` filter.

    Returns:
        Sorted IDs. The same seed and split always give the same subset.

    Raises:
        ValueError: If a requested ID is missing, or nothing is selected.
    """
    ordered = sorted(available)
    if entry.ids is not None:
        missing = sorted(set(entry.ids) - set(ordered))
        if missing:
            scope = f"split {entry.split!r}"
            if entry.where:
                scope += f" with where = {entry.where}"
            raise ValueError(f"Sample IDs not in {scope}: {', '.join(missing)}")
        selected = sorted(set(entry.ids))
    elif entry.limit is not None or entry.fraction is not None:
        count = entry.limit or math.ceil(entry.fraction * len(ordered))
        count = min(count, len(ordered))
        selected = sorted(random.Random(entry.seed).sample(ordered, count))
    else:
        selected = ordered
    if not selected:
        raise ValueError(f"No samples selected for {entry.name!r}.")
    return tuple(selected)
