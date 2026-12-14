"""Registered converters from raw datasets to the common prepared format."""

from collections.abc import Callable

from . import fue, primock57, teme

Converter = Callable[..., None]

CONVERTERS: dict[str, Converter] = {
    "fue_eg_synthetic": fue.prepare_synthetic,
    "fue_eg_synthetic_audio": fue.prepare_synthetic_audio,
    "primock57": primock57.prepare,
    "smoke": teme.prepare_smoke,
    "teme": teme.prepare,
}
