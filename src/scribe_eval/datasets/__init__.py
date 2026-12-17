"""Registered converters from raw datasets to the common prepared format."""

from collections.abc import Callable

from . import aci_bench, primock57, teme

Converter = Callable[..., None]

CONVERTERS: dict[str, Converter] = {
    "aci_bench": aci_bench.prepare,
    "primock57": primock57.prepare,
    "smoke": teme.prepare_smoke,
    "teme": teme.prepare,
}
