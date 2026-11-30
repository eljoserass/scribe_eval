"""Evaluate OpenScribe. The only part of scribe_eval that runs OpenScribe.

OpenScribe runs in its own Node and Python environments, in separate processes;
nothing here imports it.
"""

from .pipeline import OpenScribePipeline

__all__ = ["OpenScribePipeline"]
