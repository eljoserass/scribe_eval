"""Evaluate Open Medical Scribe. The only part of scribe_eval that runs it.

Open Medical Scribe is a Node.js server; it runs as its own process, and nothing
here imports it.
"""

from .pipeline import OpenMedicalScribePipeline

__all__ = ["OpenMedicalScribePipeline"]
