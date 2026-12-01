"""StoicEval Live: Self-verifying live GitHub PR benchmark engine."""

from __future__ import annotations

from stoiceval_live.config import EngineConfig, RepoProfile
from stoiceval_live.engine.pipeline import LiveEvalPipeline

__version__ = "0.1.0"

__all__ = [
    "EngineConfig",
    "LiveEvalPipeline",
    "RepoProfile",
    "__version__",
]
