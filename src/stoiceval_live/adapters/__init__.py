"""Adapter interfaces and built-in implementations."""

from stoiceval_live.adapters.llm import (
    CallableLLMProvider,
    OpenAICompatibleProvider,
    ReadOnlyWorkspaceProbe,
    StructuredLLMProvider,
    TurnResult,
    WorkspaceProbeProvider,
)
from stoiceval_live.adapters.solver import (
    CommandSolverAdapter,
    FunctionSolverAdapter,
    SolverAdapter,
    SolverAttempt,
)

__all__ = [
    "CallableLLMProvider",
    "CommandSolverAdapter",
    "FunctionSolverAdapter",
    "OpenAICompatibleProvider",
    "ReadOnlyWorkspaceProbe",
    "SolverAdapter",
    "SolverAttempt",
    "StructuredLLMProvider",
    "TurnResult",
    "WorkspaceProbeProvider",
]
