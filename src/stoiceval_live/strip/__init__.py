"""Backward Feature Stripping task synthesis."""

from stoiceval_live.strip.stripper import (
    StripConfig,
    StripUnit,
    StripValidationError,
    WhiteboxCouplingReport,
    apply_strip_units_to_source,
    build_stripped_task_package,
    check_residual_clues,
    detect_whitebox_test_coupling,
    find_leaking_doc_files,
    find_recent_git_files,
    find_strippable_units,
    nominate_strip_targets_from_queue,
    trace_pytest_execution,
    trace_pytest_execution_detailed,
)

__all__ = [
    "StripConfig",
    "StripUnit",
    "StripValidationError",
    "WhiteboxCouplingReport",
    "apply_strip_units_to_source",
    "build_stripped_task_package",
    "check_residual_clues",
    "detect_whitebox_test_coupling",
    "find_leaking_doc_files",
    "find_recent_git_files",
    "find_strippable_units",
    "nominate_strip_targets_from_queue",
    "trace_pytest_execution",
    "trace_pytest_execution_detailed",
]
