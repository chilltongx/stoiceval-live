"""Typed configuration and repository profiles for stoiceval-live."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
from pathlib import Path
from typing import Any


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw)
    except ValueError:
        return default


@dataclass(frozen=True)
class RepoProfile:
    """Layout, test runner, and runtime settings for a monitored Python repository."""

    repo: str
    source_prefix: str
    allowed_prefixes: tuple[str, ...]
    test_prefix: str
    python_roots: tuple[str, ...] = (".",)
    pytest_args: tuple[str, ...] = ()
    alt_source_prefixes: tuple[str, ...] = ()
    skipped_test_prefixes: tuple[str, ...] = ()
    support_file_suffixes: tuple[str, ...] = (".py", ".yaml", ".yml", ".json")
    include_support_files: bool = False
    docker_image: str | None = None
    python_executable: str | None = None
    timeout_sec: int = 180
    hardware: str = "cpu"

    def to_dict(self) -> dict[str, Any]:
        return {
            "repo": self.repo,
            "source_prefix": self.source_prefix,
            "allowed_prefixes": list(self.allowed_prefixes),
            "test_prefix": self.test_prefix,
            "python_roots": list(self.python_roots),
            "pytest_args": list(self.pytest_args),
            "alt_source_prefixes": list(self.alt_source_prefixes),
            "skipped_test_prefixes": list(self.skipped_test_prefixes),
            "support_file_suffixes": list(self.support_file_suffixes),
            "include_support_files": self.include_support_files,
            "docker_image": self.docker_image,
            "python_executable": self.python_executable,
            "timeout_sec": self.timeout_sec,
            "hardware": self.hardware,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RepoProfile:
        repo = str(data["repo"]).strip().lower()
        source_prefix = str(data["source_prefix"])
        allowed = tuple(data.get("allowed_prefixes") or (source_prefix,))
        return cls(
            repo=repo,
            source_prefix=source_prefix,
            allowed_prefixes=allowed,
            test_prefix=str(data.get("test_prefix", "tests/")),
            python_roots=tuple(data.get("python_roots") or (".",)),
            pytest_args=tuple(data.get("pytest_args") or ()),
            alt_source_prefixes=tuple(data.get("alt_source_prefixes") or ()),
            skipped_test_prefixes=tuple(data.get("skipped_test_prefixes") or ()),
            support_file_suffixes=tuple(
                data.get("support_file_suffixes") or (".py", ".yaml", ".yml", ".json")
            ),
            include_support_files=bool(data.get("include_support_files", False)),
            docker_image=data.get("docker_image"),
            python_executable=data.get("python_executable"),
            timeout_sec=int(data.get("timeout_sec", 180)),
            hardware=str(data.get("hardware", "cpu")),
        )


DEFAULT_REPO_PROFILES: dict[str, RepoProfile] = {
    "pallets/click": RepoProfile(
        repo="pallets/click",
        source_prefix="src/click/",
        allowed_prefixes=("src/click/",),
        test_prefix="tests/",
        python_roots=("src", "."),
    ),
    "encode/httpx": RepoProfile(
        repo="encode/httpx",
        source_prefix="httpx/",
        allowed_prefixes=("httpx/",),
        test_prefix="tests/",
        python_roots=(".",),
        pytest_args=("-o", "addopts=", "-p", "anyio.pytest_plugin"),
    ),
    "fastapi/fastapi": RepoProfile(
        repo="fastapi/fastapi",
        source_prefix="fastapi/",
        allowed_prefixes=("fastapi/",),
        test_prefix="tests/",
        python_roots=(".",),
        pytest_args=(
            "-o",
            "addopts=",
            "-p",
            "anyio.pytest_plugin",
            "-W",
            "default::pytest.PytestConfigWarning",
        ),
    ),
    "textualize/rich": RepoProfile(
        repo="textualize/rich",
        source_prefix="rich/",
        allowed_prefixes=("rich/",),
        test_prefix="tests/",
        python_roots=(".",),
    ),
    "tobymao/sqlglot": RepoProfile(
        repo="tobymao/sqlglot",
        source_prefix="sqlglot/",
        allowed_prefixes=("sqlglot/",),
        test_prefix="tests/",
        python_roots=(".",),
    ),
    "marimo-team/marimo": RepoProfile(
        repo="marimo-team/marimo",
        source_prefix="marimo/",
        allowed_prefixes=("marimo/",),
        test_prefix="tests/",
        python_roots=(".",),
        include_support_files=True,
        pytest_args=(
            "-p",
            "pytest_asyncio.plugin",
            "-W",
            "default::pytest.PytestConfigWarning",
        ),
    ),
    "pydantic/pydantic-ai": RepoProfile(
        repo="pydantic/pydantic-ai",
        source_prefix="pydantic_ai_slim/pydantic_ai/",
        allowed_prefixes=("pydantic_ai_slim/pydantic_ai/",),
        alt_source_prefixes=(
            "src/pydantic_ai_harness/",
            "pydantic_graph/",
            "pydantic_evals/",
        ),
        test_prefix="tests/",
        skipped_test_prefixes=(
            "tests/harness/render/",
            "tests/harness/e2b/",
            "tests/harness/daytona/",
            "tests/durable_exec/temporal/",
        ),
        include_support_files=True,
        python_roots=(
            "pydantic_ai_slim",
            "pydantic_graph",
            "pydantic_ai_harness",
            "src/pydantic_ai_harness",
            "pydantic_evals",
            ".",
        ),
        pytest_args=(
            "-o",
            "addopts=",
            "-o",
            "anyio_mode=auto",
            "-p",
            "anyio.pytest_plugin",
            "-p",
            "pytest_mock",
            "-W",
            "default::pytest.PytestUnknownMarkWarning",
        ),
    ),
    "openai/openai-agents-python": RepoProfile(
        repo="openai/openai-agents-python",
        source_prefix="src/agents/",
        allowed_prefixes=("src/agents/",),
        test_prefix="tests/",
        include_support_files=True,
        python_roots=("src", "."),
        pytest_args=(
            "-o",
            "addopts=",
            "-o",
            "asyncio_mode=auto",
            "-p",
            "pytest_asyncio.plugin",
            "-p",
            "pytest_mock",
            "-W",
            "default::pytest.PytestUnknownMarkWarning",
        ),
    ),
    "langchain-ai/langgraph": RepoProfile(
        repo="langchain-ai/langgraph",
        source_prefix="libs/langgraph/langgraph/",
        allowed_prefixes=("libs/langgraph/langgraph/",),
        test_prefix="libs/langgraph/tests/",
        include_support_files=True,
        python_roots=("libs/langgraph", "."),
        pytest_args=(
            "-o",
            "addopts=",
            "-p",
            "anyio.pytest_plugin",
            "-p",
            "pytest_asyncio.plugin",
            "-p",
            "pytest_mock",
            "-W",
            "default::pytest.PytestUnknownMarkWarning",
        ),
    ),
}


def load_repo_profiles(path: Path | None = None) -> dict[str, RepoProfile]:
    """Load default repository profiles, optionally merged with a JSON file."""
    profiles = dict(DEFAULT_REPO_PROFILES)
    if path is not None and path.is_file():
        raw = json.loads(path.read_text(encoding="utf-8"))
        entries = raw.get("repositories", raw) if isinstance(raw, dict) else raw
        if isinstance(entries, dict):
            entries = [
                {"repo": repo_name, **cfg}
                for repo_name, cfg in entries.items()
            ]
        for item in entries:
            prof = RepoProfile.from_dict(item)
            profiles[prof.repo] = prof
    return profiles


@dataclass
class EngineConfig:
    """Top-level configuration for authoring, supervision, verification, and trials."""

    language: str = "en"
    author_model: str = "gpt-4.1"
    review_model: str = "gpt-4.1"
    probe_model: str = "gpt-4.1"
    redteam_model: str = "gpt-4.1"
    arbitrator_model: str = "gpt-4.1"
    reasoning_effort: str = "high"

    enable_precalibrate: bool = True
    enable_authoring: bool = True
    enable_blind_probe: bool = True
    enable_redteam: bool = True
    enable_arbitrator: bool = True
    enable_pitfall_memory: bool = True
    strict_mutant: bool = False
    max_review_revisions: int = 3
    max_author_reworks: int = 2

    # Difficulty floor defaults
    min_code_files: int = 2
    min_code_changes: int = 30
    min_single_file_changes: int = 60
    min_test_changes: int = 20

    # Runtime limits
    llm_timeout_sec: int = 240
    verify_timeout_sec: int = 180
    trial_timeout_sec: int = 900

    # Repository profiles
    repo_profiles: dict[str, RepoProfile] = field(
        default_factory=lambda: dict(DEFAULT_REPO_PROFILES)
    )

    @classmethod
    def from_env(cls, profiles_path: Path | None = None) -> EngineConfig:
        default_model = os.environ.get("STOICEVAL_MODEL", "gpt-4.1")
        lang = os.environ.get("STOICEVAL_LANG", "en").strip().lower()
        if lang not in {"en", "zh"}:
            lang = "en"
        return cls(
            language=lang,
            author_model=os.environ.get("STOICEVAL_AUTHOR_MODEL", default_model),
            review_model=os.environ.get("STOICEVAL_REVIEW_MODEL", default_model),
            probe_model=os.environ.get("STOICEVAL_PROBE_MODEL", default_model),
            redteam_model=os.environ.get("STOICEVAL_REDTEAM_MODEL", default_model),
            arbitrator_model=os.environ.get("STOICEVAL_ARBITRATOR_MODEL", default_model),
            reasoning_effort=os.environ.get("STOICEVAL_REASONING_EFFORT", "high"),
            enable_precalibrate=_env_bool("STOICEVAL_PRECALIBRATE", True),
            enable_authoring=_env_bool("STOICEVAL_ENABLE_AUTHORING", True),
            enable_blind_probe=_env_bool("STOICEVAL_BLIND_PROBE", True),
            enable_redteam=_env_bool("STOICEVAL_REDTEAM_MUTANT", True),
            enable_arbitrator=_env_bool("STOICEVAL_TRIAL_ARBITRATOR", True),
            enable_pitfall_memory=_env_bool("STOICEVAL_PITFALL_MEMORY", True),
            strict_mutant=_env_bool("STOICEVAL_STRICT_MUTANT", False),
            min_code_files=_env_int("STOICEVAL_MIN_CODE_FILES", 2),
            min_code_changes=_env_int("STOICEVAL_MIN_CODE_CHANGES", 30),
            min_single_file_changes=_env_int("STOICEVAL_MIN_SINGLE_FILE_CHANGES", 60),
            min_test_changes=_env_int("STOICEVAL_MIN_TEST_CHANGES", 20),
            llm_timeout_sec=_env_int("STOICEVAL_LLM_TIMEOUT_SEC", 240),
            verify_timeout_sec=_env_int("STOICEVAL_VERIFY_TIMEOUT_SEC", 180),
            trial_timeout_sec=_env_int("STOICEVAL_TRIAL_TIMEOUT_SEC", 900),
            repo_profiles=load_repo_profiles(profiles_path),
        )
