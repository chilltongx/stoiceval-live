"""Typed configuration and multi-language repository profiles for stoiceval-live."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import re
from typing import Any

IGNORED_NON_CODE_SUFFIXES: frozenset[str] = frozenset(
    {
        ".md",
        ".mdx",
        ".rst",
        ".txt",
        ".png",
        ".jpg",
        ".jpeg",
        ".gif",
        ".svg",
        ".ico",
        ".webp",
        ".pdf",
        ".lock",
        ".map",
        ".pyc",
        ".pyo",
        ".whl",
        ".snap",
        ".woff",
        ".woff2",
        ".ttf",
        ".eot",
    }
)

DEFAULT_EXCLUDED_SOURCE_GLOBS: tuple[str, ...] = (
    "tests/**",
    "test/**",
    "**/tests/**",
    "**/test/**",
    "docs/**",
    "examples/**",
    "scripts/**",
    "benchmarks/**",
    ".github/**",
)

VALID_REVIEW_DEPTHS: tuple[str, ...] = ("auto", "quick", "standard", "deep")

DEFAULT_SENSITIVE_PATH_GLOBS: tuple[str, ...] = (
    ".github/workflows/**",
    "**/auth/**",
    "**/security/**",
    "**/billing/**",
    "**/updater/**",
    "**/*.cu",
    "**/*.cuh",
)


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


def _glob_to_regex(pattern: str) -> re.Pattern[str]:
    """Compile a POSIX glob pattern with `**` support into a full-match regex."""
    norm = pattern.lstrip("./")
    parts: list[str] = ["^"]
    idx = 0
    length = len(norm)
    while idx < length:
        if norm[idx : idx + 3] == "**/":
            parts.append("(?:.*/)?")
            idx += 3
        elif norm[idx : idx + 2] == "**":
            parts.append(".*")
            idx += 2
        elif norm[idx] == "*":
            parts.append("[^/]*")
            idx += 1
        elif norm[idx] == "?":
            parts.append("[^/]")
            idx += 1
        else:
            parts.append(re.escape(norm[idx]))
            idx += 1
    parts.append("$")
    return re.compile("".join(parts))


def matches_glob(path: str, pattern: str) -> bool:
    """Return True if POSIX `path` matches `pattern` (supports `*`, `?`, `**`)."""
    norm_path = path.lstrip("./")
    return bool(_glob_to_regex(pattern).match(norm_path))


def matches_any_glob(path: str, patterns: tuple[str, ...] | list[str]) -> bool:
    return any(matches_glob(path, pat) for pat in patterns if pat)


@dataclass(frozen=True)
class RepoProfile:
    """Layout, multi-language runner, and runtime settings for a monitored repository."""

    repo: str
    source_prefix: str
    allowed_prefixes: tuple[str, ...]
    test_prefix: str
    runner: str = "pytest"
    source_globs: tuple[str, ...] = ()
    excluded_source_globs: tuple[str, ...] = DEFAULT_EXCLUDED_SOURCE_GLOBS
    source_suffixes: tuple[str, ...] | None = None
    test_suffixes: tuple[str, ...] = ()
    build_cmd: tuple[str, ...] = ()
    python_roots: tuple[str, ...] = (".",)
    pytest_args: tuple[str, ...] = ()
    alt_source_prefixes: tuple[str, ...] = ()
    skipped_test_prefixes: tuple[str, ...] = ()
    support_file_suffixes: tuple[str, ...] = (".py", ".yaml", ".yml", ".json")
    include_support_files: bool = False
    docker_image: str | None = None
    python_executable: str | None = None
    test_executable: str | None = None
    timeout_sec: int = 180
    hardware: str = "cpu"
    review_depth: str = "auto"
    sensitive_path_globs: tuple[str, ...] = ()
    skip_review_globs: tuple[str, ...] = ()
    review_guidelines: str = ""
    review_guidelines_path: str | None = None
    max_nits: int = 2

    def effective_source_globs(self) -> tuple[str, ...]:
        if self.source_globs:
            return self.source_globs
        prefixes = self.allowed_prefixes or (self.source_prefix,)
        return tuple(p.rstrip("/") + "/**" if p not in ("", ".") else "**" for p in prefixes)

    def matches_test_path(self, path: str) -> bool:
        if self.skipped_test_prefixes and path.startswith(self.skipped_test_prefixes):
            return False
        if self.test_suffixes:
            if self.test_prefix and self.test_prefix != "." and not path.startswith(self.test_prefix):
                return False
            return path.endswith(self.test_suffixes)
        from stoiceval_live.runtime.runners import get_runner

        return get_runner(self.runner).is_test_file(path, self.test_prefix)

    def is_source_file(
        self,
        path: str,
        *,
        allowed_globs: tuple[str, ...] | None = None,
    ) -> bool:
        """Return True if `path` is an eligible non-test implementation file (multi-language)."""
        norm = path.lstrip("./")
        if self.matches_test_path(norm):
            return False
        if matches_any_glob(norm, self.excluded_source_globs):
            return False
        lower = norm.lower()
        if any(lower.endswith(suf) for suf in IGNORED_NON_CODE_SUFFIXES):
            return False
        if self.source_suffixes is not None:
            if not any(lower.endswith(suf.lower()) for suf in self.source_suffixes):
                return False
        globs = allowed_globs if allowed_globs is not None else self.effective_source_globs()
        return matches_any_glob(norm, globs)

    def to_dict(self) -> dict[str, Any]:
        return {
            "repo": self.repo,
            "source_prefix": self.source_prefix,
            "allowed_prefixes": list(self.allowed_prefixes),
            "test_prefix": self.test_prefix,
            "runner": self.runner,
            "source_globs": list(self.source_globs),
            "excluded_source_globs": list(self.excluded_source_globs),
            "source_suffixes": list(self.source_suffixes) if self.source_suffixes is not None else None,
            "test_suffixes": list(self.test_suffixes),
            "build_cmd": list(self.build_cmd),
            "python_roots": list(self.python_roots),
            "pytest_args": list(self.pytest_args),
            "alt_source_prefixes": list(self.alt_source_prefixes),
            "skipped_test_prefixes": list(self.skipped_test_prefixes),
            "support_file_suffixes": list(self.support_file_suffixes),
            "include_support_files": self.include_support_files,
            "docker_image": self.docker_image,
            "python_executable": self.python_executable,
            "test_executable": self.test_executable,
            "timeout_sec": self.timeout_sec,
            "hardware": self.hardware,
            "review_depth": self.review_depth,
            "sensitive_path_globs": list(self.sensitive_path_globs),
            "skip_review_globs": list(self.skip_review_globs),
            "review_guidelines": self.review_guidelines,
            "review_guidelines_path": self.review_guidelines_path,
            "max_nits": self.max_nits,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RepoProfile:
        repo = str(data["repo"]).strip().lower()
        source_prefix = str(data["source_prefix"])
        allowed = tuple(data.get("allowed_prefixes") or (source_prefix,))
        raw_suffixes = data.get("source_suffixes")
        source_suffixes = tuple(raw_suffixes) if raw_suffixes is not None else None
        raw_excluded = data.get("excluded_source_globs")
        excluded = (
            tuple(raw_excluded) if raw_excluded is not None else DEFAULT_EXCLUDED_SOURCE_GLOBS
        )
        raw_depth = str(data.get("review_depth", "auto")).strip().lower()
        review_depth = raw_depth if raw_depth in VALID_REVIEW_DEPTHS else "auto"
        raw_guidelines_path = data.get("review_guidelines_path")
        return cls(
            repo=repo,
            source_prefix=source_prefix,
            allowed_prefixes=allowed,
            test_prefix=str(data.get("test_prefix", "tests/")),
            runner=str(data.get("runner", "pytest")),
            source_globs=tuple(data.get("source_globs") or ()),
            excluded_source_globs=excluded,
            source_suffixes=source_suffixes,
            test_suffixes=tuple(data.get("test_suffixes") or ()),
            build_cmd=tuple(data.get("build_cmd") or ()),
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
            test_executable=data.get("test_executable"),
            timeout_sec=int(data.get("timeout_sec", 180)),
            hardware=str(data.get("hardware", "cpu")),
            review_depth=review_depth,
            sensitive_path_globs=tuple(data.get("sensitive_path_globs") or ()),
            skip_review_globs=tuple(data.get("skip_review_globs") or ()),
            review_guidelines=str(data.get("review_guidelines") or ""),
            review_guidelines_path=str(raw_guidelines_path) if raw_guidelines_path else None,
            max_nits=max(0, int(data.get("max_nits", 2))),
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
        allowed_prefixes=("marimo/", "frontend/src/"),
        source_globs=("marimo/**", "frontend/src/**"),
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
    # High-complexity systems, compiler, distributed, and multi-language repositories
    "vllm-project/vllm": RepoProfile(
        repo="vllm-project/vllm",
        source_prefix="vllm/",
        allowed_prefixes=("vllm/", "csrc/"),
        source_globs=("vllm/**", "csrc/**"),
        test_prefix="tests/",
        python_roots=(".",),
        include_support_files=True,
        timeout_sec=300,
    ),
    "pola-rs/polars": RepoProfile(
        repo="pola-rs/polars",
        source_prefix="py-polars/src/polars/",
        allowed_prefixes=("py-polars/src/polars/", "crates/"),
        source_globs=("py-polars/src/polars/**", "crates/**"),
        test_prefix="py-polars/tests/",
        build_cmd=("maturin", "develop", "--offline"),
        python_roots=("py-polars/src", "."),
        include_support_files=True,
        timeout_sec=300,
    ),
    "astral-sh/ruff": RepoProfile(
        repo="astral-sh/ruff",
        source_prefix="crates/",
        allowed_prefixes=("crates/",),
        source_globs=("crates/**",),
        test_prefix="crates/",
        runner="cargo-nextest",
        excluded_source_globs=(
            "docs/**",
            "scripts/**",
            ".github/**",
            "**/resources/test/**",
            "**/snapshots/**",
        ),
        timeout_sec=300,
    ),
    "ray-project/ray": RepoProfile(
        repo="ray-project/ray",
        source_prefix="python/ray/",
        allowed_prefixes=("python/ray/", "src/ray/"),
        source_globs=("python/ray/**", "src/ray/**"),
        test_prefix="python/ray/tests/",
        python_roots=("python", "."),
        include_support_files=True,
        timeout_sec=300,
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
    authoring_kb_dir: str | None = None
    enable_anti_overhinting: bool = True
    strict_mutant: bool = True
    max_review_revisions: int = 3
    max_author_reworks: int = 2

    # Multi-agent review panel & risk-tiered depth settings
    enable_multi_agent_review: bool = False
    review_depth: str = "auto"
    review_finder_models: tuple[str, ...] = ()
    review_voter_models: tuple[str, ...] = ()
    review_voter_count: int = 2
    review_voter_quorum: int | None = None
    review_max_workers: int = 3
    review_max_nits: int = 2

    # Difficulty floor defaults
    min_code_files: int = 2
    min_code_changes: int = 30
    min_single_file_changes: int = 60
    min_test_changes: int = 20

    # Generous P2P regression defense & 3-layer selection budgets
    enable_p2p_regression: bool = True
    enable_static_p2p: bool = True
    enable_coverage_p2p: bool = True
    max_p2p_checks: int = 300
    max_p2p_files: int = 40
    p2p_timeout_sec: int = 300
    coverage_index_path: str | None = None

    # Generous Blind Spec-Probe read-only workspace inspection budgets
    probe_max_files: int = 16
    probe_max_file_chars: int = 16000
    probe_max_greps: int = 6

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
        raw_depth = os.environ.get("STOICEVAL_REVIEW_DEPTH", "auto").strip().lower()
        review_depth = raw_depth if raw_depth in VALID_REVIEW_DEPTHS else "auto"
        finder_models = tuple(
            tok.strip()
            for tok in os.environ.get("STOICEVAL_REVIEW_FINDER_MODELS", "").split(",")
            if tok.strip()
        )
        voter_models = tuple(
            tok.strip()
            for tok in os.environ.get("STOICEVAL_REVIEW_VOTER_MODELS", "").split(",")
            if tok.strip()
        )
        raw_quorum = os.environ.get("STOICEVAL_REVIEW_VOTER_QUORUM", "").strip()
        voter_quorum: int | None = None
        if raw_quorum:
            try:
                parsed_q = int(raw_quorum)
                if parsed_q > 0:
                    voter_quorum = parsed_q
            except ValueError:
                voter_quorum = None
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
            authoring_kb_dir=os.environ.get("STOICEVAL_AUTHORING_KB") or None,
            enable_anti_overhinting=_env_bool("STOICEVAL_ANTI_OVERHINTING", True),
            strict_mutant=_env_bool("STOICEVAL_STRICT_MUTANT", True),
            enable_multi_agent_review=_env_bool("STOICEVAL_MULTI_AGENT_REVIEW", False),
            review_depth=review_depth,
            review_finder_models=finder_models,
            review_voter_models=voter_models,
            review_voter_count=max(1, _env_int("STOICEVAL_REVIEW_VOTER_COUNT", 2)),
            review_voter_quorum=voter_quorum,
            review_max_workers=max(1, _env_int("STOICEVAL_REVIEW_MAX_WORKERS", 3)),
            review_max_nits=max(0, _env_int("STOICEVAL_REVIEW_MAX_NITS", 2)),
            min_code_files=_env_int("STOICEVAL_MIN_CODE_FILES", 2),
            min_code_changes=_env_int("STOICEVAL_MIN_CODE_CHANGES", 30),
            min_single_file_changes=_env_int("STOICEVAL_MIN_SINGLE_FILE_CHANGES", 60),
            min_test_changes=_env_int("STOICEVAL_MIN_TEST_CHANGES", 20),
            enable_p2p_regression=_env_bool("STOICEVAL_ENABLE_P2P_REGRESSION", True),
            enable_static_p2p=_env_bool("STOICEVAL_ENABLE_STATIC_P2P", True),
            enable_coverage_p2p=_env_bool("STOICEVAL_ENABLE_COVERAGE_P2P", True),
            max_p2p_checks=_env_int("STOICEVAL_MAX_P2P_CHECKS", 300),
            max_p2p_files=_env_int("STOICEVAL_MAX_P2P_FILES", 40),
            p2p_timeout_sec=_env_int("STOICEVAL_P2P_TIMEOUT_SEC", 300),
            coverage_index_path=os.environ.get("STOICEVAL_COVERAGE_INDEX") or None,
            probe_max_files=_env_int("STOICEVAL_PROBE_MAX_FILES", 16),
            probe_max_file_chars=_env_int("STOICEVAL_PROBE_MAX_FILE_CHARS", 16000),
            probe_max_greps=_env_int("STOICEVAL_PROBE_MAX_GREPS", 6),
            llm_timeout_sec=_env_int("STOICEVAL_LLM_TIMEOUT_SEC", 240),
            verify_timeout_sec=_env_int("STOICEVAL_VERIFY_TIMEOUT_SEC", 180),
            trial_timeout_sec=_env_int("STOICEVAL_TRIAL_TIMEOUT_SEC", 900),
            repo_profiles=load_repo_profiles(profiles_path),
        )
