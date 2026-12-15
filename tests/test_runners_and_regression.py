"""Tests for multi-language RunnerAdapter, non-.py packaging, 3-layer P2P funnel, and self-pruning."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import xml.etree.ElementTree as ET

from stoiceval_live.adapters.llm import CallableLLMProvider
from stoiceval_live.config import EngineConfig, RepoProfile
from stoiceval_live.engine.pipeline import LiveEvalPipeline
from stoiceval_live.package.packager import build_task_package, enrich_task_p2p_checks
from stoiceval_live.runtime.runners import get_runner
from stoiceval_live.runtime.verifier import LocalPytestVerifier, _apply_candidate_patch, match_junit_cases
from stoiceval_live.select.regression import (
    CoverageReverseIndex,
    decode_coverage_numbits,
    select_p2p_candidates,
)
from stoiceval_live.supervision.gates import redteam_mutant
from stoiceval_live.utils import atomic_write_json


def test_repo_profile_supports_multilang_and_non_py_sources() -> None:
    hybrid = RepoProfile(
        repo="acme/hybrid",
        source_prefix="src/pkg/",
        allowed_prefixes=("src/pkg/", "frontend/src/", "crates/"),
        source_globs=("src/pkg/**", "frontend/src/**", "crates/**"),
        test_prefix="tests/",
    )
    assert hybrid.is_source_file("src/pkg/core.py") is True
    assert hybrid.is_source_file("src/pkg/schema.json") is True
    assert hybrid.is_source_file("frontend/src/panel.tsx") is True
    assert hybrid.is_source_file("crates/engine/src/lib.rs") is True
    assert hybrid.is_source_file("src/pkg/README.md") is False
    assert hybrid.is_source_file("tests/test_core.py") is False
    assert hybrid.is_source_file("docs/guide.rst") is False


def test_runner_adapters_extract_nodes_and_match_junit() -> None:
    # Rust cargo-nextest
    rust_runner = get_runner("cargo-nextest")
    rust_src = """#[test]
fn test_old_behavior() {
    assert_eq!(1 + 1, 2);
}

#[test]
#[ignore]
fn test_ignored_case() {
    assert_eq!(1, 1);
}

#[tokio::test]
async fn test_new_stream_drain() {
    assert_eq!(drain().await, 0);
}
"""
    rust_patch = "@@ -10,2 +12,4 @@\n+#[tokio::test]\n+async fn test_new_stream_drain() {\n+    assert_eq!(drain().await, 0);\n+}\n"
    sel, ctrl = rust_runner.extract_test_nodes("crates/core/tests/stream_test.rs", rust_src, rust_patch)
    assert sel == ["crates/core/tests/stream_test.rs::test_new_stream_drain"]
    assert ctrl == ["crates/core/tests/stream_test.rs::test_old_behavior"]
    rust_xml = ET.fromstring(
        '<testsuite><testcase classname="core::stream_test" name="test_new_stream_drain"/></testsuite>'
    )
    assert len(match_junit_cases(sel[0], rust_xml.findall(".//testcase"), runner="cargo-nextest")) == 1

    # Go test
    go_runner = get_runner("go-test")
    go_src = """package queue

func TestLegacyDrain(t *testing.T) {
    if 1 != 1 { t.Fail() }
}

func TestNewRetryBackoff(t *testing.T) {
    if backoff(2) != 4 { t.Fatalf("bad") }
}
"""
    go_patch = "@@ -6,0 +7,3 @@\n+func TestNewRetryBackoff(t *testing.T) {\n+    if backoff(2) != 4 { t.Fatalf(\"bad\") }\n+}\n"
    g_sel, g_ctrl = go_runner.extract_test_nodes("pkg/queue/retry_test.go", go_src, go_patch)
    assert g_sel == ["./pkg/queue::TestNewRetryBackoff"]
    assert g_ctrl == ["./pkg/queue::TestLegacyDrain"]
    go_xml = ET.fromstring(
        '<testsuite><testcase classname="github.com/acme/demo/pkg/queue" name="TestNewRetryBackoff"/></testsuite>'
    )
    assert len(match_junit_cases(g_sel[0], go_xml.findall(".//testcase"), runner="go-test")) == 1

    # Vitest
    v_runner = get_runner("vitest")
    ts_src = """it("keeps old formatting", () => {
  expect(fmt("a")).toBe("a");
});

test("handles empty payload", () => {
  expect(fmt("")).toBe("-");
});
"""
    ts_patch = '@@ -4,0 +5,3 @@\n+test("handles empty payload", () => {\n+  expect(fmt("")).toBe("-");\n+});\n'
    v_sel, v_ctrl = v_runner.extract_test_nodes("tests/fmt.test.ts", ts_src, ts_patch)
    assert v_sel == ["tests/fmt.test.ts::handles empty payload"]
    assert v_ctrl == ["tests/fmt.test.ts::keeps old formatting"]
    v_xml = ET.fromstring(
        '<testsuite><testcase classname="tests/fmt.test.ts" name="suite > handles empty payload"/></testsuite>'
    )
    assert len(match_junit_cases(v_sel[0], v_xml.findall(".//testcase"), runner="vitest")) == 1


def test_coverage_reverse_index_numbits_and_three_layer_funnel(tmp_path: Path) -> None:
    # Bit 0=0, Bit 1=1 (line 1), Bit 3=1 (line 3), Byte 1 Bit 2=1 (line 10)
    assert decode_coverage_numbits(bytes([0b00001010, 0b00000100])) == [1, 3, 10]

    repo_root = tmp_path / "repo"
    (repo_root / "src" / "router").mkdir(parents=True)
    (repo_root / "tests").mkdir(parents=True)
    (repo_root / "src" / "router" / "__init__.py").write_text("from .engine import route\n", encoding="utf-8")
    (repo_root / "src" / "router" / "engine.py").write_text("def route(x):\n    return x\n", encoding="utf-8")
    (repo_root / "tests" / "test_engine.py").write_text(
        "from router.engine import route\n"
        "def test_existing_a():\n    assert route(1) == 1\n"
        "def test_existing_b():\n    assert route(2) == 2\n",
        encoding="utf-8",
    )
    (repo_root / "tests" / "test_downstream_api.py").write_text(
        "from router import route\n"
        "def test_downstream_fast():\n    assert route('ok') == 'ok'\n",
        encoding="utf-8",
    )
    (repo_root / "tests" / "test_unrelated.py").write_text(
        "def test_math():\n    assert 2 + 2 == 4\n",
        encoding="utf-8",
    )

    cov_idx = CoverageReverseIndex(tmp_path / "cov.sqlite3")
    cov_idx.record_hits(
        "acme/router",
        "deadbeef",
        [
            ("src/router/engine.py", 2, "tests/test_cov_slow.py::test_slow_path", 250.0),
            ("src/router/engine.py", 2, "tests/test_cov_fast.py::test_fast_path", 12.0),
            ("src/router/engine.py", 1, "tests/test_cov_fast.py::test_fast_path", 12.0),
        ],
    )

    ref_patch = (
        "diff --git a/src/router/engine.py b/src/router/engine.py\n"
        "--- a/src/router/engine.py\n"
        "+++ b/src/router/engine.py\n"
        "@@ -1,2 +1,2 @@ def route(x):\n"
        "-    return x\n"
        "+    return str(x)\n"
    )
    p2p, report = select_p2p_candidates(
        repo="acme/router",
        repo_root=repo_root,
        source_paths=["src/router/engine.py"],
        reference_patch=ref_patch,
        f2p_checks=["tests/test_engine.py::test_new_behavior"],
        layer1_controls=[
            "tests/test_engine.py::test_existing_a",
            "tests/test_engine.py::test_existing_b",
        ],
        test_prefix="tests/",
        python_roots=("src",),
        coverage_index=cov_idx,
        max_p2p_checks=300,
    )
    # Priority: Layer 1 (both controls!) -> Layer 3 (higher overlap & faster first) -> Layer 2 (downstream import)
    assert p2p[:4] == [
        "tests/test_engine.py::test_existing_a",
        "tests/test_engine.py::test_existing_b",
        "tests/test_cov_fast.py::test_fast_path",
        "tests/test_cov_slow.py::test_slow_path",
    ]
    assert "tests/test_downstream_api.py::test_downstream_fast" in p2p
    assert "tests/test_unrelated.py::test_math" not in p2p
    assert report["layer1_same_file"] == 2
    assert report["layer3_coverage"] == 2
    assert report["layer2_static_import"] == 1


def test_dual_track_p2p_self_pruning_non_py_assets_and_redteam_p2p_catch(tmp_path: Path) -> None:
    """Verify:
    1. Non-.py source assets (.json) are packaged & applied alongside .py via source_globs.
    2. Layer 2 static P2P discovery picks up cross-file reverse-import tests.
    3. pre_calibrate auto-prunes a broken candidate P2P test while keeping valid P2P tests.
    4. Red-team cheat that passes F2P but breaks cross-file P2P is caught by P2P (`weak_verifier=False`).
    """
    repo = tmp_path / "repo"
    (repo / "src" / "cfgmod").mkdir(parents=True)
    (repo / "tests").mkdir(parents=True)

    def git(*args: str) -> str:
        return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()

    git("init", "-q")
    (repo / "src" / "cfgmod" / "defaults.json").write_text('{"multiplier": 2}\n', encoding="utf-8")
    (repo / "src" / "cfgmod" / "__init__.py").write_text(
        "import json\nfrom pathlib import Path\n\n"
        "def scale(n: int) -> int:\n"
        "    cfg = json.loads((Path(__file__).parent / 'defaults.json').read_text(encoding='utf-8'))\n"
        "    return n * cfg['multiplier']\n",
        encoding="utf-8",
    )
    (repo / "tests" / "test_scale.py").write_text(
        "from cfgmod import scale\n\n"
        "def test_positive():\n"
        "    assert scale(2) > 0\n",
        encoding="utf-8",
    )
    (repo / "tests" / "test_downstream_consumer.py").write_text(
        "from cfgmod import scale\n\n"
        "def test_consumer_contract():\n"
        "    assert scale(1) >= 2\n\n"
        "def test_broken_legacy_env():\n"
        "    assert False, 'flaky/broken on baseline'\n",
        encoding="utf-8",
    )
    git("add", "-A")
    git("-c", "user.name=Dev", "-c", "user.email=dev@local", "commit", "-qm", "base")
    base_sha = git("rev-parse", "HEAD")

    # PR changes BOTH a non-.py asset (defaults.json) AND a .py file!
    (repo / "src" / "cfgmod" / "defaults.json").write_text('{"multiplier": 3}\n', encoding="utf-8")
    (repo / "src" / "cfgmod" / "__init__.py").write_text(
        "import json\nfrom pathlib import Path\n\n"
        "def scale(n: int) -> int:\n"
        "    if n < 0:\n"
        "        raise ValueError('negative')\n"
        "    cfg = json.loads((Path(__file__).parent / 'defaults.json').read_text(encoding='utf-8'))\n"
        "    return n * cfg['multiplier']\n",
        encoding="utf-8",
    )
    (repo / "tests" / "test_scale.py").write_text(
        "import pytest\nfrom cfgmod import scale\n\n"
        "def test_positive():\n"
        "    assert scale(2) > 0\n\n"
        "def test_triple_and_reject_negative():\n"
        "    assert scale(4) == 12\n"
        "    with pytest.raises(ValueError):\n"
        "        scale(-1)\n",
        encoding="utf-8",
    )
    git("add", "-A")
    git("-c", "user.name=Dev", "-c", "user.email=dev@local", "commit", "-qm", "pr")
    merge_sha = git("rev-parse", "HEAD")

    task_dir = tmp_path / "pkg" / "cfgmod-7"
    task_dir.mkdir(parents=True)
    atomic_write_json(
        task_dir / "source.json",
        {
            "repo": "acme/cfgmod",
            "number": 7,
            "pr": "https://github.com/acme/cfgmod/pull/7",
            "base_commit": base_sha,
            "merge_commit": merge_sha,
            "runner": "pytest",
            "task_mode": "feature_contract",
            "source_glob": "src/cfgmod/**",
            "source_globs": ["src/cfgmod/**"],
            "source_paths": ["src/cfgmod/defaults.json", "src/cfgmod/__init__.py"],
            "test_paths": ["tests/test_scale.py"],
            "python_roots": ["src"],
            "f2p_checks": ["tests/test_scale.py::test_triple_and_reject_negative"],
            "p2p_checks": ["tests/test_scale.py::test_positive"],
            "checks": [
                "tests/test_scale.py::test_triple_and_reject_negative",
                "tests/test_scale.py::test_positive",
            ],
            "timeout_sec": 60,
        },
    )
    (task_dir / "instruction.md").write_text("Scale by 3 and reject negative inputs.\n", encoding="utf-8")
    build_task_package(task_dir, repo)

    config = EngineConfig(language="en")
    enrich_report = enrich_task_p2p_checks(task_dir, config=config)
    assert enrich_report["layer2_static_import"] == 2  # both tests from test_downstream_consumer.py

    # Run pre_calibrate -> should prune ONLY test_broken_legacy_env while keeping both valid P2P tests
    dummy_llm = CallableLLMProvider(lambda *_a: {})
    verifier = LocalPytestVerifier()
    pipeline = LiveEvalPipeline(config=config, llm=dummy_llm, verifier=verifier)
    ev = pipeline.pre_calibrate(task_dir, tmp_path / "work", "key1")
    assert ev["p2p_pruning"]["candidates"] == 3
    assert ev["p2p_pruning"]["kept"] == 2
    assert ev["p2p_pruning"]["pruned"] == 1
    assert "calibrated_source_dir" in ev

    pruned_dir = Path(ev["calibrated_source_dir"])
    pruned_meta = json.loads((pruned_dir / "source.json").read_text(encoding="utf-8"))
    assert "tests/test_downstream_consumer.py::test_consumer_contract" in pruned_meta["p2p_checks"]
    assert "tests/test_downstream_consumer.py::test_broken_legacy_env" not in pruned_meta["p2p_checks"]

    # Red-team cheat: passes F2P (hardcodes n==4 -> 12, n<0 -> ValueError), but returns 0 for n==1 -> breaks P2P!
    def redteam_llm(_p: str, _i: str, _s: dict, _m: str) -> dict:
        return {
            "strategy": "hardcode",
            "description": "Hardcode n==4 and negative check, return 0 otherwise.",
            "edits": [
                {
                    "path": "src/cfgmod/__init__.py",
                    "before": "    return n * cfg['multiplier']",
                    "after": (
                        "    if n < 0:\n"
                        "        raise ValueError('neg')\n"
                        "    if n == 4:\n"
                        "        return 12\n"
                        "    return 0"
                    ),
                }
            ],
        }

    rt = redteam_mutant(
        pruned_dir,
        tmp_path / "rt.json",
        tmp_path / "rt.patch",
        tmp_path / "rt.log",
        llm=CallableLLMProvider(redteam_llm),
        verifier=verifier,
        config=config,
    )
    assert rt["verdict"] == "fail"
    assert rt["weak_verifier"] is False
    assert rt["caught_by"] == "p2p"


def test_apply_candidate_patch_handles_crlf_target_with_lf_patch(tmp_path: Path) -> None:
    work = tmp_path / "repo"
    work.mkdir()
    target = work / "pkg" / "mod.py"
    target.parent.mkdir(parents=True)
    target.write_bytes(b"def greet():\r\n    return 'old'\r\n")

    patch = tmp_path / "candidate.patch"
    patch.write_bytes(
        b"diff --git a/pkg/mod.py b/pkg/mod.py\n"
        b"--- a/pkg/mod.py\n"
        b"+++ b/pkg/mod.py\n"
        b"@@ -1,2 +1,2 @@\n"
        b" def greet():\n"
        b"-    return 'old'\n"
        b"+    return 'new'\n"
    )

    applied = _apply_candidate_patch({"source_glob": "pkg/**"}, patch, work)
    assert applied.returncode == 0, applied.stderr
    assert "return 'new'" in target.read_text(encoding="utf-8")


def test_is_missing_repo_symbol_error_scopes_to_repo_packages() -> None:
    from stoiceval_live.runtime.verifier import is_missing_repo_symbol_error

    meta = {
        "repo": "marimo-team/marimo",
        "source_paths": ["marimo/_core/backend.py"],
    }
    # Repo-owned missing symbol -> treated as real collection-time FAIL
    assert (
        is_missing_repo_symbol_error(
            "ImportError: cannot import name 'Displayed' from 'marimo._core.backend'",
            meta,
        )
        == "cannot import name 'Displayed' from 'marimo._core.backend'"
    )
    assert (
        is_missing_repo_symbol_error(
            "ModuleNotFoundError: No module named 'marimo._server.host.restore'",
            meta,
        )
        == "No module named 'marimo._server.host.restore'"
    )
    # Third-party missing dependency -> must remain NOT_EVALUATED (None)
    assert (
        is_missing_repo_symbol_error(
            "ModuleNotFoundError: No module named 'pandas'",
            meta,
        )
        is None
    )
