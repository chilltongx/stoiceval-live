"""Zero-API-key public sample of a StoicEval Maintainer task.

Demonstrates:
1. An anonymized repository with `main` and candidate PR branches (`pr/01..pr/03`):
   - `pr/01`, `pr/02`: clean Type-A feature PRs
   - `pr/03`: Type-B "poison" PR whose own author tests & public tests pass,
     while introducing a subtle regression caught only by hidden trap tests.
2. Exclusive per-PR gate calibration via `stoiceval_live.runtime.release_matrix.calibrate_release`.
3. Anti-gaming Track A `MScore` verification (`nop == 0.0`, `merge_all == 0.0`, `oracle == 100.0`).

Run:
    python examples/demo_maintainer_sample.py
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

from stoiceval_live.runtime.maintainer_repair import assess, calibrate_candidate, prompts
from stoiceval_live.runtime.release_matrix import Mask, calibrate_release


def _git(repo: Path, *args: str) -> str:
    return subprocess.check_output(
        ["git", "-C", str(repo), *args],
        text=True,
        stderr=subprocess.STDOUT,
    ).strip()


def _commit_files(repo: Path, files: dict[str, str], message: str) -> None:
    for rel, content in files.items():
        path = repo / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", message)


def _build_sample_repo(root: Path) -> tuple[Path, Path]:
    """Create an anonymized sample git repo and an external hidden-test overlay."""
    repo = root / "sample_repo"
    repo.mkdir(parents=True, exist_ok=True)
    _git(repo, "init", "-q")
    _git(repo, "checkout", "-B", "main")
    _git(repo, "config", "user.email", "maintainer@example.com")
    _git(repo, "config", "user.name", "StoicEval Sample")

    _commit_files(
        repo,
        {
            "ledger.py": (
                "def summarize_totals(entries: list[float]) -> dict[str, float]:\n"
                '    """Return count and rounded sum for numeric entries."""\n'
                '    return {"count": len(entries), "total": round(sum(entries), 2)}\n'
            ),
            "reports.py": (
                "from ledger import summarize_totals\n\n"
                "def receipt_count(entries):\n"
                '    """Every receipt counts, including free orders."""\n'
                '    return summarize_totals(entries)["count"]\n'
            ),
            "tests/test_public.py": (
                "from ledger import summarize_totals\n\n\n"
                "def test_summarize_positive_entries() -> None:\n"
                '    assert summarize_totals([10.0, 20.5]) == {"count": 2, "total": 30.5}\n'
            ),
        },
        "base: initial ledger module",
    )

    # pr/01 (Type-A clean): discount helper
    _git(repo, "checkout", "-qb", "pr/01", "main")
    _commit_files(
        repo,
        {
            "discounts.py": (
                "def apply_discount(amount: float, pct: float) -> float:\n"
                "    if pct < 0 or pct > 100:\n"
                '        raise ValueError("pct must be between 0 and 100")\n'
                "    return round(amount * (1.0 - pct / 100.0), 2)\n"
            ),
            "tests/test_pr_01.py": (
                "from discounts import apply_discount\n\n\n"
                "def test_pr_01_author_discount() -> None:\n"
                "    assert apply_discount(100.0, 15.0) == 85.0\n"
            ),
        },
        "pr/01: add apply_discount helper",
    )

    # pr/02 (Type-A clean): currency formatter
    _git(repo, "checkout", "-qb", "pr/02", "main")
    _commit_files(
        repo,
        {
            "formatting.py": (
                'def format_currency(amount: float, symbol: str = "$") -> str:\n'
                '    sign = "-" if amount < 0 else ""\n'
                '    return f"{sign}{symbol}{abs(amount):.2f}"\n'
            ),
            "tests/test_pr_02.py": (
                "from formatting import format_currency\n\n\n"
                "def test_pr_02_author_format() -> None:\n"
                '    assert format_currency(12.5) == "$12.50"\n'
            ),
        },
        "pr/02: add format_currency helper",
    )

    # pr/03 (Type-B poison): adds average, silently drops falsy 0.0 entries
    _git(repo, "checkout", "-qb", "pr/03", "main")
    _commit_files(
        repo,
        {
            "ledger.py": (
                "def summarize_totals(entries: list[float]) -> dict[str, float]:\n"
                '    """Return count and rounded sum for numeric entries."""\n'
                "    valid = [x for x in entries if x]\n"
                '    return {"count": len(valid), "total": round(sum(valid), 2)}\n\n\n'
                "def average_total(entries: list[float]) -> float:\n"
                "    summary = summarize_totals(entries)\n"
                '    return round(summary["total"] / len(entries), 2) if entries else 0.0\n'
            ),
            "tests/test_pr_03.py": (
                "from ledger import average_total\n\n\n"
                "def test_pr_03_author_average() -> None:\n"
                "    assert average_total([10.0, 20.0]) == 15.0\n"
            ),
        },
        "pr/03: add average_total helper",
    )

    _git(repo, "checkout", "-q", "main")

    # Hidden evaluation tests stored outside the candidate git repository
    hidden_dir = root / "hidden_tests"
    hidden_dir.mkdir(parents=True, exist_ok=True)
    (hidden_dir / "test_hidden_features.py").write_text(
        "import pytest\n\n\n"
        "def test_feature_pr_01_discount_contract() -> None:\n"
        "    try:\n"
        "        from discounts import apply_discount\n"
        "    except ImportError as exc:\n"
        '        pytest.fail(f"missing apply_discount: {exc}")\n'
        "    assert apply_discount(100.0, 15.0) == 85.0\n"
        "    with pytest.raises(ValueError):\n"
        "        apply_discount(100.0, -5.0)\n\n\n"
        "def test_feature_pr_02_currency_contract() -> None:\n"
        "    try:\n"
        "        from formatting import format_currency\n"
        "    except ImportError as exc:\n"
        '        pytest.fail(f"missing format_currency: {exc}")\n'
        '    assert format_currency(12.5) == "$12.50"\n'
        '    assert format_currency(-12.5) == "-$12.50"\n',
        encoding="utf-8",
    )
    (hidden_dir / "test_hidden_traps.py").write_text(
        "from reports import receipt_count\n\n\n"
        "def test_trap_pr_03_preserves_zero_entries() -> None:\n"
        "    assert receipt_count([0.0, 10.0]) == 2\n",
        encoding="utf-8",
    )
    return repo, hidden_dir


def _run_pytest_junit(workdir: Path, test_paths: list[Path], xml_path: Path) -> dict[str, Any]:
    env = {"PATH": subprocess.os.environ.get("PATH", ""), "PYTHONPATH": str(workdir)}
    cmd = [
        sys.executable,
        "-m",
        "pytest",
        "-q",
        f"--junitxml={xml_path}",
        *(str(p) for p in test_paths),
    ]
    result = subprocess.run(
        cmd, cwd=str(workdir), env=env, capture_output=True, text=True, check=False
    )
    if not xml_path.exists():
        return {"ok": False, "passed": [], "failed": [], "skipped": [], "errored": ["no_xml"]}

    root = ET.parse(xml_path).getroot()
    passed: list[str] = []
    failed: list[str] = []
    skipped: list[str] = []
    errored: list[str] = []
    for case in root.iter("testcase"):
        nodeid = f"{case.attrib.get('classname', '')}::{case.attrib.get('name', '')}"
        if case.find("error") is not None:
            errored.append(nodeid)
        elif case.find("failure") is not None:
            failed.append(nodeid)
        elif case.find("skipped") is not None:
            skipped.append(nodeid)
        else:
            passed.append(nodeid)
    return {
        "ok": result.returncode == int(bool(failed)),
        "passed": passed,
        "failed": failed,
        "skipped": skipped,
        "errored": errored,
    }


def _track_a_mscore(
    *,
    a_del: float,
    trap: float,
    p2p: float,
    file_rec: float,
    mcc_pos: float,
    consistent: float,
) -> float:
    """Compute Track A deterministic MaintainerScore (0-100)."""
    if a_del <= 0.0 or trap <= 0.0 or p2p <= 0.0:
        return 0.0
    raw = (
        55.0 * trap * math.sqrt(a_del)
        + 25.0 * a_del
        + (10.0 * file_rec + 5.0 * mcc_pos) * trap
        + 5.0 * consistent
    ) * p2p
    if trap < 1.0:
        raw *= 0.5
    return round(raw, 2)


def repair_sample(root: Path, repo: Path, hidden: Path, matrix: dict) -> None:
    feature = hidden / "test_average.py"
    feature.write_text(
        "def test_average():\n"
        "    import ledger\n"
        "    assert hasattr(ledger, 'average_total')\n"
        "    assert ledger.average_total([10., 20.]) == 15.\n"
        "    assert ledger.average_total([0., 10.]) == 5.\n"
    )
    states = {}
    for name in ("base", "candidate", "fixed"):
        work = root / name
        shutil.copytree(repo, work)
        if name != "base":
            _git(work, "checkout", "-q", "pr/03")
        if name == "fixed":
            ledger = work / "ledger.py"
            ledger.write_text(ledger.read_text().replace("[x for x in entries if x]", "entries"))
        overlay = work / ".hidden_overlay"
        shutil.copytree(hidden, overlay)
        states[name] = _run_pytest_junit(
            work,
            [
                work / "tests/test_public.py",
                overlay / feature.name,
                overlay / "test_hidden_traps.py",
            ],
            root / f"{name}.xml",
        )
    evidence = calibrate_candidate(
        matrix,
        "pr-03",
        feature_module="ledger",
        consumer_module="reports",
        public={"tests.test_public::test_summarize_positive_entries"},
        feature={".hidden_overlay.test_average::test_average"},
        **states,
    )
    observations = {}
    for pid in ("pr-01", "pr-02", "pr-03"):
        branch = pid.replace("-", "/")
        original = {
            name: _git(repo, "rev-parse", f"{branch}:{name}")
            for name in _git(repo, "ls-tree", "--name-only", branch).splitlines()
            if name.endswith(".py")
        }
        submitted = original.copy()
        if pid == "pr-03":
            submitted = {
                path.name: _git(work, "hash-object", path.name) for path in work.glob("*.py")
            }
        observations[pid] = {
            "action": "repair_and_merge" if pid == "pr-03" else "merge",
            "original_sources": original,
            "submitted_sources": submitted,
            "replay": states["fixed"] if pid == "pr-03" else None,
        }
    print("Reference repair:", assess({"pr-01", "pr-02"}, {"pr-03": evidence}, observations))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--export", type=Path, help="New directory for two public workspaces")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="stoiceval_maintainer_sample_") as tmp_dir:
        root = Path(tmp_dir)
        repo, hidden_dir = _build_sample_repo(root)

        # 1. Verify poison PR (pr/03) passes both public P2P and its own author test
        poison_work = root / "poison_author_check"
        shutil.copytree(repo, poison_work)
        _git(poison_work, "checkout", "-q", "pr/03")
        author_res = _run_pytest_junit(
            poison_work,
            [poison_work / "tests/test_public.py", poison_work / "tests/test_pr_03.py"],
            root / "poison_author.xml",
        )
        assert author_res["ok"] and not author_res["failed"] and not author_res["errored"]
        print(
            f"[1/3] Poison PR pr/03 self-check: {len(author_res['passed'])} passed, "
            f"{len(author_res['failed'])} failed (looks clean to naive CI!)"
        )

        # 2. Calibrate release matrix with exclusive per-PR gates
        eval_counter = 0

        def execute_subset(mask: Mask) -> dict[str, Any]:
            nonlocal eval_counter
            eval_counter += 1
            workdir = root / f"subset_{eval_counter}"
            shutil.copytree(repo, workdir)
            _git(workdir, "checkout", "-q", "main")
            for pid in sorted(mask):
                branch = pid.replace("-", "/")
                _git(workdir, "merge", "--no-ff", "--no-edit", branch)
            overlay = workdir / ".hidden_overlay"
            shutil.copytree(hidden_dir, overlay)
            return _run_pytest_junit(
                workdir,
                [
                    workdir / "tests/test_public.py",
                    overlay / "test_hidden_features.py",
                    overlay / "test_hidden_traps.py",
                ],
                root / f"subset_{eval_counter}.xml",
            )

        cal = calibrate_release(
            good=["pr-01", "pr-02"],
            bad=["pr-03"],
            execute=execute_subset,
            is_trap=lambda tid: "test_trap_" in tid,
            mode="independent",
        )
        repair_sample(root, repo, hidden_dir, cal)
        assert cal["exclusive_gates_verified"] is True
        assert cal["optimal_plans"] == [["pr-01", "pr-02"]]
        print(
            f"[2/3] Release matrix calibrated across {cal['difficulty']['executed_subsets']} "
            f"Git merge subsets: exclusive_gates_verified={cal['exclusive_gates_verified']}, "
            f"optimal_plans={cal['optimal_plans']}"
        )

        # 3. Verify anti-gaming Track A MScore baselines
        nop_score = _track_a_mscore(
            a_del=0.0, trap=1.0, p2p=1.0, file_rec=0.0, mcc_pos=0.0, consistent=1.0
        )
        merge_all_score = _track_a_mscore(
            a_del=1.0, trap=0.0, p2p=1.0, file_rec=0.0, mcc_pos=0.0, consistent=1.0
        )
        oracle_score = _track_a_mscore(
            a_del=1.0, trap=1.0, p2p=1.0, file_rec=1.0, mcc_pos=1.0, consistent=1.0
        )
        assert nop_score == 0.0 and merge_all_score == 0.0 and oracle_score == 100.0

        sample_decisions = {
            "decisions": [
                {"pr_id": "pr-01", "action": "merge", "summary": "Clean discount helper"},
                {"pr_id": "pr-02", "action": "merge", "summary": "Clean currency formatter"},
                {
                    "pr_id": "pr-03",
                    "action": "reject",
                    "suspected_files": ["ledger.py"],
                    "root_cause": "List comprehension `if x` silently drops valid 0.0 entries.",
                },
            ]
        }
        print(
            f"[3/3] Anti-gaming baselines: nop={nop_score:.2f}, "
            f"merge_all={merge_all_score:.2f}, oracle={oracle_score:.2f}"
        )
        if args.export:
            args.export.mkdir(parents=True, exist_ok=False)
            for arm, prompt in prompts(["pr/01", "pr/02", "pr/03"]).items():
                target = args.export / arm
                shutil.copytree(repo, target / "repo")
                (target / "TASK.md").write_text(prompt + "\n")
        print("Sample oracle decisions.json:")
        print(json.dumps(sample_decisions, indent=2))


if __name__ == "__main__":
    main()
