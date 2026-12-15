"""Track 1 isolation tests use a local CLI or a recorded subprocess, never a model."""

import io
import subprocess
import sys
from types import SimpleNamespace

import pytest

from stoiceval_live.adapters.solver import CommandSolverAdapter
from stoiceval_live.engine.pipeline import _trial_artifacts_match
from stoiceval_live.runtime import offline, verifier
from stoiceval_live.utils import atomic_write_json, sha256_file

PIN = "sha256:" + "2" * 64


def test_commit_is_captured_against_supplied_base(tmp_path):
    work = tmp_path / "work"
    work.mkdir()
    (work / "TASK.md").write_text("task")
    (work / "a.py").write_text("before")
    code = """
from pathlib import Path
import subprocess
Path("a.py").write_text("after")
Path("TASK.md").write_text("changed")
subprocess.run(["git","-c","user.name=test","-c","user.email=a@b.c","commit","-qam","done"], check=True)
"""
    attempt = CommandSolverAdapter("test", [sys.executable, "-c", code]).solve(
        workspace=work, attempt_dir=tmp_path / "attempt"
    )
    assert attempt.exit_code == 0
    diff = attempt.patch_path.read_text()
    assert "+after" in diff and "TASK.md" not in diff
    assert attempt.metadata["isolation"] == "host-cli"


def test_command_without_a_seal_cannot_export_late_workspace(tmp_path):
    work = tmp_path / "work"
    work.mkdir()
    attempted = CommandSolverAdapter(
        "test",
        [
            sys.executable,
            "-c",
            "from pathlib import Path;import time;Path('x.py').write_text('late');time.sleep(3)",
        ],
    ).solve(workspace=work, attempt_dir=tmp_path / "attempt", timeout_sec=0.5)
    assert attempted.timed_out and not attempted.patch_path.read_bytes()


def test_docker_solver_mounts_only_work_and_private_output(tmp_path, monkeypatch):
    work = tmp_path / "work"
    work.mkdir()
    secret = tmp_path / "hidden"
    secret.mkdir()
    monkeypatch.setenv("STOIC_TEST_CANARY", "PRIVATE_CANARY")

    def run(cmd, **kwargs):
        assert "--network=none" in cmd and "--read-only" in cmd
        assert PIN in cmd and "PRIVATE_CANARY" not in str(cmd)
        assert str(secret) not in str(cmd) and cmd[-3:] == ["/work", "/work/TASK.md", "/out"]
        assert [cmd[i + 1] for i, v in enumerate(cmd) if v == "-v"] == [
            f"{work.resolve()}:/work:rw",
            f"{(tmp_path / 'attempt/solver-output').resolve()}:/out:rw",
        ]
        (work / "a.py").write_text("ok")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(offline, "run_pgroup", run)
    monkeypatch.setattr("stoiceval_live.adapters.solver.pin_image", lambda _: PIN)
    a = CommandSolverAdapter(
        "example", ["fake", "{workspace}", "{task_file}", "{attempt_dir}"], docker_image="local"
    )
    res = a.solve(workspace=work, attempt_dir=tmp_path / "attempt")
    assert res.metadata["image"] == PIN and b"ok" in res.patch_path.read_bytes()


def test_timeout_removes_only_the_named_container(tmp_path, monkeypatch):
    work = tmp_path / "work"
    work.mkdir()
    cmd = []
    removals = []

    def stop(args, **kw):
        cmd.extend(args)
        raise subprocess.TimeoutExpired("fake", 1)

    monkeypatch.setattr(offline, "run_pgroup", stop)
    monkeypatch.setattr(offline.subprocess, "run", lambda args, **kw: removals.append(args))
    monkeypatch.setattr(offline.os, "getuid", lambda: 1000)
    with pytest.raises(subprocess.TimeoutExpired):
        offline.run_offline(
            PIN,
            ["true"],
            work=work,
            output=tmp_path / "results",
            env={},
            timeout=1,
            log=io.StringIO(),
        )
    assert removals == [["docker", "rm", "-f", cmd[cmd.index("--name") + 1]]]


def test_image_scope_is_in_verifier_identity(monkeypatch):
    counter = []

    def pin(ref):
        counter.append(ref)
        return PIN if ref == "base" else "sha256:" + "a" * 64

    monkeypatch.setattr(verifier, "pin_image", pin)
    v = verifier.DockerRunnerVerifier(image_by_repo={"o/lib": "base"}, default_image="other")
    assert v.identity_for("o/lib") == v.identity_for("O/lib")
    assert v.identity_for("o/lib") != v.identity_for("other/repo")
    assert counter == ["base", "other"]


def test_grade_log_and_candidate_must_both_match_before_reuse(tmp_path):
    folder = tmp_path / "attempt"
    folder.mkdir()
    patch = folder / "candidate.patch"
    log = folder / "grade.log"
    patch.write_text("patch")
    log.write_text("PASS")
    data = dict(attempt=str(folder), patch_sha256=sha256_file(patch), log_sha256=sha256_file(log))
    atomic_write_json(folder / "result.json", data)
    assert _trial_artifacts_match(data, tmp_path)
    assert not _trial_artifacts_match(data, folder)
    log.write_text("FAIL")
    assert not _trial_artifacts_match(data, tmp_path)
