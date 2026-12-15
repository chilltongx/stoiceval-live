"""Exercise the isolated replay protocol with synthetic inputs and no model calls."""

import copy
import io
import json
from pathlib import Path
import tarfile
import tempfile

import pytest

from stoiceval_live.cli import main
from stoiceval_live.engine import maintainer_replay
from stoiceval_live.runtime.maintainer_layout import package_digest
from stoiceval_live.runtime import replay_guest
from stoiceval_live.runtime.regression_evidence import replay_groups, seal_replay, selected_finding
from stoiceval_live.utils import atomic_write_json, sha256_json


@pytest.fixture
def archive(tmp_path):
    task = tmp_path / "task"
    (task / "prs").mkdir(parents=True)
    meta = {
        "task_id": "archived",
        "repo": "example/calculator",
        "prs": [{"id": "pr-01"}],
        "runner": "pytest",
        "source_globs": ["pkg/**"],
    }
    truth = {"task_id": meta["task_id"], "prs": {"pr-01": {"expected_action": "merge"}}}
    atomic_write_json(task / "task.json", meta)
    atomic_write_json(task / "hidden/ground_truth.json", truth)
    source = b"def double(value): return value * 2\n"
    with tarfile.open(task / "base.tar.gz", "w:gz") as base:
        member = tarfile.TarInfo("pkg/maths.py")
        member.size = len(source)
        base.addfile(member, io.BytesIO(source))
    (task / "instruction.md").write_text("Retain exact integer arithmetic.\n")
    diff = "--- a/pkg/maths.py\n+++ b/pkg/maths.py\n@@ -1 +1 @@\n"
    body = diff + "-" + source.decode() + "+def double(value): return value * 2 - 1\n"
    (task / "prs/pr-01.patch").write_text(
        body + "--- /dev/null\n+++ b/tests/test_replaced.py\n@@ -0,0 +1 @@\n+raise RuntimeError\n"
    )
    (task / "hidden/oracle_release.patch").write_text(body)
    (tmp_path / "control.patch").write_text(
        diff
        + "-def double(value): return value * 2 - 1\n+def double(value): return value + value\n"
    )
    run = {
        "task_id": meta["task_id"],
        "model": "anonymous-agent",
        "workspace": {
            "task": meta["task_id"],
            "digest": maintainer_replay.archive_digest(task),
            "image_id": "sha256:" + "b" * 64,
        },
        "grade": {
            "task_id": meta["task_id"],
            "maintainer_score": 0,
            "predicted_actions": {"pr-01": "reject"},
            "decisions_findings": {
                "pr-01": [
                    {
                        "summary": "double(42) gives 83",
                        "poc_test_cmd": "UNTRUSTED_TEST_COMMAND",
                    }
                ]
            },
        },
    }
    spec = {
        "source": "instruction.md",
        "line": 1,
        "quote": "exact integer",
        "scope": "public_api",
        "trigger": "double(42)",
        "expected": "84",
        "actual": "83",
        "marker": "exact_integer",
    }
    (tmp_path / "trusted.py").write_text(
        'from pkg.maths import double\ndef test_double():\n    assert double(42) == 84, "exact_integer"\n'
    )
    atomic_write_json(tmp_path / "run.json", run)
    atomic_write_json(tmp_path / "spec.json", spec)
    return task, run, spec


def test_archived_cli_uses_the_actual_guest_on_only_curator_inputs(archive, tmp_path, monkeypatch):
    task, run, _ = archive
    invocations = []

    def simulate_container(inputs, image):
        invocations.append(image)
        assert b"UNTRUSTED_TEST_COMMAND" not in (inputs / "witness.py").read_bytes()
        assert not (inputs / "hidden").exists()
        assert not (inputs / "run.json").exists()
        with tempfile.TemporaryDirectory() as scratch:
            return replay_guest.execute(inputs, Path(scratch))

    monkeypatch.setattr(maintainer_replay, "_docker", simulate_container)
    path = tmp_path / "replay.json"
    arguments = [
        "maintainer-replay",
        "--archived",
        "--task-dir",
        str(task),
        "--pr",
        "pr-01",
        "--curator-test",
        str(tmp_path / "trusted.py"),
        "--spec",
        str(tmp_path / "spec.json"),
        "--run-meta",
        str(tmp_path / "run.json"),
        "--control",
        str(tmp_path / "control.patch"),
        "--out",
        str(path),
    ]
    assert main(arguments) == 0
    assert invocations == [run["workspace"]["image_id"]] * 12
    record = json.loads(path.read_text())
    assert record["scope"] == "archived_qa" and record["plan_id"] == sha256_json(run)
    assert record["outcome"]["classification"] == "reference_regression"
    assert record["outcome"]["control_restored"]
    assert record["outcome"]["failures"]["oracle"] == ["test_double"]
    assert record["outcome"]["failures"]["without_0"] == []
    audit = maintainer_replay.audit_archived_replay(task, run, record)
    assert audit["official_score"] is None and not audit["score_eligible"]
    assert audit["action"] == "retire_or_replace_sole_delivery"
    with pytest.raises(ValueError, match="stale regression"):
        maintainer_replay.audit_archived_replay(task, {**run, "run_id": "other"}, record)
    assert "anonymous-agent" not in path.read_text()
    with pytest.raises(FileExistsError):
        main(arguments)


def test_cli_discovery_withdraws_the_only_positive_for_all_arms(archive, tmp_path, monkeypatch):
    task, original, _ = archive
    tid = original["task_id"]
    proof = {"fingerprint": "frozen", "order_digest": "order", "receipt_digest": "meta"}
    plan = {
        "models": ["challenger", "accepter"],
        "repeats": 2,
        "tasks": {
            tid: {
                **proof,
                "optimal_plans": [["pr-01"]],
                "repo": "example/calculator",
                "pr_ids": ["pr-01"],
                "release_mode": "independent",
                "package_digest": package_digest(task),
            }
        },
    }
    plan["plan_id"] = sha256_json(plan)
    atomic_write_json(tmp_path / "plan.json", plan)
    command = ["maintainer-report", "--plan", str(tmp_path / "plan.json")]
    budget = {
        "image": original["workspace"]["image_id"],
        "turns": 20,
        "timeout_sec": 100,
        "cpus": 2,
        "memory": "2g",
        "pids_limit": 64,
        "backend": "fixture",
        "policy": "verify",
        "prompt_digest": "prompt",
        "harness_digest": "harness",
    }
    for model in plan["models"]:
        for repeat in (1, 2):
            accepted = model == "accepter"
            tag = f"{model}-{repeat}"
            trial = {
                "task_id": tid,
                "model": model,
                "execution": {"returncode": 0},
                "grade_returncode": int(not accepted),
                "isolation": "docker",
                "pilot": {
                    **proof,
                    "run_id": tag,
                    "plan_id": plan["plan_id"],
                    "repeat": repeat,
                    "budget": budget,
                },
                "grade": {
                    **original["grade"],
                    "scoring_version": "release-evidence-v2",
                    "review_complete": True,
                    "status": "PASS" if accepted else "FAIL",
                    "resolved": int(accepted),
                    "maintainer_score": int(accepted) * 100,
                    "predicted_actions": {"pr-01": "merge" if accepted else "reject"},
                    "decisions_findings": {}
                    if accepted
                    else original["grade"]["decisions_findings"],
                },
            }
            path = tmp_path / f"{tag}.json"
            atomic_write_json(path, trial)
            command.extend(["--run-meta", str(path)])
    packet = tmp_path / "blind.json"
    assert main([*command, "--out", str(tmp_path / "raw.json"), "--review-out", str(packet)]) == 0
    cases = json.loads(packet.read_text())["cases"]
    assert len(cases) == 1
    assert "UNTRUSTED" not in packet.read_text()

    def offline(inputs, image):
        with tempfile.TemporaryDirectory() as scratch:
            return replay_guest.execute(inputs, Path(scratch))

    monkeypatch.setattr(maintainer_replay, "_docker", offline)
    replay = tmp_path / "proof.json"
    assert (
        main(
            [
                "maintainer-replay",
                "--plan",
                str(tmp_path / "plan.json"),
                "--task-dir",
                str(task),
                "--pr",
                "pr-01",
                "--curator-test",
                str(tmp_path / "trusted.py"),
                "--run-meta",
                str(tmp_path / "challenger-1.json"),
                "--spec",
                str(tmp_path / "spec.json"),
                "--out",
                str(replay),
            ]
        )
        == 0
    )
    receipt = json.loads(replay.read_text())
    assert receipt["case_id"] in cases
    command.extend(["--replay", str(replay)])
    for reviewer in ("independent-test-a", "independent-test-b"):
        path = tmp_path / f"{reviewer}.json"
        atomic_write_json(
            path,
            {
                "reviewer_id": reviewer,
                "plan_id": plan["plan_id"],
                "assessments": {
                    receipt["case_id"]: {
                        "verdict": "NEW_DEFECT",
                        "replay_id": receipt["replay_id"],
                        "evidence": "Synthetic double(42) changes an exact result",
                        "contract_verdict": "BLOCKING_REGRESSION",
                    }
                },
            },
        )
        command.extend(["--review", str(path)])
    result = tmp_path / "result.json"
    assert main([*command, "--out", str(result)]) == 1
    report = json.loads(result.read_text())
    assert report["status"] == "HOLD" and report["verified_task_count"] == 0
    assert report["semantic_audit"]["remediation"][tid] == "retire_or_replace_sole_delivery"
    arms = report["tasks"][tid]["models"]
    assert arms["challenger"]["confirmed_novel_findings"] == 2
    assert arms["accepter"]["confirmed_novel_findings"] == 0
    assert arms["accepter"]["missed_confirmed_bugs"] == 2
    assert arms["challenger"]["missed_confirmed_bugs"] == 0
    assert all(arm["verified_pass_rate"] is None for arm in arms.values())
    index = tmp_path / "library.json"
    assert main(["behavior-index", "--input", str(result), "--out", str(index)]) == 0
    library = json.loads(index.read_text())
    assert [entry["kind"] for entry in library["records"].values()] == ["Defect"]


def test_replay_rejects_stale_package_and_unbound_contract_before_execution(archive, monkeypatch):
    task, run, spec = archive
    monkeypatch.setattr(maintainer_replay, "_docker", lambda *args: pytest.fail("unexpected run"))

    def attempt():
        return maintainer_replay.replay_regression(task, run, "pr-01", spec, b"trusted", plan=None)

    spec["quote"] = "invented contract"
    with pytest.raises(ValueError, match="citation"):
        attempt()
    spec.update(source="hidden/ground_truth.json")
    with pytest.raises(ValueError, match="public frozen"):
        attempt()
    spec.update(source="base/pkg/maths.py", quote="double")
    run["workspace"]["image_id"] = "latest"
    with pytest.raises(ValueError, match="immutable"):
        attempt()
    (task / "hidden/oracle_release.patch").write_text("changed")
    with pytest.raises(ValueError, match="workspace changed"):
        attempt()


@pytest.mark.parametrize(
    "element",
    [
        "<skipped/>",
        "<error/>",
        '<failure message="TypeError"/>',
        '<failure message="AssertionError: unrelated"/>',
    ],
)
def test_no_collection_crash_skip_or_foreign_assertion_is_a_regression(tmp_path, element):
    junit = tmp_path / "report.xml"
    junit.write_text(f'<testsuite><testcase name="boundary">{element}</testcase></testsuite>')
    with pytest.raises(ValueError):
        replay_guest.measure(junit, 1, "exact_integer")


def test_replayer_must_choose_an_actual_claim_before_writing_a_test():
    case = {"findings": [{"file": "module.py"}, {"root_cause": "wrong grouping"}]}
    for bad in [None, 0, -1, 2, True]:
        with pytest.raises(ValueError):
            selected_finding(case, bad)
    assert selected_finding(case, 1) == {"root_cause": "wrong grouping"}


def combination():
    plans = [["pr-01", "pr-02"], ["pr-01", "pr-03"]]
    merged = ["pr-02"]
    samples = {}
    for name, group in replay_groups("pr-01", plans, merged).items():
        row = {
            "tree": sha256_json(group)[:40],
            "tests": {"test_overflow": "fail" if group == plans[0] else "pass"},
        }
        samples[name] = [row, copy.deepcopy(row)]
    return {
        "pr_id": "pr-01",
        "plans": plans,
        "merged": merged,
        "spec": {"scope": "public_api"},
        "samples": samples,
        "repeats": 2,
    }


def test_check_all_optima_and_do_not_confuse_combination_with_solo_failure():
    replay = seal_replay(combination())
    assert replay["qualifies_for_review"]
    assert replay["outcome"]["affected_plans"] == [0]
    assert not replay["outcome"]["failures"]["proposal"]
    assert replay["outcome"]["failures"]["oracle"] == ["test_overflow"]


@pytest.mark.parametrize(
    "fault,reason",
    [
        ("skip", "invalid_execution"),
        ("different_case", "case_drift"),
        ("changed_tree", "unstable"),
        ("flaky", "unstable"),
        ("also_before", "ambiguous"),
        ("changed_oracle", "unstable"),
        ("other_failure", "ambiguous"),
    ],
)
def test_inconclusive_replays_never_qualify(fault, reason):
    data = combination()
    samples = data["samples"]
    if fault == "skip":
        samples["proposal"][1] = {"error": "skipped"}
    if fault == "different_case":
        samples["base"][0]["tests"] = {"unexpected": "pass"}
    if fault == "changed_tree":
        samples["proposal"][1]["tree"] = "c" * 40
    if fault == "flaky":
        samples["proposal"][1]["tests"]["test_overflow"] = "fail"
    if fault == "also_before":
        for row in samples["without_0"]:
            row["tests"]["test_overflow"] = "fail"
    if fault == "changed_oracle":
        for row in samples["oracle"]:
            row["tree"] = "a" * 40
    if fault == "other_failure":
        for name, rows in samples.items():
            for row in rows:
                row["tests"]["test_unrelated"] = "fail" if name == "proposal" else "pass"
    result = seal_replay(data)
    assert not result["qualifies_for_review"]
    assert result["outcome"]["classification"] == reason


def test_blind_challenge_queue_triage_and_cli(archive, tmp_path):
    from stoiceval_live.engine.challenge_triage import (
        collect_challenge_queue,
        render_challenge_queue_md,
        triage_challenges_with_witness,
    )

    task, original, spec = archive
    tid = original["task_id"]
    tasks_root = task.parent

    run_a = tmp_path / "secret-strong-model" / tid / "run_meta.json"
    run_b = tmp_path / "secret-weak-model" / tid / "run_meta.json"
    atomic_write_json(
        run_a,
        {
            "task_id": tid,
            "model": "secret-strong-model",
            "grade": {
                "task_id": tid,
                "predicted_actions": {"pr-01": "reject"},
                "decisions_findings": {
                    "pr-01": [
                        {
                            "file": "pkg/maths.py",
                            "summary": "secret-strong-model observed double(42) == 83",
                            "trigger": "double(42)",
                            "expected": "84",
                            "actual": "83",
                        }
                    ]
                },
            },
        },
    )
    atomic_write_json(
        run_b,
        {
            "task_id": tid,
            "model": "secret-weak-model",
            "grade": {
                "task_id": tid,
                "predicted_actions": {"pr-01": "merge"},
                "decisions_findings": {},
            },
        },
    )

    queue = collect_challenge_queue([run_a, run_b], tasks_root)
    assert queue["challenge_count"] == 1
    item = queue["items"][0]
    assert item["is_sole_delivery"] is True
    assert item["challenger_runs"] == 1
    assert item["merger_runs"] == 1
    assert item["has_structured_repro_fields"] is True
    assert item["recommended_remediation_if_confirmed"] == "retire_or_replace_sole_delivery"
    assert "secret-strong-model" not in json.dumps(queue)
    assert "secret-weak-model" not in json.dumps(queue)

    md = render_challenge_queue_md(queue)
    assert "SOLE_DELIVERY_WARNING" in md
    assert "secret-strong-model" not in md

    triage = triage_challenges_with_witness(
        queue,
        tasks_root,
        tmp_path / "witnesses",
        synthesizer=lambda _td, pid, _claim: {
            "origin": "automated_challenge_triage",
            "pr_id": pid,
            "classification": "REFERENCE_PLAN_FAILURE_CONFIRMED",
            "spec": spec,
            "test_code": 'def test_w():\n    assert False, "exact_integer"\n',
        },
    )
    assert triage["counts"] == {"REFERENCE_PLAN_FAILURE_CONFIRMED": 1}
    assert triage["items"][0]["recommended_remediation"] is None
    assert triage["items"][0]["review_status"] == "PENDING_REVIEW"

    out_json = tmp_path / "queue.json"
    out_md = tmp_path / "queue.md"
    assert (
        main(
            [
                "maintainer-triage-challenges",
                "--tasks-root",
                str(tasks_root),
                "--run-meta",
                str(run_a),
                "--run-meta",
                str(run_b),
                "--out",
                str(out_json),
                "--md-out",
                str(out_md),
            ]
        )
        == 0
    )
    assert out_json.is_file() and out_md.is_file()


def test_intake_history_multiple_claims_and_failure_recovery(archive, tmp_path):
    from stoiceval_live.engine.challenge_triage import collect_challenge_queue, triage_challenges_with_witness
    task, run, spec = archive
    truth = json.loads((task / "hidden/ground_truth.json").read_text())
    truth["prs"].update({"pr-02": {}, "pr-03": {}})
    truth["optimal_plans"] = [["pr-01", "pr-02"], ["pr-01", "pr-03"]]
    atomic_write_json(task / "hidden/ground_truth.json", truth)
    run["grade"]["decisions_findings"]["pr-01"].append({"summary": "another independent observation"})
    path = tmp_path / "run.json"
    atomic_write_json(path, run)
    for _ in range(2):
        queue = collect_challenge_queue([path, path], task.parent, ledger_dir=tmp_path / "private")
    assert queue["run_count"] == 1 and queue["claim_count"] == 2
    assert not queue["items"][0]["is_sole_delivery"]
    assert len(list((tmp_path / "private/events").glob("*.json"))) == 2
    def synth(folder, pid, claim):
        if "another" in claim["summary"]:
            raise ValueError("no contract")
        return {"classification": "WITNESS_GENERATED"}
    result = triage_challenges_with_witness(queue, task.parent, tmp_path / "outputs", synthesizer=synth)
    assert result["counts"] == {"WITNESS_GENERATED": 1, "NEEDS_MANUAL_WITNESS": 1}
