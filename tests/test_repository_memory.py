import json
import os
import subprocess

import pytest

from stoiceval_live.engine import review_pipeline as pipeline
from stoiceval_live.memory import repository

QUOTE = "Prefer backwards compatibility for existing plugins."


@pytest.fixture
def history(tmp_path):
    def git(*args, day=1):
        date = f"2025-01-{day:02d}T00:00:00Z"
        return subprocess.check_output(
            ["git", "-C", str(tmp_path), *args],
            text=True,
            env={**os.environ, "GIT_AUTHOR_DATE": date, "GIT_COMMITTER_DATE": date},
        ).strip()

    git("init", "-q")
    git("config", "user.email", "test@example.org")
    git("config", "user.name", "test")
    git("config", "commit.gpgsign", "false")
    git("remote", "add", "origin", "https://github.com/org/project.git")
    (tmp_path / "README.md").write_text(QUOTE)
    git("add", "README.md")
    git("commit", "-qm", "Policy (#12)")
    old = git("rev-parse", "HEAD")
    git("commit", "--allow-empty", "-qm", "Base", day=3)
    base = git("rev-parse", "HEAD")
    git("checkout", "-q", "--detach", old)
    git("commit", "--allow-empty", "-qm", "Parallel branch", day=2)
    sibling = git("rev-parse", "HEAD")
    package = tmp_path / "review"
    package.mkdir()
    gt = dict(
        repo="org/project",
        pr_number=13,
        effective_base_sha=base,
        snapshot_ts="2025-01-04T00:00:00Z",
        label="reject",
    )
    (package / "ground_truth.json").write_text(json.dumps(gt))
    row = dict(task_id="review", package_dir=str(package), status="ok")
    (tmp_path / "manifest.json").write_text(json.dumps(dict(tasks=[row])))
    item = dict(
        dimension="values", kind="policy", quote=QUOTE, sources=[dict(commit=old, path="README.md")]
    )
    evidence = tmp_path / "evidence.json"
    evidence.write_text(json.dumps([item]))
    return package, evidence, gt, item, sibling


def test_history_is_shared_and_exploratory(history, monkeypatch):
    pkg, evidence, gt, item, _ = history
    root = pkg.parent
    l3 = root / "l3"
    l3.mkdir()
    task = dict(repo=gt["repo"], base_commit=gt["effective_base_sha"], prs=[dict(upstream_pr=14)])
    (l3 / "task.json").write_text(json.dumps(task))
    data = repository.freeze(root, evidence, [pkg, l3])
    path = root / "frozen.json"
    path.write_text(json.dumps(data))
    digest, block = repository.load_history(path, [task])
    assert QUOTE in block and item["sources"][0]["commit"] not in block
    assert "README.md" not in block and "reject" not in block and "org/project" not in block
    with pytest.raises(ValueError, match="cover"):
        repository.load_history(path, [{**gt, "pr_number": 99}])
    prompts = []

    def single(*a, **kw):
        prompts.append(kw["prompt"])
        return {"status": "error", "error": "offline"}

    def multi(*a, **kw):
        prompts.append(kw["pitfall_block"])
        raise RuntimeError("offline")

    monkeypatch.setattr(pipeline, "codex_blind_review", single)
    monkeypatch.setattr(pipeline, "review_pr_package_multi_agent", multi)
    out = root / "report.json"
    for run, kwargs in [
        (pipeline.run_codex_review_eval, {"api_base": "offline"}),
        (pipeline.run_multi_agent_review_eval, {"llm": object()}),
    ]:
        report = run(root, model="offline", repository_memory=path, out_path=out, **kwargs)
        assert report["memory_policy"] == repository.POLICY and not report["official"]
        assert report["memory_digest"] == digest
        assert prompts[-1].endswith(block)
        with pytest.raises(ValueError, match="resume"):
            run(root, model="offline", out_path=out, resume=True, **kwargs)
    blind = pipeline.run_codex_review_eval(root, model="offline", api_base="offline")
    assert blind["memory_policy"] == "blind" and prompts[-1] == pipeline.BLIND_REVIEW_PROMPT
    data["entries"][0]["quote"] += " modified"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="digest"):
        repository.load_history(path, [gt])


@pytest.mark.parametrize(
    "case,reason",
    [
        ("cohort", "cohort PR"),
        ("future", "predate"),
        ("after_fix", "predate"),
        ("sibling", "outside"),
        ("repo", "origin"),
        ("invented", "absent"),
        ("identity", "anonymous"),
        ("weak", "distinct"),
    ],
)
def test_bad_history_rejected(history, case, reason):
    pkg, evidence, gt, item, sibling = history
    if case == "cohort":
        gt["pr_number"] = 12
    elif case == "future":
        item["sources"][0]["commit"] = gt["effective_base_sha"]
    elif case == "after_fix":
        gt["context_cutoff_ts"] = "2025-01-01T01:00:00+01:00"
    elif case == "sibling":
        item["sources"][0]["commit"] = sibling
    elif case == "repo":
        gt["repo"] = "other/project"
    elif case == "invented":
        item["quote"] += " (invented)"
    elif case == "identity":
        item["quote"] += " #13"
    elif case == "weak":
        item["kind"] = "tendency"
    evidence.write_text(json.dumps([item]))
    (pkg / "ground_truth.json").write_text(json.dumps(gt))
    with pytest.raises(ValueError, match=reason):
        repository.freeze(pkg.parent, evidence, [pkg])


def test_mine_then_freeze(history):
    from stoiceval_live.cli import main

    pkg, _, gt, item, _ = history
    root = pkg.parent
    env = dict(
        os.environ,
        GIT_AUTHOR_DATE="2025-01-02T00:00:00Z",
        GIT_COMMITTER_DATE="2025-01-02T00:00:00Z",
    )

    def git(*args):
        return subprocess.check_output(["git", "-C", str(root), *args], text=True, env=env).strip()

    git("checkout", "-q", "--detach", item["sources"][0]["commit"])
    for title, body in [
        ("Proposal", "We decided not to add support because the plugin already covers this."),
        ("Design", "We chose a separate parser because it avoids a circular dependency."),
        ("Revert change (#21)", "This broke the public interface on Windows."),
        ("Revert regression fix", "This reverts commit deadbeef."),
        ("Excluded #13", "We decided against this because the module is too large."),
        ("Revert duplicate", "This broke the public interface on Windows."),
    ]:
        git("commit", "--allow-empty", "-qm", title, "-m", body)
    env["GIT_COMMITTER_DATE"] = "2025-01-03T00:00:00Z"
    git("commit", "--allow-empty", "-qm", "New base")
    gt["effective_base_sha"] = git("rev-parse", "HEAD")
    (pkg / "ground_truth.json").write_text(json.dumps(gt))
    out = root / "out"
    args = ["--checkout", str(root), "--task-dir", str(pkg)]
    assert main(["repository-memory-mine", *args, "--out", str(out)]) == 0
    report = json.loads((out / "report.json").read_text())
    assert [e["dimension"] for e in report["candidates"]] == ["scope", "architecture", "regression"]
    assert report["counts"]["excluded"] == 2
    assert "Excluded" not in json.dumps(report)
    frozen = repository.freeze(root, out / "candidates.json", [pkg])
    assert len(frozen["entries"]) == 3
    from stoiceval_live.memory.decisions import mine

    archive = root / "pulls.json"
    pull = dict(
        url="https://github.com/org/project/pull/21",
        author="example",
        created_at="2025-01-02T00:00:00Z",
        updated_at="2025-01-02T00:00:00Z",
        body="The change broke existing installations because this dependency is not portable.",
    )
    archive.write_text(
        json.dumps(
            [pull, {**pull, "url": pull["url"] + "0"}, {**pull, "updated_at": gt["snapshot_ts"]}]
        )
    )
    enriched = mine(root, [pkg], archive)
    assert len(enriched["discussion_leads"]) == 1
    assert enriched["candidates"] == report["candidates"]
    with pytest.raises(FileExistsError):
        main(["repository-memory-mine", *args, "--out", str(out)])


def test_comments_are_private_leads_only(history):
    from stoiceval_live.memory.decisions import mine

    pkg, _, gt, _, _ = history
    path = pkg.parent / "comments.json"
    url = "https://github.com/org/project/issues/42"
    date = "2025-01-01T12:00:00Z"
    c = dict(
        url=url + "#issuecomment-1",
        author="example",
        created_at=date,
        updated_at=date,
        body="Adding a new plugin here is out of scope for this project.",
    )
    rows = [
        c,
        {**c, "updated_at": gt["snapshot_ts"]},
        {**c, "updated_at": None},
        {**c, "body": c["body"] + " #13"},
        {**c, "url": url + "0#issuecomment-2"},
    ]
    issue = dict(url=url, state_reason="not_planned", closed_at=date, comments=rows)
    path.write_text(json.dumps([issue, {**issue, "closed_at": gt["snapshot_ts"]}]))
    report = mine(pkg.parent, [pkg], path)
    assert len(report["discussion_leads"]) == 1
    assert report["candidates"] == []
