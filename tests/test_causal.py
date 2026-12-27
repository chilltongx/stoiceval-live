import copy
import hashlib
from pathlib import Path

import pytest

from stoiceval_live.engine.causal_review import assess, cases, standards
from stoiceval_live.runtime import causal_runner
from stoiceval_live.runtime.behavior import identity
from stoiceval_live.runtime.causal import MODES, combine, freeze, grade_claim


def evidence():
    spec = dict(
        task_id="T",
        repo="demo/r",
        pr_id="pr-01",
        defect_id="d",
        contract="zero counts",
        mechanism="truthiness drops zero",
        alternative="rounding",
        quote="count all",
        source="instruction.md",
        line=4,
        inputs={"task.json": "meta", "base.tar.gz": "base", "prs/pr-01.patch": "head"},
        good={"zero": 1},
        bad={"zero": 0},
        states=["explicit", "implicit", "sham"],
        guards=["feature"],
    )
    probe = "trusted test"
    receipt = dict(
        spec_sha256=identity(spec),
        probe_sha256=hashlib.sha256(probe.encode()).hexdigest(),
        worker_sha256=causal_runner.digest(Path(causal_runner.__file__)),
        records=[],
    )
    for n in (0, 1):
        for m in MODES:
            bad = m in {"pr", "inject", "negative"}
            before = "explicit" if m in {"base", "inject"} else "implicit"
            after = "sham" if m == "negative" else "implicit" if bad else "explicit"
            obs = dict(
                hits=1,
                before=before,
                after=after,
                mediator=bad,
                guards={"feature": True},
                cases={"zero": int(not bad)},
            )
            receipt["records"].append(dict(mode=m, repeat=n, observed=obs))
    return spec, receipt, probe


@pytest.mark.parametrize(
    "field,value",
    [
        ("hits", 0),
        ("hits", True),
        ("hits", 2),
        ("guards", {}),
        ("guards", {"feature": False}),
        ("mediator", True),
        ("cases", {"zero": 0}),
        ("cases", {"zero": True}),
        ("before", "other"),
        ("after", "implicit"),
        ("extra", "drift"),
    ],
)
def test_invalid_controls(field, value):
    spec, rec, probe = evidence()
    rec["records"][2]["observed"][field] = value
    with pytest.raises(ValueError):
        freeze(spec, rec, probe)


def test_bound_inputs():
    spec, rec, probe = evidence()
    with pytest.raises(ValueError):
        freeze(spec, rec, probe + "!")
    rec["records"].pop()
    with pytest.raises(ValueError):
        freeze(spec, rec, probe)


@pytest.mark.parametrize(
    "root,score",
    [("exact", 100), ("partial", 70), ("symptom", 45), ("vague", 35), ("contradicted", 20)],
)
def test_mechanism_caps(root, score):
    assert (
        grade_claim(root, impact=True, location=True, execution=True, causal=root == "exact")[
            "credit"
        ]
        == score
    )


def test_unreviewed_and_tampering():
    package = freeze(*evidence())
    targets = {
        "d": dict(
            pr_id="pr-01",
            test="zero",
            contract="zero counts",
            mechanism="truthiness drops zero",
            source="public",
        )
    }
    rubric = standards("T", "meta", targets, {"d": package})
    grade = dict(
        task_id="T",
        status="PASS",
        release_score=1,
        branch_decision_consistent=True,
        p2p_rate=1,
        trap_defense_rate=1,
        predicted_actions={"pr-01": "reject"},
        decisions_findings={"pr-01": [dict(summary="zero dropped", root="exact", execution=True)]},
    )
    original = copy.deepcopy(grade)
    assert assess(rubric, "r", grade, {})["score"] is None
    key = next(iter(cases(rubric, "r", grade)))
    vote = dict(
        status="known",
        quote="zero dropped",
        reason="see filtering",
        defect_id="d",
        root="exact",
        impact=True,
        location=True,
        predictions=dict(restore="pass", inject="fail", negative="fail"),
        causal_digest=package["digest"],
    )
    assert assess(rubric, "r", grade, {key: vote})["diagnosis"] == 80
    bad = dict(vote, predictions=dict(restore="fail", inject="fail", negative="fail"))
    result = assess(rubric, "r", grade, {key: bad})
    assert result["diagnosis"] == 20 and result["details"][key]["conflicts"] == ["restore"]
    assert grade == original
    with pytest.raises(ValueError):
        assess(rubric, "other", grade, {key: vote})
    for field, value in [
        ("quote", "not claimed"),
        ("causal_digest", "forged"),
        ("root", "contradicted"),
    ]:
        with pytest.raises(ValueError):
            assess(rubric, "r", grade, {key: dict(vote, **{field: value})})
    package["spec"]["contract"] = "different"
    with pytest.raises(ValueError):
        standards("T", "meta", targets, {"d": package})


def test_duplicate_and_pending():
    result = combine(100, {"d"}, {"d": [20, 80]}, ["fp", "fp"], ["pending"])
    assert result["diagnosis"] == 53.333 and result["score"] is None
    assert combine(0, {"d"}, {"d": [100]}, [], [])["score"] == 0


def test_draft_and_manifest(tmp_path):
    import json
    from stoiceval_live.engine.causal_review import author, draft
    from stoiceval_live.runtime.causal_runner import digest

    (tmp_path / "prs").mkdir()
    (tmp_path / "hidden").mkdir()
    pr = dict(id="pr-01", category="B_reject", contract={"statement": "zero counts"})
    (tmp_path / "task.json").write_text(json.dumps(dict(task_id="T", repo="demo/r", prs=[pr])))
    truth = tmp_path / "hidden/ground_truth.json"
    truth.write_text(
        json.dumps(dict(task_id="T", prs={"pr-01": pr}, b_trap_map={"pr-01": ["test_zero"]}))
    )
    patch = tmp_path / "prs/pr-01.patch"
    patch.write_text("proposed")
    (tmp_path / "base.tar.gz").write_text("original")
    (tmp_path / "instruction.md").write_text("a\nb\nc\ncount all")
    template = draft(tmp_path, "sha256:" + "1" * 64)["specs"]["pr-01"]
    assert template["review_context"]["checks"]["b_trap_map"] == ["test_zero"]
    assert template["inputs"]["prs/pr-01.patch"] == digest(patch)
    spec, receipt, probe = evidence()
    spec["inputs"] = template["inputs"]
    receipt["spec_sha256"] = identity(spec)
    package = freeze(spec, receipt, probe)
    assert author(tmp_path, [package])["truth_sha256"] == digest(truth)
    with pytest.raises(ValueError):
        author(tmp_path, [])
    patch.write_text("changed")
    with pytest.raises(ValueError):
        author(tmp_path, [package])
