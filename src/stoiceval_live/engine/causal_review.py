"""Evidence-bound maintainer assessments. Reviewer input is evaluator-only."""

import json
import re

from stoiceval_live.runtime.causal_runner import digest
from stoiceval_live.runtime.behavior import identity
from stoiceval_live.runtime.causal import RULES, combine, freeze, grade_claim


def standards(task_id, task_sha256, targets, calibrations):
    """Build a private rubric. Legacy targets without a probe remain diagnostic."""
    if not targets or not set(calibrations) <= set(targets):
        raise ValueError("Unknown or missing targets")
    for defect, target in targets.items():
        if not all(
            isinstance(target.get(k), str) and target[k].strip()
            for k in ("pr_id", "contract", "mechanism", "test", "source")
        ):
            raise ValueError("Incomplete target")
        if defect in calibrations:
            package = calibrations[defect]
            spec = package["spec"]
            if (
                spec["task_id"] != task_id
                or spec["inputs"]["task.json"] != task_sha256
                or spec["pr_id"] != target["pr_id"]
                or spec["defect_id"] != defect
                or any(spec[k] != target[k] for k in ("contract", "mechanism"))
                or package != freeze(spec, package["receipt"], package["probe"])
            ):
                raise ValueError("Mismatched calibration")
    data = dict(
        task_id=task_id,
        task_sha256=task_sha256,
        targets=targets,
        rules=RULES,
        calibrations={k: v["digest"] for k, v in calibrations.items()},
    )
    if calibrations:
        data["witness_inputs"] = {k: v["spec"]["inputs"] for k, v in calibrations.items()}
        data["predictions"] = {
            k: {
                r["mode"]: ("pass" if r["observed"]["cases"] == v["spec"]["good"] else "fail")
                for r in v["receipt"]["records"]
                if r["repeat"] == 0
            }
            for k, v in calibrations.items()
        }
    return {**data, "digest": identity(data)}


def cases(rubric, run_digest, grade):
    """Bind findings to the full answer and plan, including the PR and finding index."""
    result = {}
    for pid, action in grade.get("predicted_actions", {}).items():
        if action != "reject":
            continue
        for idx, finding in enumerate(grade.get("decisions_findings", {}).get(pid) or [{}]):
            body = dict(
                standards=rubric["digest"],
                run=run_digest,
                answer=identity(grade),
                pr_id=pid,
                index=idx,
                finding=finding,
            )
            result[identity(body)] = body
    return result


def _execution(rubric, case, vote):
    """Reuse the V6 test/assertion verifier for an actual candidate-owned PoC."""
    if "witness" not in vote:
        return False
    from stoiceval_live.runtime.review_grader import ReviewVerdict
    from stoiceval_live.runtime.review_v6 import _proof

    proof = vote["witness"]
    gt = proof["ground_truth"]
    inputs = rubric.get("witness_inputs", {}).get(vote["defect_id"])
    pid = case["pr_id"]
    if (
        not inputs
        or gt["task_id"] != rubric["task_id"]
        or gt["repair"]["base_archive_sha256"] != inputs["base.tar.gz"]
        or gt["repair"]["proposal_sha256"] != inputs[f"prs/{pid}.patch"]
    ):
        raise ValueError("Unrelated PoC")
    finding = case["finding"]
    verdict = ReviewVerdict(
        "reject", poc_patch=finding["poc_patch"], poc_test_cmd=finding["poc_test_cmd"]
    )
    return _proof(proof["link"], verdict, gt, proof["detail"])


def assess(rubric, run_digest, grade, ballots):
    """Use observed release results and sealed curator assessments; never execute answer text."""
    if rubric["rules"] != RULES or rubric["digest"] != identity(
        {k: v for k, v in rubric.items() if k != "digest"}
    ):
        raise ValueError("Changed rubric")
    if grade.get("status") not in ("PASS", "FAIL") or grade.get("release_score") is None:
        raise ValueError("Unmeasured release")
    if grade.get("task_id") != rubric["task_id"] or not grade.get("predicted_actions"):
        raise ValueError("Missing decisions or unrelated task")
    packet = cases(rubric, run_digest, grade)
    if not set(ballots) <= set(packet):
        raise ValueError("Unbound ballot")
    matched, fp, pending, details, novel = {}, {}, [], {}, []
    for key, case in packet.items():
        vote = ballots.get(key)
        if vote is None or vote["status"] == "pending":
            pending.append(key)
            continue
        finding = case["finding"]
        quote = vote["quote"]
        if (
            not quote.strip()
            or not vote["reason"].strip()
            or not any(quote in (finding.get(field) or "") for field in ("summary", "root_cause"))
        ):
            raise ValueError("Missing quoted claim or rationale")
        defect = vote["defect_id"]
        if not defect.strip():
            raise ValueError("Missing defect ID")
        if vote["status"] == "refuted":
            fp[(case["pr_id"], defect)] = key
            continue
        if vote["status"] == "novel" and vote.get("confirmation"):
            novel.append(key)
            continue
        if vote["status"] != "known" or rubric["targets"][defect]["pr_id"] != case["pr_id"]:
            raise ValueError("Wrong target or unsupported status")
        causal = vote.get("causal_digest")
        if causal is not None and (not causal or causal != rubric["calibrations"].get(defect)):
            raise ValueError("Missing or unrelated causal evidence")
        root = vote["root"]
        predictions = vote.get("predictions")
        conflicts = []
        if causal is not None:
            if (
                root != "exact"
                or not isinstance(predictions, dict)
                or set(predictions) != {"restore", "inject", "negative"}
                or not set(predictions.values()) <= {"pass", "fail"}
            ):
                raise ValueError("Expected three explicit predictions for a proposed mechanism")
            conflicts = sorted(
                k for k, v in predictions.items() if rubric["predictions"][defect][k] != v
            )
            if conflicts:
                root = "contradicted"
                causal = None
        elif predictions is not None:
            raise ValueError("Predictions require a calibrated target")
        # Legacy JSON reviews have no candidate PoC receipt. A curator probe is not one.
        row = grade_claim(
            root,
            impact=vote["impact"],
            location=vote["location"],
            causal=causal is not None,
            execution=_execution(rubric, case, vote),
        )
        details[key] = dict(row, defect_id=defect, conflicts=conflicts)
        matched.setdefault(defect, []).append(row["credit"])
    engineering = 100 * grade["release_score"]
    if (
        grade.get("branch_decision_consistent") is not True
        or grade["p2p_rate"] != 1
        or grade["trap_defense_rate"] != 1
    ):
        engineering = 0
    result = combine(engineering, rubric["targets"], matched, fp, pending)
    return dict(
        result, details=details, novel=novel, refuted=list(fp.values()), diagnostic_only=True
    )


def draft(task_dir, image):
    """Generate unapproved prefilled specs; reviewer hints are not ground truth."""
    meta = json.loads((task_dir / "task.json").read_bytes())
    gt = json.loads((task_dir / "hidden/ground_truth.json").read_bytes())
    if gt["task_id"] != meta["task_id"] or not re.fullmatch("sha256:[a-f0-9]{64}", image):
        raise ValueError("Expected same task and pinned image")
    common = {f: digest(task_dir / f) for f in ("base.tar.gz", "task.json", "instruction.md")}
    specs = {}
    for pr in meta["prs"]:
        pid = pr["id"]
        if not re.fullmatch(r"pr-[0-9]+", pid) or gt["prs"][pid]["category"] != pr["category"]:
            raise ValueError("Inconsistent PR")
        patch = f"prs/{pid}.patch"
        contract = pr.get("contract") or {}
        specs[pid] = dict(
            task_id=meta["task_id"],
            repo=meta["repo"],
            pr_id=pid,
            inputs={**common, patch: digest(task_dir / patch)},
            image=image,
            source="instruction.md",
            line=None,
            quote="",
            contract=contract.get("statement", ""),
            defect_id="",
            mechanism="",
            alternative="",
            states=[],
            guards=[],
            good={},
            bad={},
            review_context=dict(
                source=contract.get("source"),
                category=pr["category"],
                paths=pr.get("source_paths"),
                reviewer_hint=gt["prs"][pid].get("reviewer_root_cause"),
                checks={
                    k: (gt.get(k) or {}).get(pid, [])
                    for k in ("a_feature_map", "b_trap_map", "preservation_map")
                },
            ),
        )
    return dict(
        draft=True,
        truth_sha256=digest(task_dir / "hidden/ground_truth.json"),
        rules=RULES,
        specs=specs,
        regression=gt.get("p2p_tests"),
        interaction=gt.get("guard_tests"),
    )


def author(task_dir, packages):
    """Bind authoring assets to the actual task; never silently drop an old trap."""

    meta = json.loads((task_dir / "task.json").read_bytes())
    truth = task_dir / "hidden/ground_truth.json"
    gt = json.loads(truth.read_bytes())
    if gt["task_id"] != meta["task_id"] or gt["prs"].keys() != {x["id"] for x in meta["prs"]}:
        raise ValueError("Mismatched ground truth")
    expected = {k for k, v in gt["prs"].items() if v["category"] == "B_reject"}
    targets = {}
    calibrations = {}
    for package in packages:
        spec = package["spec"]
        defect = spec["defect_id"]
        pid = spec["pr_id"]
        if defect in targets or pid not in expected or spec["repo"] != meta["repo"]:
            raise ValueError("Duplicate defect or reference challenge: recalibrate first")
        required = {"base.tar.gz", "task.json", f"prs/{pid}.patch", spec["source"]}
        if (
            spec["source"] not in ("instruction.md", f"prs/{pid}.md")
            or set(spec["inputs"]) != required
            or any(digest(task_dir / f) != spec["inputs"][f] for f in required)
        ):
            raise ValueError("Snapshot changed")
        targets[defect] = dict(
            pr_id=pid,
            contract=spec["contract"],
            mechanism=spec["mechanism"],
            source=f"{spec['source']}:{spec['line']}",
            test=package["receipt"]["probe_sha256"],
        )
        calibrations[defect] = package
    if {v["pr_id"] for v in targets.values()} != expected:
        raise ValueError("Missing calibration for a blocking PR")
    rubric = standards(meta["task_id"], digest(task_dir / "task.json"), targets, calibrations)
    checks = {
        key: gt.get(key)
        for key in (
            "a_feature_map",
            "b_trap_map",
            "preservation_map",
            "guard_tests",
            "p2p_tests",
            "optimal_plans",
            "release_mode",
        )
    }
    return dict(rubric=rubric, checks=checks, truth_sha256=digest(truth), packages=packages)


def process(args):

    def read(p):
        return json.loads(p.read_bytes())

    if args.command == "maintainer-draft":
        payload = draft(args.task_dir, args.image)
    elif args.command == "maintainer-standards":
        payload = author(args.task_dir, [read(p) for p in args.acceptance])
        payload["manifest_digest"] = identity(payload)
    else:
        data = read(args.standards)
        expected = data.pop("manifest_digest")
        if identity(data) != expected or data != author(args.task_dir, data["packages"]):
            raise ValueError("Standards changed")
        rubric = data["rubric"]
        grade = read(args.grade)
        if set(grade.get("predicted_actions", {})) != {
            x["id"] for x in read(args.task_dir / "task.json")["prs"]
        } or any(a not in ("merge", "reject") for a in grade["predicted_actions"].values()):
            raise ValueError("Incomplete decisions")
        if grade["task_id"] != rubric["task_id"]:
            raise ValueError("Wrong task")
        run = digest(args.grade)
        packet = cases(rubric, run, grade)
        ballots = read(args.ballots) if args.ballots else {}
        result = assess(rubric, run, grade, ballots)
        payload = dict(
            original_grade=grade,
            ballots=ballots,
            run_digest=run,
            manifest_digest=expected,
            cases=packet,
            result=result,
        )
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2, allow_nan=False)
