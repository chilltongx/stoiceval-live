"""Offline, append-only review diagnostics. Never run commands in historical reports."""

from __future__ import annotations

from collections import Counter, defaultdict
import json
from pathlib import Path
from statistics import mean

from stoiceval_live.engine.review_release import package_digest, select_review_tasks
from stoiceval_live.runtime.review_grader import ReviewVerdict, grade_review_verdict
from stoiceval_live.runtime.review_v6 import finding_cases, grade_findings
from stoiceval_live.utils import atomic_write_json, sha256_file


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _paired(rows: list[dict]) -> dict:
    paired = [r for r in rows if r["status"] == "paired"]
    if not paired:
        return {"n": 0, "v5": None, "v6": None, "soft_f1": None, "delta": None}
    before = [r["v5"]["normalized_score"] for r in paired]
    after = [r["v6"]["normalized_score"] for r in paired]
    return {
        "n": len(paired),
        "v5": round(mean(before), 3),
        "v6": round(mean(after), 3),
        "soft_f1": round(mean(r["v6"]["soft_f1"] for r in paired), 3),
        "delta": round(mean(after) - mean(before), 3),
        "up": sum(a > b for a, b in zip(after, before)),
        "down": sum(a < b for a, b in zip(after, before)),
        "same": sum(a == b for a, b in zip(after, before)),
    }


def _status(v5: dict, v6: dict, prior: dict) -> str:
    if v6["target_count"] == 0:
        return "clean_decision_only"
    if v6["target_count"] is None:
        return "uncalibrated"
    if prior.get("needs_adjudication") or prior.get("score_eligible") is False:
        return "prior_hold"
    if not v5["score_eligible"]:
        return "v5_hold"
    if not v6["score_eligible"]:
        return "v6_hold"
    return "paired"


def compare_archives(
    packages: Path,
    reports: list[Path],
    out: Path,
    targets_path: Path | None = None,
    ballots_path: Path | None = None,
) -> dict:
    if not reports or len(set(p.resolve() for p in reports)) != len(reports):
        raise ValueError("Repeated source report")
    if out.exists():
        raise FileExistsError(out)
    entries, _, release = select_review_tasks(packages)
    curated = _read(targets_path) if targets_path else {}
    ballots = _read(ballots_path) if ballots_path else {}
    if release and curated:
        raise ValueError("A frozen release already defines its target contracts")
    catalog = {}
    package_dirs = {}
    for entry in entries:
        tid = entry["task_id"]
        pkg = Path(entry["package_dir"])
        package_dirs[tid] = pkg
        gt = _read(pkg / "ground_truth.json")
        if gt["task_id"] != tid or gt["label"] != entry["label"]:
            raise ValueError(f"Snapshot mismatch for {tid}")
        digest = package_digest(pkg)
        targets = {} if gt["label"] == "merge_ready" else None
        if release and targets is None:
            defect = _read(pkg / "evidence.json")["defect"]
            targets = {defect["defect_id"]: defect["contract"]}
        if tid in curated:
            if digest != curated[tid]["package_digest"]:
                raise ValueError(f"Stale target map: {tid}")
            targets = curated[tid]["targets"]
        catalog[tid] = (gt, digest, targets)
    if curated.keys() - catalog.keys():
        raise ValueError("Unknown task in target map")

    sources = {}
    queue = {}
    rows = []
    for path in reports:
        source = str(path)
        data = _read(path)
        if data.get("release_id") != release:
            raise ValueError(f"Release mismatch: {source}")
        sources[source] = sha256_file(path)
        for index, item in enumerate(data["tasks"]):
            tid = item["task_id"]
            row = {
                "source": source,
                "index": index,
                "task_id": tid,
                "model": data.get("model"),
                "mode": data.get("mode"),
                "original_grade": item.get("grade"),
            }
            rows.append(row)
            if item.get("status") != "ok" or not isinstance(item.get("verdict"), dict):
                row["status"] = "missing_verdict" if item.get("status") == "ok" else "failed_run"
                continue
            if tid not in catalog:
                row["status"] = "missing_package"
                continue
            gt, digest, targets = catalog[tid]
            prior = item.get("grade") or {}
            if item.get("package_digest", digest) != digest or prior.get("task_id", tid) != tid:
                raise ValueError(f"Archived snapshot mismatch for {tid}")
            if prior.get("ground_truth_label", gt["label"]) != gt["label"]:
                raise ValueError(f"Archived label mismatch for {tid}")
            submission, detail = item["verdict"], item.get("poc_detail")
            if (
                detail
                and detail.get("causal_verified")
                and (gt.get("repair") or {}).get("kind") == "same_base_projection_v2"
            ):
                repair = gt["repair"]
                for file, field in (
                    ("blind/base.tar.gz", "base_archive_sha256"),
                    ("blind/pr.patch", "proposal_sha256"),
                    ("fixed.patch", "sha256"),
                ):
                    if sha256_file(package_dirs[tid] / file) != repair[field]:
                        raise ValueError(f"Stale repair files for {tid}")
            cases = finding_cases(gt, submission, detail, targets, package_digest=digest)
            for case in cases:
                queue[case["case_id"]] = {
                    **case,
                    "task_id": tid,
                    "package_digest": digest,
                    "targets": targets,
                    "poc_patch": submission.get("poc_patch"),
                    "poc_test_cmd": submission.get("poc_test_cmd"),
                    "poc_detail": detail,
                }
            v5 = grade_review_verdict(
                ReviewVerdict.from_dict(submission),
                gt,
                scoring_version="v5",
                poc_verified=item.get("poc_verified") is True,
                poc_detail=detail,
            ).to_dict()
            v6 = grade_findings(
                gt,
                submission,
                targets=targets,
                package_digest=digest,
                poc_detail=detail,
                ballots={
                    c["case_id"]: ballots[c["case_id"]] for c in cases if c["case_id"] in ballots
                },
            )
            row.update(v5=v5, v6=v6, package_digest=digest, status=_status(v5, v6, prior))
    if ballots.keys() - queue.keys():
        raise ValueError("Stale or unknown finding ballots")
    groups = defaultdict(list)
    for row in rows:
        groups[row["source"]].append(row)
    reviews = [r["v6"] for r in rows if "v6" in r]
    clean = [g for g in reviews if g["target_count"] == 0]
    summary = {
        "official": False,
        "primary": "F1 x mean verified finding quality",
        "scoring_version": "v6",
        "release_id": release,
        "rows": len(rows),
        "statuses": dict(Counter(r["status"] for r in rows)),
        "reviews": len(reviews),
        "unique_cases": len(queue),
        "paired_tasks": len({r["task_id"] for r in rows if r["status"] == "paired"}),
        "paired_poc_outcomes": dict(
            Counter(
                r["v6"]["poc_outcome"]
                for r in rows
                if r["status"] == "paired" and r["v6"]["findings"]
            )
        ),
        "paired_with_proof": sum(
            r["status"] == "paired"
            and any(f["assessment"].get("parts", {}).get("proof") for f in r["v6"]["findings"])
            for r in rows
        ),
        "claims": dict(Counter(f["assessment"]["status"] for g in reviews for f in g["findings"])),
        "clean": {
            "n": len(clean),
            "blocks_by_label": sum(g["false_block_by_label"] for g in clean),
        },
        "paired": _paired(rows),
        "paired_with_findings": _paired([r for r in rows if r.get("v6", {}).get("findings")]),
        "by_source": {p: _paired(group) for p, group in groups.items()},
    }
    inputs = [packages / "manifest.json", targets_path, ballots_path, Path(__file__)]
    runtime = Path(__file__).parent.parent / "runtime"
    inputs += [runtime / name for name in ("review_grader.py", "review_v6.py")]
    sources.update({str(p): sha256_file(p) for p in inputs if p})
    out.mkdir(parents=True, exist_ok=False)
    atomic_write_json(out / "summary.json", summary)
    atomic_write_json(out / "cases.json", queue)
    atomic_write_json(out / "scores.json", {"summary": summary, "sha256": sources, "tasks": rows})
    return summary
