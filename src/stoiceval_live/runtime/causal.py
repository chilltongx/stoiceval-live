"""Private defect calibration and deterministic scoring of evaluator-reviewed claims."""

import hashlib
from pathlib import Path

from . import causal_runner
from .behavior import BehaviorLibrary, identity

RULES = {
    "version": "maintainer-causal-v1",
    "points": {"fact": 20, "execution": 20, "causal": 15, "impact": 5, "location": 5},
    "root": {"exact": 35, "partial": 20, "symptom": 0, "vague": 0, "contradicted": 0},
    "caps": {"exact": 100, "partial": 75, "symptom": 45, "vague": 35, "contradicted": 20},
}
MODES = ("base", "pr", "restore", "inject", "negative")


def validate(spec, receipt, probe):
    """Fail closed on missing controls. This says nothing about an agent's answer."""
    for field in (
        "task_id",
        "repo",
        "pr_id",
        "defect_id",
        "contract",
        "mechanism",
        "alternative",
        "quote",
    ):
        if not isinstance(spec.get(field), str) or not spec[field].strip():
            raise ValueError(f"Missing {field}")
    if (
        receipt["spec_sha256"] != identity(spec)
        or receipt["probe_sha256"] != hashlib.sha256(probe.encode()).hexdigest()
        or receipt["worker_sha256"] != causal_runner.digest(Path(causal_runner.__file__))
    ):
        raise ValueError("Calibration inputs changed")
    good, bad = spec["good"], spec["bad"]
    if not good or good == bad or good.keys() != bad.keys() or not spec["guards"]:
        raise ValueError("Need a distinguishing failure and guard tests")
    a, b, c = spec["states"]
    if len({a, b, c}) != 3:
        raise ValueError("Negative control must be distinct")
    transitions = dict(base=(a, a), pr=(b, b), restore=(b, a), inject=(a, b), negative=(b, c))
    rows = {}
    for rec in receipt["records"]:
        mode, n = rec["mode"], rec["repeat"]
        obs = rec["observed"]
        if type(n) is not int or n not in (0, 1) or mode not in MODES or (mode, n) in rows:
            raise ValueError("Unexpected trial")
        rows[mode, n] = obs
        broken = mode in {"pr", "inject", "negative"}
        if (
            type(obs["hits"]) is not int
            or obs["hits"] != 1
            or (obs["before"], obs["after"]) != transitions[mode]
            or obs["mediator"] is not broken
            or identity(obs["cases"]) != identity(bad if broken else good)
        ):
            raise ValueError(f"Prediction mismatch or missed intervention: {mode}")
        guards = obs["guards"]
        if not guards or any(v is not True for v in guards.values()):
            raise ValueError("Failed guard")
        if mode not in {"base", "inject"} and set(guards) != set(spec["guards"]):
            raise ValueError("Changed guard coverage")
    if len(rows) != 10 or any(identity(rows[m, 0]) != identity(rows[m, 1]) for m in MODES):
        raise ValueError("Missing or unstable controls")
    if rows["base", 0]["guards"] != rows["inject", 0]["guards"]:
        raise ValueError("Base guards changed")


def freeze(spec, receipt, probe):
    validate(spec, receipt, probe)
    library = BehaviorLibrary()
    cid = library.contract(spec["repo"], spec["contract"], f"{spec['source']}:{spec['line']}")
    library.record(
        "Defect",
        cid,
        base=spec["inputs"]["base.tar.gz"],
        initial=spec["inputs"]["base.tar.gz"],
        final=spec["inputs"]["prs/" + spec["pr_id"] + ".patch"],
        task_id=spec["task_id"],
        checks=[k for k, v in spec["good"].items() if v != spec["bad"][k]],
        outcomes=("pass", "fail"),
    )
    payload = dict(spec=spec, receipt=receipt, probe=probe, rules=RULES, behavior=library.export())
    return dict(payload, digest=identity(payload))


def grade_claim(root, *, impact, location, execution=False, causal=False):
    """Inputs are trusted assessment decisions, never flags from a model submission."""
    if root not in RULES["root"]:
        raise ValueError("Unknown root classification")
    flags = dict(impact=impact, location=location, execution=execution, causal=causal)
    if any(type(v) is not bool for v in flags.values()):
        raise ValueError("Invalid evidence flags")
    if causal and root != "exact":
        raise ValueError("Causal credit requires the supported mechanism")
    parts = {k: points for k, points in RULES["points"].items() if flags.get(k, True)}
    parts["root"] = RULES["root"][root]
    return dict(root=root, parts=parts, credit=min(sum(parts.values()), RULES["caps"][root]))


def combine(engineering, targets, matches, false_positives, pending):
    """One full claim per target. Unresolved claims yield a conditional view only."""
    targets = set(targets)
    if not targets or not 0 <= engineering <= 100 or not set(matches) <= targets:
        raise ValueError("Need valid engineering and defect targets")
    best = {k: max(v) for k, v in matches.items()}
    if any(not 0 <= v <= 100 for v in best.values()):
        raise ValueError("Invalid credit")
    diagnosis = 2 * sum(best.values()) / (len(targets) + len(best) + len(set(false_positives)))
    score = (
        2 * engineering * diagnosis / (engineering + diagnosis) if engineering + diagnosis else 0
    )
    return dict(
        engineering=engineering,
        diagnosis=round(diagnosis, 3),
        matched=best,
        pending=sorted(set(pending)),
        conditional_score=round(score, 3),
        score=None if pending else round(score, 3),
    )
