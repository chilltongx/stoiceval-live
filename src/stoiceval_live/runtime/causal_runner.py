"""Standalone Docker worker. Only run reviewed curator probes on trusted snapshots."""

import hashlib
import json
from pathlib import Path
import re
import subprocess

# Never mount the task directory, hidden tests or model workspace.
BOOT = """
import json, sys, tarfile, subprocess
with tarfile.open('/base.tgz') as archive:
    archive.extractall(filter='data')
if sys.argv[1] == 'pr':
    subprocess.run(['git','apply','--whitespace=nowarn','/candidate.patch'],check=True)
"""


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(root, spec, probe):
    if not re.fullmatch(r"pr-[0-9]+", spec["pr_id"]):
        raise ValueError("Invalid PR")
    image = spec["image"]
    if not re.fullmatch("sha256:[0-9a-f]{64}", image):
        raise ValueError("Pin image by digest")
    base = root / "base.tar.gz"
    patch = root / "prs" / (spec["pr_id"] + ".patch")
    public = root / spec["source"]
    if spec["source"] not in {"instruction.md", "prs/" + spec["pr_id"] + ".md"}:
        raise ValueError("Use public task or PR text")
    files = [base, patch, public, root / "task.json"]
    if any(p.resolve() != p or not p.is_file() for p in files):
        raise ValueError("Expected absolute regular task inputs")
    if json.loads(files[-1].read_bytes())["task_id"] != spec["task_id"]:
        raise ValueError("Wrong task")
    if spec["line"] < 1 or spec["quote"] not in public.read_text().splitlines()[spec["line"] - 1]:
        raise ValueError("Public evidence mismatch")

    def inputs():
        return {str(p.relative_to(root)): digest(p) for p in files}

    initial = inputs()
    if initial != spec["inputs"]:
        raise ValueError("Snapshot mismatch")
    records = []
    for repeat in range(2):
        for mode in ("base", "pr", "restore", "inject", "negative"):
            state = "base" if mode in {"base", "inject"} else "pr"
            args = [
                "docker",
                "run",
                "--rm",
                "--pull=never",
                "--network=none",
                "--read-only",
                "--cap-drop=ALL",
                "--security-opt=no-new-privileges",
                "--pids-limit=128",
                "--memory=2g",
                "--cpus=2",
                "--user=65534:65534",
                "--tmpfs=/tmp:rw,size=768m",
                "-w",
                "/tmp",
                "-v",
                f"{base}:/base.tgz:ro",
                "-e",
                "PYTHONPATH=/tmp",
                "-e",
                "PYTEST_DISABLE_PLUGIN_AUTOLOAD=1",
                "-e",
                "HOME=/tmp",
                "-i",
            ]
            if state == "pr":
                args.extend(["-v", f"{patch}:/candidate.patch:ro"])
            args.extend(["--entrypoint=timeout", image, "90", "python", "-B", "-", state, mode])
            proc = subprocess.run(
                args, input=BOOT + probe, text=True, capture_output=True, timeout=120
            )
            if proc.returncode:
                raise RuntimeError(f"{mode} infrastructure/probe error: {proc.stderr[-1600:]}")
            obs = json.loads(proc.stdout)
            records.append(dict(mode=mode, repeat=repeat, observed=obs, stderr=proc.stderr[-1200:]))
    if inputs() != initial:
        raise ValueError("Snapshot changed")
    return dict(
        records=records,
        spec_sha256=hashlib.sha256(
            json.dumps(spec, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest(),
        probe_sha256=hashlib.sha256(probe.encode()).hexdigest(),
        worker_sha256=digest(Path(__file__)) if "__file__" in globals() else None,
    )
