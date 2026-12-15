"""Run one curator-written assertion suite in a fresh, networkless container."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import xml.etree.ElementTree as ET


def measure(report: Path, status: int, marker: str) -> dict:
    cases = ET.parse(report).findall(".//testcase")
    results = {}
    for case in cases:
        name = case.get("name")
        if (
            not name
            or name in results
            or case.find("skipped") is not None
            or case.find("error") is not None
        ):
            raise ValueError("ambiguous, skipped or errored case")
        failures = case.findall("failure")
        if failures:
            message = failures[0].get("message", "").splitlines()
            if len(failures) != 1 or not message or message[0] != "AssertionError: " + marker:
                raise ValueError("unexpected failure")
        results[name] = "fail" if failures else "pass"
    if not cases or status != int("fail" in results.values()):
        raise ValueError("invalid test execution")
    return dict(sorted(results.items()))


def execute(inputs: Path, root: Path) -> dict:
    config = json.loads((inputs / "config.json").read_text())
    source = root / "source"
    source.mkdir()
    with tarfile.open(inputs / "base.tar.gz") as archive:
        archive.extractall(source, filter="data")
    env = {
        "HOME": str(root),
        "PATH": os.environ["PATH"],
        "TMPDIR": str(root),
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
        "PYTHONPATH": os.pathsep.join(str(source / path) for path in config["roots"]),
        "GIT_CONFIG_NOSYSTEM": "1",
        "LC_ALL": "C.UTF-8",
    }

    def git(*args: str) -> str:
        return subprocess.run(
            ["git", *args],
            cwd=source,
            env=env,
            capture_output=True,
            check=True,
            text=True,
            timeout=30,
        ).stdout.strip()

    git("init", "-q")
    for index, filters in enumerate(config["patches"]):
        git("apply", "--whitespace=nowarn", *filters, str(inputs / f"patch-{index}"))
    git("add", "-f", "-A")
    tree = git("write-tree")
    witness = root / "test_regression.py"
    witness.write_bytes((inputs / "witness.py").read_bytes())
    report = root / "junit.xml"
    status = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "-c",
            os.devnull,
            "--noconftest",
            "-p",
            "no:cacheprovider",
            "--rootdir",
            str(root),
            "--junitxml",
            str(report),
            str(witness),
        ],
        cwd=source,
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        timeout=90,
    ).returncode
    return {"tree": tree, "tests": measure(report, status, config["marker"])}


if __name__ == "__main__":
    try:
        with tempfile.TemporaryDirectory() as scratch:
            result = execute(Path("/inputs"), Path(scratch))
    except (
        OSError,
        ValueError,
        ET.ParseError,
        tarfile.TarError,
        subprocess.SubprocessError,
    ) as error:
        result = {"error": type(error).__name__, "detail": str(error)[:400]}
    print(json.dumps(result), flush=True)
