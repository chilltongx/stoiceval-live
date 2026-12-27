"""Compile a standalone pytest file into the existing hash-bound witness format."""

from __future__ import annotations

import re

POC_FILE_SCHEMA = {
    "anyOf": [
        {"type": "null"},
        {
            "type": "object",
            "additionalProperties": False,
            "required": ["path", "content", "test_node"],
            "properties": {
                "path": {"type": "string"},
                "content": {"type": "string"},
                "test_node": {"type": "string"},
            },
        },
    ]
}

POC_INSTRUCTIONS = (
    "For a blocking finding, supply a test that passes on base and fails by assertion on the PR. "
    "Prefer poc_file with path (new repo-relative test_*.py), content (complete Python source), "
    "and test_node (empty for the whole file, or e.g. TestClass::test_case). "
    "Leave poc_patch and poc_test_cmd empty in file mode. "
    "For other runners or edits to an existing test, set poc_file to null and supply a strict "
    "unified diff in poc_patch that applies on both trees, plus poc_test_cmd. "
    "Without a PoC use null and two empty strings."
)


def file_witness(spec: dict) -> tuple[str, str]:
    """New-file diffs cannot replace an existing file. No user-supplied shell in this mode."""
    if (
        not isinstance(spec, dict)
        or not {"path", "content"} <= spec.keys() <= {"path", "content", "test_node"}
        or not all(isinstance(value, str) for value in spec.values())
    ):
        raise ValueError("Invalid poc_file fields")
    path, content, node = spec["path"], spec["content"], spec.get("test_node", "")
    if not re.fullmatch(r"(?:[A-Za-z0-9_][A-Za-z0-9_.-]*/)*test_[A-Za-z0-9_]+\.py", path):
        raise ValueError("poc_file must name a new repo-relative test_*.py")
    if node and not re.fullmatch(r"[A-Za-z_]\w*(?:::[A-Za-z_]\w*)*", node, re.ASCII):
        raise ValueError("Invalid pytest test_node")
    if not content.strip() or "\0" in content or "\r" in content.replace("\r\n", ""):
        raise ValueError("Expected nonempty Python test source")
    source = content.replace("\r\n", "\n")
    lines = source.removesuffix("\n").split("\n")
    patch = (
        f"diff --git a/{path} b/{path}\nnew file mode 100644\n"
        f"--- /dev/null\n+++ b/{path}\n@@ -0,0 +1,{len(lines)} @@\n"
        + "".join(f"+{line}\n" for line in lines)
    )
    return patch, f"python -m pytest -q {path}" + (f"::{node}" if node else "")
