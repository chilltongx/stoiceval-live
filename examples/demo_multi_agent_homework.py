"""Backward-compatibility shim for `demo_multi_agent_review.py`.

Deprecated: use `python examples/demo_multi_agent_review.py` instead.
"""

from __future__ import annotations

import runpy
from pathlib import Path

if __name__ == "__main__":
    runpy.run_path(
        str(Path(__file__).with_name("demo_multi_agent_review.py")),
        run_name="__main__",
    )
