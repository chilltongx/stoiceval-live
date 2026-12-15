"""Tests for GitHub PR window bisection, SQLite queue watermarks, and AST test selection."""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

from stoiceval_live.select.selector import (
    eligible_closing_issue,
    extract_pytest_nodes,
    is_eligible_unlinked_pr,
)
from stoiceval_live.utils import UTC, format_iso
from stoiceval_live.watch.github import discover_merged_prs
from stoiceval_live.watch.queue import (
    commit_consumer_offset,
    connect_queue,
    read_queued_window,
    scan_repository,
)


def _pr(number: int, merged_at: datetime, repo: str = "acme/demo") -> dict:
    return {
        "number": number,
        "title": f"Fix retry handling #{number}",
        "mergedAt": format_iso(merged_at),
        "repository": {"nameWithOwner": repo},
        "labels": {"nodes": [{"name": "bug"}]},
        "closingIssuesReferences": {"pageInfo": {"hasNextPage": False}, "nodes": []},
    }


def test_discover_merged_prs_bisects_over_1000_cap() -> None:
    start = datetime(2026, 1, 1, 0, 0, 0, tzinfo=UTC)
    end = datetime(2026, 1, 1, 0, 10, 0, tzinfo=UTC)
    calls: list[tuple[datetime, datetime]] = []

    def fake_fetch(repo: str, s: datetime, e: datetime, after: str | None) -> dict:
        calls.append((s, e))
        if (e - s).total_seconds() > 350:
            return {"issueCount": 1200, "pageInfo": {"hasNextPage": False, "endCursor": None}, "nodes": []}
        pr_num = 1 if s == start else 2
        ts = s + timedelta(seconds=10)
        return {
            "issueCount": 1,
            "pageInfo": {"hasNextPage": False, "endCursor": None},
            "nodes": [_pr(pr_num, ts, repo)],
        }

    rows = discover_merged_prs("acme/demo", start, end, fetch_page=fake_fetch)
    assert len(calls) == 3
    assert sorted(r["number"] for r in rows) == [1, 2]


def test_queue_scan_overlap_and_consumer_watermarks(tmp_path: Path) -> None:
    db = connect_queue(tmp_path)
    try:
        t0 = datetime(2026, 2, 10, 12, 0, 0, tzinfo=UTC)
        prs = [_pr(101, t0 - timedelta(days=2)), _pr(102, t0 - timedelta(days=1))]

        def fake_fetch(repo: str, s: datetime, e: datetime) -> list[dict]:
            return [p for p in prs if s <= datetime.fromisoformat(p["mergedAt"].replace("Z", "+00:00")) <= e]

        scan_repository(db, "acme/demo", t0, fetch=fake_fetch, bootstrap_days=5)
        win = read_queued_window(db, "acme/demo", "eval-a", t0 - timedelta(days=5), limit=1)
        assert win is not None
        assert win["repositories"]["acme/demo"]["queued_prs"] == 1

        high_row = win["new_rows"]["acme/demo"][1]
        commit_consumer_offset(db, "acme/demo", "acme/demo", 0)  # unrelated consumer
        commit_consumer_offset(db, "eval-a", "acme/demo", high_row)

        win2 = read_queued_window(db, "acme/demo", "eval-a", t0 - timedelta(days=5), limit=5)
        assert win2 is not None
        assert win2["repositories"]["acme/demo"]["queued_prs"] == 1
        commit_consumer_offset(db, "eval-a", "acme/demo", win2["new_rows"]["acme/demo"][1])

        assert read_queued_window(db, "acme/demo", "eval-a", t0 - timedelta(days=5), limit=5) is None
    finally:
        db.close()


def test_extract_pytest_nodes_prefers_unskipped_and_maps_classes() -> None:
    source = """
import pytest

def test_existing_ok():
    assert 1 == 1

class TestParser:
    @pytest.mark.skip(reason="external")
    def test_skipped_case(self):
        assert False

    def test_added_behavior(self):
        assert 2 + 2 == 4
"""
    patch = """@@ -7,6 +7,7 @@
     @pytest.mark.skip(reason="external")
     def test_skipped_case(self):
         assert False
+
     def test_added_behavior(self):
+        assert 2 + 2 == 4
"""
    selected, controls = extract_pytest_nodes("tests/test_parser.py", source, patch)
    assert selected == ["tests/test_parser.py::TestParser::test_added_behavior"]
    assert controls == ["tests/test_parser.py::test_existing_ok"]


def test_security_and_docs_prs_are_filtered_out() -> None:
    sec_pr = {
        "number": 10,
        "title": "Fix SSRF vulnerability CVE-2026-9999",
        "labels": {"nodes": [{"name": "security"}]},
        "closingIssuesReferences": {
            "pageInfo": {"hasNextPage": False},
            "nodes": [
                {
                    "number": 9,
                    "title": "SSRF bypass",
                    "repository": {"nameWithOwner": "acme/demo"},
                    "labels": {"nodes": []},
                }
            ],
        },
    }
    docs_pr = {
        "number": 11,
        "title": "docs: fix typo in README",
        "labels": {"nodes": [{"name": "documentation"}]},
        "closingIssuesReferences": {"pageInfo": {"hasNextPage": False}, "nodes": []},
    }
    good_unlinked = {
        "number": 12,
        "title": "Fix race condition during stream shutdown drain",
        "labels": {"nodes": [{"name": "bug"}]},
        "closingIssuesReferences": {"pageInfo": {"hasNextPage": False}, "nodes": []},
    }
    assert eligible_closing_issue("acme/demo", sec_pr) is None
    assert is_eligible_unlinked_pr(docs_pr) is False
    assert is_eligible_unlinked_pr(good_unlinked) is True

    # Non-exploit PRs mentioning SQL SECURITY or dependency injection should NOT be falsely blocked
    sql_sec_pr = {
        "number": 13,
        "title": "fix(postgres): support SQL SECURITY DEFINER and dependency injection",
        "labels": {"nodes": [{"name": "bug"}]},
        "closingIssuesReferences": {"pageInfo": {"hasNextPage": False}, "nodes": []},
    }
    assert is_eligible_unlinked_pr(sql_sec_pr) is True
