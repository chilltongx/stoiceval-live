"""Read-only GitHub merged-PR discovery with automatic 1,000-result window bisection."""

from __future__ import annotations

from datetime import datetime, timedelta
import json
import os
import subprocess
import time
from typing import Any, Callable
import urllib.error
import urllib.request

from stoiceval_live.utils import format_iso, parse_instant

MERGED_PRS_GRAPHQL = """query($q:String!, $after:String, $owner:String!, $name:String!) {
  repository(owner:$owner,name:$name){nameWithOwner}
  search(query:$q,type:ISSUE,first:50,after:$after) {
    issueCount pageInfo{hasNextPage endCursor}
    nodes{... on PullRequest {
      number title mergedAt repository{nameWithOwner}
      labels(first:20){nodes{name}}
      closingIssuesReferences(first:20){
        pageInfo{hasNextPage}
        nodes{number title repository{nameWithOwner} labels(first:20){nodes{name}}}
      }
    }}
  }
}"""


def _graphql_via_http(
    query: str,
    variables: dict[str, Any],
    token: str,
    timeout_sec: int = 90,
) -> dict[str, Any]:
    body = json.dumps({"query": query, "variables": variables}).encode("utf-8")
    req = urllib.request.Request(
        "https://api.github.com/graphql",
        data=body,
        headers={
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
            "User-Agent": "stoiceval-live",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _graphql_via_gh(
    query: str,
    variables: dict[str, Any],
    timeout_sec: int = 90,
) -> dict[str, Any]:
    cmd = ["gh", "api", "graphql", "-f", f"query={query}"]
    for key, val in variables.items():
        if val is not None:
            cmd.extend(["-f", f"{key}={val}"])
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_sec)
    if proc.returncode != 0:
        err = next(
            (line for line in proc.stderr.splitlines() if line.startswith("gh:")),
            proc.stderr[-400:] or "gh api graphql failed",
        )
        raise RuntimeError(f"GitHub GraphQL error: {err}")
    return json.loads(proc.stdout)


def fetch_graphql_page(
    repo: str,
    start: datetime,
    end: datetime,
    after: str | None = None,
    *,
    timeout_sec: int = 90,
) -> dict[str, Any]:
    owner, name = repo.split("/", 1)
    q = (
        f"repo:{repo} is:pr is:merged "
        f"merged:{format_iso(start)}..{format_iso(end)} sort:created-asc"
    )
    variables = {"owner": owner, "name": name, "q": q, "after": after}
    token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
    if token:
        response = _graphql_via_http(MERGED_PRS_GRAPHQL, variables, token, timeout_sec)
    else:
        response = _graphql_via_gh(MERGED_PRS_GRAPHQL, variables, timeout_sec)
    repo_info = (response.get("data") or {}).get("repository") or {}
    if response.get("errors") or repo_info.get("nameWithOwner", "").lower() != repo.lower():
        raise RuntimeError("Repository unavailable or partial GitHub GraphQL response")
    return response["data"]["search"]


def discover_merged_prs(
    repo: str,
    start: datetime,
    end: datetime,
    *,
    fetch_page: Callable[[str, datetime, datetime, str | None], dict[str, Any]] = fetch_graphql_page,
) -> list[dict[str, Any]]:
    """Fetch all PRs merged in [start, end], recursively bisecting if >1,000 results."""
    first = fetch_page(repo, start, end, None)
    if int(first.get("issueCount", 0)) > 1000:
        if start >= end:
            raise RuntimeError("GitHub search cap reached inside a single second")
        delta = end - start
        mid = start + timedelta(seconds=int(delta.total_seconds() // 2))
        left = discover_merged_prs(repo, start, mid, fetch_page=fetch_page)
        right = discover_merged_prs(
            repo, mid + timedelta(seconds=1), end, fetch_page=fetch_page
        )
        dedup = {int(pr["number"]): pr for pr in [*left, *right]}
        return list(dedup.values())

    rows: dict[int, dict[str, Any]] = {}
    seen_cursors: set[str] = set()
    page = first
    while True:
        for pr in page.get("nodes") or []:
            merged_at = parse_instant(pr["mergedAt"])
            pr_repo = (pr.get("repository") or {}).get("nameWithOwner", "")
            if (
                merged_at < start
                or merged_at > end
                or pr_repo.lower() != repo.lower()
            ):
                raise RuntimeError("Unexpected PR outside requested merge window")
            rows[int(pr["number"])] = pr
        page_info = page.get("pageInfo") or {}
        if not page_info.get("hasNextPage"):
            break
        cursor = page_info.get("endCursor")
        if not cursor or cursor in seen_cursors:
            raise RuntimeError("Invalid or cyclic GitHub pagination cursor")
        seen_cursors.add(cursor)
        page = fetch_page(repo, start, end, cursor)

    expected = int(first.get("issueCount", 0))
    if len(rows) != expected or len(rows) != int(page.get("issueCount", 0)):
        raise RuntimeError("Merge window count drifted during pagination; retry required")
    return list(rows.values())


def _is_transient_error(exc: Exception) -> bool:
    if isinstance(exc, (subprocess.TimeoutExpired, TimeoutError, urllib.error.URLError)):
        return True
    if isinstance(exc, urllib.error.HTTPError):
        return exc.code in {429, 500, 502, 503, 504}
    msg = str(exc).lower()
    if any(tok in msg for tok in ("http 404", "not found", "http 422", "http 401")):
        return False
    return any(
        tok in msg
        for tok in (
            "http 429",
            "http 500",
            "http 502",
            "http 503",
            "http 504",
            "rate limit",
            "timed out",
            "timeout",
            "connection reset",
            "bad gateway",
            "service unavailable",
        )
    )


def github_rest_get(endpoint: str, *, retries: int = 3, timeout_sec: int = 80) -> Any:
    """Read-only GitHub REST API GET via GITHUB_TOKEN or `gh api` with backoff."""
    token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
    clean = endpoint.lstrip("/")
    last_exc: Exception | None = None
    for attempt in range(max(1, retries)):
        try:
            if token:
                req = urllib.request.Request(
                    f"https://api.github.com/{clean}",
                    headers={
                        "Authorization": f"Bearer {token}",
                        "Accept": "application/vnd.github+json",
                        "User-Agent": "stoiceval-live",
                    },
                )
                with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                    return json.loads(resp.read().decode("utf-8"))
            proc = subprocess.run(
                ["gh", "api", clean],
                capture_output=True,
                text=True,
                timeout=timeout_sec,
                check=True,
            )
            return json.loads(proc.stdout)
        except Exception as exc:
            last_exc = exc
            if attempt + 1 >= retries or not _is_transient_error(exc):
                raise
            time.sleep(min(2.0**attempt, 4.0))
    raise RuntimeError(f"GitHub REST request failed: {last_exc}")
