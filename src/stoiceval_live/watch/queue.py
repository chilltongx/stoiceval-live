"""Durable SQLite WAL queue, overlapping scan cursors, and consumer watermarks."""

from __future__ import annotations

from datetime import datetime, timedelta
import json
from pathlib import Path
import sqlite3
import threading
from typing import Any, Callable

from stoiceval_live.utils import format_iso, parse_instant
from stoiceval_live.watch.github import discover_merged_prs

_INITIALIZED_DBS: set[str] = set()
_INITIALIZED_LOCK = threading.Lock()

SCHEMA_DDL = """
CREATE TABLE IF NOT EXISTS origins(
    repo TEXT PRIMARY KEY,
    initial_since TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS cursors(
    repo TEXT PRIMARY KEY,
    scanned_until TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS candidates(
    repo TEXT,
    number INTEGER,
    merged_at TEXT,
    source TEXT,
    state TEXT NOT NULL DEFAULT 'queued',
    reason TEXT,
    recipe TEXT,
    artifact TEXT,
    last_attempt TEXT,
    PRIMARY KEY(repo, number)
);
CREATE TABLE IF NOT EXISTS live_task_versions(
    repo TEXT,
    number INTEGER,
    version TEXT,
    task_id TEXT,
    state TEXT NOT NULL,
    result_json TEXT NOT NULL,
    PRIMARY KEY(repo, number, version)
);
CREATE TABLE IF NOT EXISTS live_offsets(
    consumer TEXT,
    repo TEXT,
    seen_row INTEGER NOT NULL,
    PRIMARY KEY(consumer, repo)
);
CREATE TABLE IF NOT EXISTS live_screened(
    repo TEXT,
    number INTEGER,
    selector TEXT,
    recipe TEXT,
    PRIMARY KEY(repo, number, selector)
);
CREATE TABLE IF NOT EXISTS scans(
    repo TEXT PRIMARY KEY,
    attempted_at TEXT,
    error TEXT
);
"""


def connect_queue(state_dir: Path) -> sqlite3.Connection:
    state_dir = Path(state_dir)
    state_dir.mkdir(parents=True, exist_ok=True)
    db_path = (state_dir / "watch.sqlite").resolve()
    existed = db_path.exists()
    db = sqlite3.connect(db_path, timeout=30)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA busy_timeout=30000")
    db.execute("PRAGMA synchronous=NORMAL")
    key = str(db_path)
    need_init = not existed
    if not need_init:
        with _INITIALIZED_LOCK:
            need_init = key not in _INITIALIZED_DBS
    if need_init:
        with _INITIALIZED_LOCK:
            if not existed or key not in _INITIALIZED_DBS:
                db.execute("PRAGMA journal_mode=WAL")
                db.executescript(SCHEMA_DDL)
                _INITIALIZED_DBS.add(key)
    return db


def scan_repository(
    db: sqlite3.Connection,
    repo: str,
    now: datetime,
    *,
    window: tuple[datetime, datetime] | None = None,
    fetch: Callable[[str, datetime, datetime], list[dict[str, Any]]] = discover_merged_prs,
    bootstrap_days: int = 15,
    overlap_hours: int = 24,
    chunk_days: int = 7,
    earliest: datetime | None = None,
) -> int:
    """Scan merged PRs in bounded chunks, replaying an overlap window to survive index lag."""
    repo = repo.strip().lower()
    previous = db.execute(
        "SELECT scanned_until FROM cursors WHERE repo=?", (repo,)
    ).fetchone()
    if window is not None:
        start, stop = window
    elif previous is not None:
        start = parse_instant(previous[0]) - timedelta(hours=overlap_hours)
        stop = now
    else:
        with db:
            db.execute(
                "INSERT OR IGNORE INTO origins VALUES(?,?)",
                (repo, format_iso(now - timedelta(days=bootstrap_days))),
            )
        origin = db.execute(
            "SELECT initial_since FROM origins WHERE repo=?", (repo,)
        ).fetchone()
        start, stop = parse_instant(origin[0]), now

    if earliest is not None:
        start = max(start, earliest)

    ingested = 0
    while start < stop:
        end = min(stop, start + timedelta(days=chunk_days))
        pulls = fetch(repo, start, end)
        with db:
            for pr in pulls:
                merged_at = parse_instant(pr["mergedAt"])
                if earliest is not None and merged_at < earliest:
                    continue
                if window is not None and not (window[0] <= merged_at <= window[1]):
                    continue
                encoded = json.dumps(pr, sort_keys=True, ensure_ascii=False)
                db.execute(
                    """INSERT INTO candidates(repo, number, merged_at, source)
                    VALUES(?, ?, ?, ?)
                    ON CONFLICT(repo, number) DO UPDATE SET
                        source = excluded.source,
                        state = 'queued'
                    WHERE candidates.state != 'accepted'
                      AND candidates.source != excluded.source""",
                    (repo, int(pr["number"]), pr["mergedAt"], encoded),
                )
                ingested += 1
            if window is None:
                db.execute(
                    """INSERT INTO cursors VALUES(?, ?)
                    ON CONFLICT(repo) DO UPDATE SET
                        scanned_until = max(scanned_until, excluded.scanned_until)""",
                    (repo, format_iso(end)),
                )
        start = end
    return ingested


def read_queued_window(
    db: sqlite3.Connection,
    repo: str,
    consumer: str,
    since: datetime,
    limit: int = 8,
) -> dict[str, Any] | None:
    """Read a bounded batch of unseen candidate rows without advancing the watermark."""
    repo = repo.strip().lower()
    with db:
        db.execute("INSERT OR IGNORE INTO live_offsets VALUES(?, ?, 0)", (consumer, repo))
    low = int(
        db.execute(
            "SELECT seen_row FROM live_offsets WHERE consumer=? AND repo=?",
            (consumer, repo),
        ).fetchone()[0]
    )
    rows = db.execute(
        """SELECT rowid, merged_at FROM candidates
        WHERE repo=? AND rowid>? AND merged_at>=?
        ORDER BY rowid LIMIT ?""",
        (repo, low, format_iso(since), limit),
    ).fetchall()
    if not rows:
        return None
    return {
        "since": format_iso(since),
        "until": max(str(row["merged_at"]) for row in rows),
        "repositories": {repo: {"queued_prs": len(rows)}},
        "new_rows": {repo: [low, int(rows[-1]["rowid"])]},
    }


def commit_consumer_offset(
    db: sqlite3.Connection,
    consumer: str,
    repo: str,
    seen_row: int,
) -> None:
    repo = repo.strip().lower()
    with db:
        db.execute(
            """INSERT INTO live_offsets VALUES(?, ?, ?)
            ON CONFLICT(consumer, repo) DO UPDATE SET
                seen_row = max(seen_row, excluded.seen_row)""",
            (consumer, repo, int(seen_row)),
        )


def record_task_version(
    db: sqlite3.Connection,
    repo: str,
    pr_number: int,
    version: str,
    task_id: str,
    state: str,
    result: dict[str, Any],
) -> None:
    with db:
        db.execute(
            """INSERT OR REPLACE INTO live_task_versions
            VALUES(?, ?, ?, ?, ?, ?)""",
            (
                repo.strip().lower(),
                int(pr_number),
                version,
                task_id,
                state,
                json.dumps(result, ensure_ascii=False, sort_keys=True),
            ),
        )


def queue_status(db: sqlite3.Connection) -> dict[str, Any]:
    counts = {
        str(state): int(cnt)
        for state, cnt in db.execute(
            "SELECT state, count(*) FROM candidates GROUP BY state"
        )
    }
    scans = [
        dict(row)
        for row in db.execute(
            """SELECT scans.*, cursors.scanned_until
            FROM scans LEFT JOIN cursors USING(repo) ORDER BY repo"""
        )
    ]
    versions = [
        {
            "repo": row["repo"],
            "pr": row["number"],
            "version": row["version"],
            "task_id": row["task_id"],
            "state": row["state"],
            "result": json.loads(row["result_json"]),
        }
        for row in db.execute(
            "SELECT * FROM live_task_versions ORDER BY repo, number, task_id"
        )
    ]
    return {
        "counts": counts,
        "scans": scans,
        "live_evaluations": versions,
    }
