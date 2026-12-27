"""Zero-token closed-loop authoring pitfall memory with BilingualBM25 retrieval."""

from __future__ import annotations

import collections
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any, Iterable

from stoiceval_live.utils import atomic_write_json, sha256_json, utc_now_iso

_ASCII_WORD_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_./:-]*")
_CAMEL_SPLIT_RE = re.compile(r"[A-Z]+(?=[A-Z][a-z]|\b)|[A-Z]?[a-z]+|[0-9]+")
_CJK_RUN_RE = re.compile(r"[\u4e00-\u9fff]+")

STOPWORDS = frozenset(
    {
        "the",
        "and",
        "for",
        "with",
        "that",
        "this",
        "from",
        "into",
        "when",
        "only",
        "not",
        "are",
        "was",
        "were",
        "have",
        "has",
        "had",
        "will",
        "should",
        "must",
        "can",
        "may",
        "use",
        "using",
        "file",
        "code",
        "test",
        "tests",
    }
)


def normalize_path_prefixes(paths: Iterable[str]) -> list[str]:
    prefixes: set[str] = set()
    for raw in paths:
        clean = str(raw).strip().lstrip("./").replace("\\", "/")
        parts = [p for p in clean.split("/") if p]
        if not parts:
            continue
        depth = min(len(parts) - 1, 3) if "." in parts[-1] else min(len(parts), 3)
        if depth > 0:
            prefixes.add("/".join(parts[:depth]))
    return sorted(prefixes)[:8]


def tokenize_bilingual(text: str, *, drop_stopwords: bool = True) -> list[str]:
    """Tokenize mixed English/Chinese technical text into searchable BM25 terms."""
    if not text:
        return []
    tokens: list[str] = []
    for match in _ASCII_WORD_RE.finditer(text):
        raw = match.group(0).strip(".:/-_")
        if not raw:
            continue
        low = raw.lower()
        if len(low) >= 2 and not (drop_stopwords and low in STOPWORDS):
            tokens.append(low)
        for part in re.split(r"[/._:-]+", raw):
            if not part:
                continue
            pl = part.lower()
            if pl != low and len(pl) >= 2 and not (drop_stopwords and pl in STOPWORDS):
                tokens.append(pl)
            for camel in _CAMEL_SPLIT_RE.findall(part):
                cl = camel.lower()
                if cl != pl and len(cl) >= 2 and not (drop_stopwords and cl in STOPWORDS):
                    tokens.append(cl)
    for match in _CJK_RUN_RE.finditer(text):
        run = match.group(0)
        if len(run) == 1:
            if not (drop_stopwords and run in STOPWORDS):
                tokens.append(run)
        else:
            for idx in range(len(run) - 1):
                bg = run[idx : idx + 2]
                if not (drop_stopwords and bg in STOPWORDS):
                    tokens.append(bg)
    return tokens


def _path_affinity(
    query_prefixes: list[str], doc_prefixes: list[str], scope_level: str
) -> float:
    if not query_prefixes or not doc_prefixes:
        return 1.0
    for qp in query_prefixes:
        for dp in doc_prefixes:
            if qp == dp or qp.startswith(dp + "/") or dp.startswith(qp + "/"):
                return 1.6
    return 1.0 if scope_level == "repo" else 0.35


class BilingualBM25:
    """Weighted-field BM25 retriever with submodule path affinity."""

    def __init__(
        self,
        docs: list[dict[str, Any]],
        field_weights: dict[str, float] | None = None,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        self.docs = docs
        self.weights = field_weights or {
            "title": 3.0,
            "topic": 2.5,
            "path_prefixes": 2.5,
            "applicability": 1.5,
            "statement": 1.0,
        }
        self.k1 = k1
        self.b = b
        self._doc_tfs: list[dict[str, float]] = []
        self._doc_lens: list[float] = []
        df: dict[str, int] = collections.Counter()

        for doc in docs:
            tf: dict[str, float] = collections.defaultdict(float)
            seen: set[str] = set()
            for field, weight in self.weights.items():
                val = doc.get(field)
                if isinstance(val, list):
                    val = " ".join(str(x) for x in val)
                if not isinstance(val, str) or not val:
                    continue
                for tok in tokenize_bilingual(val):
                    tf[tok] += weight
                    seen.add(tok)
            for tok in seen:
                df[tok] += 1
            self._doc_tfs.append(dict(tf))
            self._doc_lens.append(sum(tf.values()) or 1.0)

        self._n = len(docs)
        self._avgdl = (sum(self._doc_lens) / self._n) if self._n else 1.0
        self._idf = {
            tok: math.log(1.0 + (self._n - freq + 0.5) / (freq + 0.5))
            for tok, freq in df.items()
        }

    def score(
        self, query: str, *, paths: Iterable[str] | None = None
    ) -> list[tuple[float, dict[str, Any]]]:
        q_tokens = tokenize_bilingual(query)
        q_prefixes = normalize_path_prefixes(paths or ())
        if not q_tokens and not q_prefixes:
            return [(0.0, d) for d in self.docs]
        q_counts = collections.Counter(q_tokens)
        scored: list[tuple[float, dict[str, Any]]] = []
        for idx, doc in enumerate(self.docs):
            tf_map = self._doc_tfs[idx]
            dl = self._doc_lens[idx]
            s = 0.0
            for tok, qf in q_counts.items():
                tf = tf_map.get(tok, 0.0)
                if tf <= 0:
                    continue
                idf = self._idf.get(tok, 0.0)
                denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / self._avgdl))
                s += idf * ((tf * (self.k1 + 1.0)) / denom) * min(qf, 3)
            if s > 0:
                s *= _path_affinity(
                    q_prefixes,
                    doc.get("path_prefixes") or [],
                    str(doc.get("scope_level") or "module"),
                )
            scored.append((s, doc))
        scored.sort(key=lambda pair: (-pair[0], str(pair[1].get("id", ""))))
        return scored

    def search(
        self,
        query: str,
        *,
        limit: int | None = None,
        max_chars: int = 2600,
        repo: str | None = None,
        paths: Iterable[str] | None = None,
        min_score: float = 2.0,
        allowed_statuses: Iterable[str] = ("active",),
    ) -> list[dict[str, Any]]:
        ranked = self.score(query, paths=paths)
        has_query = bool((query or "").strip())
        allowed = set(allowed_statuses)
        results: list[dict[str, Any]] = []
        used_chars = 0
        for sc, doc in ranked:
            if has_query and (sc <= 0 or sc < min_score):
                continue
            if doc.get("status", "active") not in allowed:
                continue
            if repo and doc.get("repo") not in {repo.lower(), "*"}:
                continue
            item = {**doc, "_score": round(sc, 4)}
            est = len(json.dumps(item, ensure_ascii=False))
            if results and used_chars + est > max_chars:
                continue
            results.append(item)
            used_chars += est
            if limit is not None and len(results) >= limit:
                break
        return results


def _classify_pitfall_topic(text: str) -> str:
    low = text.lower()
    if any(k in low for k in ("monkeypatch", "mock", "stub", "private", "internal")):
        return "overfitted-test-coupling"
    if any(k in low for k in ("exception", "raises", "error type", "status code")):
        return "missing-error-contract"
    if any(k in low for k in ("default", "signature", "parameter", "arg", "export")):
        return "missing-api-signature"
    if any(k in low for k in ("weak_verifier", "reward_hack", "hardcode", "mutant")):
        return "weak-verifier-coverage"
    if any(k in low for k in ("leak", "reference", "pr link", "commit")):
        return "spec-leakage"
    return "spec-ambiguity"


REVIEW_RULE_TEXT: dict[str, str] = {
    "label-from-nit": "If every maintainer anchor behind a request_changes/reject label is a nit, style or wording note, drop the task; such labels are not blocking defects.",
    "label-from-question": "If the label rests only on a maintainer question, check whether the author's reply or a later code change shows a real defect; otherwise do not use it as a blocking label.",
    "label-from-preference": "If the anchors express design or API-shape preference without a failing input or contract violation, treat the label as unsupported.",
    "label-from-test-request": "If the anchors only ask for more tests or diagnostic assertions, the patch is not shown defective; move the task out of the blocking classes.",
    "non-technical-reject": "A reject must rest on a technical or architectural reason; maintenance scope, ownership or process comments are merge policy, not defects.",
    "approval-missed-defect": "Maintainer approval does not prove the patch is clean; require a blind bug-hunt with an executable PoC before freezing a merge_ready task.",
    "anchor-misaligned": "Anchors must belong to the snapshot commit and point at lines that still match the diff; re-resolve comments against the snapshot before grading localization.",
    "context-drift": "PR_CONTEXT must describe the snapshot, not the post-review state; strip CI widgets, rerun commands and review narration.",
    "context-leakage": "PR_CONTEXT must not expose mentions, PR/issue links, commit hashes or the final outcome.",
    "hardware-mismatch": "Drop tasks that depend on hardware beyond the assigned GPU (Hopper/Blackwell kernels, multi-GPU, ROCm).",
    "env-unrunnable": "A PoC that fails on import, collection or missing build artifacts proves nothing; fix the environment before scoring.",
    "grader-reason-mismatch": "A correct decision with an unrelated reason must not earn full credit; require anchor hit or a verified PoC.",
}


def _classify_review_pitfall_topic(text: str) -> str | None:
    low = text.lower()
    rules = (
        ("grader-reason-mismatch", ("reason mismatch", "full credit", "unrelated finding", "not any of the")),
        ("env-unrunnable", ("env_error", "modulenotfound", "no module named", "unrunnable", "_version.py")),
        ("hardware-mismatch", ("rtx 4090", "hardware", "blackwell", "hopper", "sm100", "sm90")),
        ("context-leakage", ("@mention", "github url", "pr/issue", "outcome spoiler", "leak")),
        ("context-drift", ("ci widget", "rerun", "per review", "description drift", "attribution", "ci status")),
        ("approval-missed-defect", ("merge_ready", "approved", "latent defect", "missed defect")),
        ("anchor-misaligned", ("anchor path", "anchor mismatch", "misaligned", "line mismatch", "outdated")),
        ("non-technical-reject", ("maintenance scope", "not maintained", "stale", "duplicate", "superseded", "disclaimer")),
        ("label-from-test-request", ("coverage", "add a test", "diagnostic assertion", "mdtest", "test request")),
        ("label-from-question", ("question", "asks why", "asks whether", "no failing input")),
        ("label-from-preference", ("preference", "prefer", "api shape", "design discussion", "naming", "rename")),
        ("label-from-nit", ("nit", "style", "wording", "formatting", "typo")),
    )
    for topic, keys in rules:
        if any(k in low for k in keys):
            return topic
    return None


_GITHUB_URL_RE = re.compile(
    r"https?://github\.com/[^/\s]+/[^/\s]+/(?:pull|commit|issues)/\S*"
)
_PR_OR_ISSUE_NUM_RE = re.compile(
    r"(?:\b(?:PR|pull\s+request|issue)\s*#?\d+\b|#\d{3,}\b)",
    re.IGNORECASE,
)
_COMMIT_SHA_RE = re.compile(r"\b(?=[0-9a-f]{7,40}\b)(?=.*[a-f])(?=.*[0-9])[0-9a-f]{7,40}\b")
_FILE_PATH_RE = re.compile(
    r"(?:^|[\s`'\"(])((?:[A-Za-z0-9_.-]+/)+[A-Za-z0-9_.-]+\.(?:py|rs|go|ts|tsx|js|jsx|c|cc|cpp|h|hpp|java|md|rst|toml|ya?ml|json))\b"
)
_PRIVATE_SYMBOL_RE = re.compile(r"\b(_[a-zA-Z][a-zA-Z0-9_]{2,})\b")
_GENERIC_BASENAMES = frozenset(
    {"__init__.py", "utils.py", "config.py", "main.py", "index.ts", "index.js", "mod.rs", "lib.rs"}
)


def check_pitfall_hygiene(
    statement: str,
    *,
    source_task_id: str = "",
    source_pr: int | None = None,
    source_paths: Iterable[str] = (),
    extra_forbidden_symbols: Iterable[str] = (),
) -> list[str]:
    """Deterministic Gate-3-style hygiene check blocking case-specific leakage in pitfall rules."""
    text = statement or ""
    violations: list[str] = []

    if _GITHUB_URL_RE.search(text):
        violations.append("contains upstream GitHub PR/commit/issue URL")

    if _PR_OR_ISSUE_NUM_RE.search(text):
        violations.append("contains explicit PR or issue number reference")
    elif source_pr is not None and re.search(
        rf"(?:#|pr[-_\s#]*){re.escape(str(source_pr))}\b", text, re.IGNORECASE
    ):
        violations.append(f"leaks source PR number {source_pr}")

    if source_task_id and len(source_task_id) >= 6 and source_task_id in text:
        violations.append(f"leaks source task_id {source_task_id}")

    shas = _COMMIT_SHA_RE.findall(text)
    if shas:
        violations.append(f"contains commit SHA literal ({shas[0]})")

    path_hits = _FILE_PATH_RE.findall(text)
    if path_hits:
        violations.append(f"contains concrete file path ({path_hits[0]})")
    else:
        for raw in source_paths:
            fname = Path(str(raw)).name
            if (
                fname not in _GENERIC_BASENAMES
                and len(fname) >= 6
                and re.search(rf"(?<![A-Za-z0-9_./-]){re.escape(fname)}(?![A-Za-z0-9_.-])", text)
            ):
                violations.append(f"leaks source filename ({fname})")
                break

    priv_hits = [
        sym
        for sym in _PRIVATE_SYMBOL_RE.findall(text)
        if not (sym.startswith("__") and sym.endswith("__"))
    ]
    if priv_hits:
        violations.append(f"contains private symbol name ({priv_hits[0]})")

    for sym in extra_forbidden_symbols:
        s = str(sym).strip()
        if len(s) >= 4 and re.search(rf"\b{re.escape(s)}\b", text):
            violations.append(f"contains forbidden symbol ({s})")
            break

    return violations


class PitfallMemoryStore:
    """Deterministic zero-token memory store that distills review/arbitration lessons."""

    def __init__(self, root_dir: Path) -> None:
        self.root_dir = Path(root_dir)
        self.snapshot_path = self.root_dir / "snapshot.json"

    def load_snapshot(self) -> dict[str, Any]:
        if not self.snapshot_path.is_file():
            return {
                "track": "authoring",
                "updated_at": None,
                "snapshot_hash": None,
                "facts": {},
            }
        return json.loads(self.snapshot_path.read_text(encoding="utf-8"))

    def record_lesson(
        self,
        *,
        repo: str,
        source_task_id: str,
        source_pr: int | None,
        paths: list[str],
        findings: list[str],
        improvements: list[str],
        kind: str = "review_feedback",
        topic: str | None = None,
        source_snapshot_ts: str | None = None,
        initial_status: str = "active",
        enforce_hygiene: bool = False,
        extra_forbidden_symbols: Iterable[str] = (),
    ) -> dict[str, Any] | None:
        """Deterministically distill one review/arbitration outcome into a pitfall fact.

        Review-track kinds (`review_*`) use a review-specific topic taxonomy: a generic
        trigger->action rule plus <=200 chars of evidence, scoped to the whole repo.
        """
        notes = [item.strip() for item in (*improvements, *findings) if item and item.strip()]
        if not notes:
            return None
        review_kind = kind.startswith(("review_curation", "review_arbitration", "review_probe"))
        if review_kind:
            resolved_topic = (
                topic
                if topic in REVIEW_RULE_TEXT
                else _classify_review_pitfall_topic(" ".join(notes))
            )
            if resolved_topic is None:
                return None
            topic = resolved_topic
            evidence = (findings[0] if findings else notes[0]).strip()[:200]
            statement = f"{REVIEW_RULE_TEXT[topic]} Evidence: {evidence}"
            prefixes = []
        else:
            statement = " ".join(notes)[:500]
            topic = _classify_pitfall_topic(statement)
            prefixes = normalize_path_prefixes(paths)
        hygiene_violations = check_pitfall_hygiene(
            statement,
            source_task_id=source_task_id,
            source_pr=source_pr,
            source_paths=paths,
            extra_forbidden_symbols=extra_forbidden_symbols,
        )
        if enforce_hygiene and hygiene_violations:
            return None
        fact_id = hashlib.sha256(
            f"{repo.lower()}|{topic}|{prefixes}|{statement if review_kind else statement[:160]}".encode("utf-8")
        ).hexdigest()[:16]
        fact = {
            "id": f"pitfall-{fact_id}",
            "repo": repo.lower(),
            "topic": topic,
            "kind": kind,
            "scope_level": "module" if prefixes else "repo",
            "path_prefixes": prefixes,
            "title": f"{repo.split('/')[-1]}: {topic}",
            "statement": statement,
            "applicability": f"When authoring tasks touching {', '.join(prefixes) or repo}",
            "source_task_id": source_task_id,
            "source_pr": source_pr,
            "source_snapshot_ts": source_snapshot_ts,
            "status": initial_status,
            "hygiene_violations": hygiene_violations,
            "recorded_at": utc_now_iso(),
        }
        snap = self.load_snapshot()
        snap.setdefault("facts", {})[fact["id"]] = fact
        snap["updated_at"] = utc_now_iso()
        snap["snapshot_hash"] = sha256_json(snap["facts"])
        atomic_write_json(self.snapshot_path, snap)
        return fact

    def stage_lesson(
        self,
        *,
        enforce_hygiene: bool = True,
        **kwargs: Any,
    ) -> dict[str, Any] | None:
        """Stage a pitfall lesson as `candidate` pending holdout validation."""
        return self.record_lesson(
            initial_status="candidate",
            enforce_hygiene=enforce_hygiene,
            **kwargs,
        )

    def promote_fact(
        self,
        fact_id: str,
        *,
        reason: str = "validated",
        metrics: dict[str, Any] | None = None,
        check_hygiene: bool = True,
    ) -> dict[str, Any]:
        """Promote a candidate fact to `active` after hygiene and holdout validation."""
        snap = self.load_snapshot()
        facts = snap.setdefault("facts", {})
        if fact_id not in facts:
            raise KeyError(f"Pitfall fact not found: {fact_id}")
        fact = facts[fact_id]
        if check_hygiene:
            violations = check_pitfall_hygiene(
                str(fact.get("statement") or ""),
                source_task_id=str(fact.get("source_task_id") or ""),
                source_pr=fact.get("source_pr"),
                source_paths=fact.get("path_prefixes") or (),
            )
            if violations:
                raise ValueError(f"Cannot promote {fact_id}: hygiene violations {violations}")
        now = utc_now_iso()
        fact["status"] = "active"
        fact["promoted_at"] = now
        fact["promotion_reason"] = reason
        if metrics is not None:
            fact["validation_metrics"] = metrics
        snap.setdefault("history", []).append(
            {"ts": now, "action": "promote", "fact_id": fact_id, "reason": reason}
        )
        snap["updated_at"] = now
        snap["snapshot_hash"] = sha256_json(facts)
        atomic_write_json(self.snapshot_path, snap)
        return fact

    def rollback_fact(
        self,
        fact_id: str,
        *,
        reason: str = "rolled_back",
        metrics: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Roll back a candidate or active fact to `rolled_back`."""
        snap = self.load_snapshot()
        facts = snap.setdefault("facts", {})
        if fact_id not in facts:
            raise KeyError(f"Pitfall fact not found: {fact_id}")
        fact = facts[fact_id]
        now = utc_now_iso()
        fact["status"] = "rolled_back"
        fact["rolled_back_at"] = now
        fact["rollback_reason"] = reason
        if metrics is not None:
            fact["validation_metrics"] = metrics
        snap.setdefault("history", []).append(
            {"ts": now, "action": "rollback", "fact_id": fact_id, "reason": reason}
        )
        snap["updated_at"] = now
        snap["snapshot_hash"] = sha256_json(facts)
        atomic_write_json(self.snapshot_path, snap)
        return fact

    def audit_hygiene(self, *, quarantine: bool = False) -> dict[str, Any]:
        """Scan active/candidate facts for Gate-3 hygiene violations and optionally quarantine them."""
        snap = self.load_snapshot()
        facts = snap.get("facts") or {}
        checked = 0
        violating: list[dict[str, Any]] = []
        quarantined_ids: list[str] = []
        for fid, fact in sorted(facts.items()):
            if fact.get("status", "active") not in {"active", "candidate"}:
                continue
            checked += 1
            violations = check_pitfall_hygiene(
                str(fact.get("statement") or ""),
                source_task_id=str(fact.get("source_task_id") or ""),
                source_pr=fact.get("source_pr"),
                source_paths=fact.get("path_prefixes") or (),
            )
            if violations:
                violating.append({"fact_id": fid, "status": fact.get("status"), "violations": violations})
                if quarantine:
                    fact["status"] = "quarantined"
                    fact["hygiene_violations"] = violations
                    quarantined_ids.append(fid)
        if quarantine and quarantined_ids:
            now = utc_now_iso()
            snap.setdefault("history", []).append(
                {"ts": now, "action": "quarantine", "fact_ids": quarantined_ids}
            )
            snap["updated_at"] = now
            snap["snapshot_hash"] = sha256_json(facts)
            atomic_write_json(self.snapshot_path, snap)
        return {
            "checked": checked,
            "clean": checked - len(violating),
            "violating_count": len(violating),
            "quarantined_ids": quarantined_ids,
            "violations": violating,
        }

    def retrieve_for_task(
        self,
        *,
        repo: str,
        task_id: str,
        pr_number: int | None,
        query_text: str,
        paths: list[str],
        limit: int | None = None,
        max_chars: int = 2600,
        min_score: float = 1.5,
        as_of_ts: str | None = None,
        allowed_statuses: tuple[str, ...] = ("active",),
    ) -> tuple[str | None, list[dict[str, Any]]]:
        """Leakage-guarded retrieval: excludes same task/PR and future-timestamped pitfalls."""
        snap = self.load_snapshot()
        if snap.get("track") != "authoring":
            return None, []
        allowed_set = set(allowed_statuses)
        cutoff = str(as_of_ts or "").strip()
        pool = []
        for f in (snap.get("facts") or {}).values():
            if f.get("status", "active") not in allowed_set:
                continue
            if f.get("source_task_id") == task_id:
                continue
            if (
                pr_number is not None
                and f.get("source_pr") is not None
                and str(f.get("source_pr")) == str(pr_number)
            ):
                continue
            if cutoff:
                fact_ts = str(f.get("source_snapshot_ts") or "").strip()
                if fact_ts and fact_ts >= cutoff:
                    continue
            pool.append(f)
        if not pool:
            return snap.get("snapshot_hash"), []
        retriever = BilingualBM25(pool)
        hits = retriever.search(
            query_text,
            limit=limit,
            max_chars=max_chars,
            repo=repo,
            paths=paths,
            min_score=min_score,
            allowed_statuses=allowed_set,
        )
        # Rule floor: repo-scope review-track rule facts always apply (lexical overlap is not required).
        review_prefixes = ("review_curation", "review_arbitration", "review_probe")
        seen_ids = {h["id"] for h in hits}
        seen_topics = {h.get("topic") for h in hits}
        used_chars = sum(len(json.dumps(h, ensure_ascii=False)) for h in hits)
        floor = sorted(
            (
                f
                for f in pool
                if str(f.get("kind", "")).startswith(review_prefixes)
                and f.get("scope_level") == "repo"
                and f.get("repo") in {repo.lower(), "*"}
                and f["id"] not in seen_ids
            ),
            key=lambda f: str(f.get("recorded_at") or ""),
            reverse=True,
        )
        for f in floor:
            if limit is not None and len(hits) >= limit:
                break
            if f.get("topic") in seen_topics:
                continue
            item = {**f, "_score": 0.0}
            est = len(json.dumps(item, ensure_ascii=False))
            if hits and used_chars + est > max_chars:
                continue
            hits.append(item)
            seen_topics.add(f.get("topic"))
            used_chars += est
        compact = [
            {
                "id": h["id"],
                "topic": h["topic"],
                "scope_level": h.get("scope_level", "module"),
                "path_prefixes": h.get("path_prefixes", []),
                "title": h["title"],
                "statement": h["statement"],
                "applicability": h["applicability"],
                "source_snapshot_ts": h.get("source_snapshot_ts"),
                "recorded_at": h.get("recorded_at"),
                "score": h.get("_score"),
            }
            for h in hits
        ]
        return snap.get("snapshot_hash"), compact
