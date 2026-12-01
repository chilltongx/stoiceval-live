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
        limit: int = 4,
        max_chars: int = 2600,
        repo: str | None = None,
        paths: Iterable[str] | None = None,
        min_score: float = 2.0,
    ) -> list[dict[str, Any]]:
        ranked = self.score(query, paths=paths)
        has_query = bool((query or "").strip())
        results: list[dict[str, Any]] = []
        used_chars = 0
        for sc, doc in ranked:
            if has_query and (sc <= 0 or sc < min_score):
                continue
            if doc.get("status", "active") != "active":
                continue
            if repo and doc.get("repo") not in {repo.lower(), "*"}:
                continue
            item = {**doc, "_score": round(sc, 4)}
            est = len(json.dumps(item, ensure_ascii=False))
            if results and used_chars + est > max_chars:
                continue
            results.append(item)
            used_chars += est
            if len(results) >= limit:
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
    ) -> dict[str, Any] | None:
        """Deterministically distill one review/arbitration outcome into an active pitfall fact."""
        notes = [item.strip() for item in (*improvements, *findings) if item and item.strip()]
        if not notes:
            return None
        statement = " ".join(notes)[:500]
        topic = _classify_pitfall_topic(statement)
        prefixes = normalize_path_prefixes(paths)
        fact_id = hashlib.sha256(
            f"{repo.lower()}|{topic}|{prefixes}|{statement[:160]}".encode("utf-8")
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
            "status": "active",
            "recorded_at": utc_now_iso(),
        }
        snap = self.load_snapshot()
        snap.setdefault("facts", {})[fact["id"]] = fact
        snap["updated_at"] = utc_now_iso()
        snap["snapshot_hash"] = sha256_json(snap["facts"])
        atomic_write_json(self.snapshot_path, snap)
        return fact

    def retrieve_for_task(
        self,
        *,
        repo: str,
        task_id: str,
        pr_number: int | None,
        query_text: str,
        paths: list[str],
        limit: int = 4,
        max_chars: int = 2600,
        min_score: float = 1.5,
    ) -> tuple[str | None, list[dict[str, Any]]]:
        """Leakage-guarded retrieval: strictly excludes pitfalls from the same task or PR."""
        snap = self.load_snapshot()
        if snap.get("track") != "authoring":
            return None, []
        pool = [
            f
            for f in (snap.get("facts") or {}).values()
            if f.get("status", "active") == "active"
            and f.get("source_task_id") != task_id
            and (
                pr_number is None
                or f.get("source_pr") is None
                or str(f.get("source_pr")) != str(pr_number)
            )
        ]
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
        )
        compact = [
            {
                "id": h["id"],
                "topic": h["topic"],
                "scope_level": h.get("scope_level", "module"),
                "path_prefixes": h.get("path_prefixes", []),
                "title": h["title"],
                "statement": h["statement"],
                "applicability": h["applicability"],
                "score": h.get("_score"),
            }
            for h in hits
        ]
        return snap.get("snapshot_hash"), compact
