"""Anthropic Dream-inspired 3-tier offline consolidation & retrieval for Authoring KB.

Implements the 4-phase Dream memory maintenance cycle over TraceDance authoring badcases:
1. `Orient`: Survey active KB hierarchy (`global` -> `runner` -> `repo`), budgets, and utility decay.
2. `Gather Signal`: Filter primary-evidence-backed badcase anchors and normalize temporal markers.
3. `Consolidate`: Merge cross-PR duplicates into `Trigger -> Action` rules, record relations,
   and enforce deterministic Gate-3 hygiene against all contributing PRs/tasks.
4. `Prune & Index`: Cap per-tier rule counts, drop stale/low-utility rules, rebuild a compact
   `INDEX.md` (<=120 lines), write to `staging/<version_id>/`, and promote safely to `active/`.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
from pathlib import Path
import re
import shutil
from typing import Any, Callable, Iterable

from stoiceval_live.memory.authoring_tracedance import (
    AUTHORING_ANCHORS,
    TIERS,
    AnchorSpec,
    AuthoringBadcase,
    build_emergent_anchor_spec,
    infer_archetype,
    infer_repo_from_task_id,
    infer_runner,
)
from stoiceval_live.memory.pitfall_memory import (
    BilingualBM25,
    check_pitfall_hygiene,
    normalize_path_prefixes,
)
from stoiceval_live.utils import atomic_write_json, atomic_write_text, sha256_json, utc_now_iso

MAX_GLOBAL_RULES = 8
MAX_RUNNER_RULES_PER_RUNNER = 5
MAX_REPO_RULES_PER_REPO = 8
MAX_INDEX_LINES = 120

_RELATIVE_TIME_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\b(?:yesterday|today|last\s+night|earlier\s+today)\b", re.IGNORECASE), ""),
    (re.compile(r"(?:昨天|今天|昨晚|刚才|前几天)"), ""),
)


def normalize_iso_timestamp(raw_ts: str | None, *, fallback_iso: str | None = None) -> str | None:
    """Normalize date/timestamp markers into canonical UTC ISO-8601 (`YYYY-MM-DDTHH:MM:SSZ`)."""
    val = (raw_ts or "").strip()
    if not val:
        return fallback_iso
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", val):
        return f"{val}T00:00:00Z"
    try:
        parsed = dt.datetime.fromisoformat(val.replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=dt.timezone.utc)
        return parsed.astimezone(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    except ValueError:
        return fallback_iso


def normalize_temporal_prose(text: str, as_of_date: str) -> str:
    """Replace fragile relative temporal words with absolute `as of YYYY-MM-DD` context."""
    cleaned = text or ""
    for pat, _ in _RELATIVE_TIME_PATTERNS:
        cleaned = pat.sub(f"(as of {as_of_date})", cleaned)
    return re.sub(r"\s{2,}", " ", cleaned).strip()


def _utility_score(utility: dict[str, Any]) -> float:
    uses = int(utility.get("uses") or 0)
    wins = int(utility.get("verified_wins") or 0)
    first_pass = int(utility.get("first_pass_wins") or 0)
    rejects = float(utility.get("skeptic_rejections") or 0.0)
    if uses <= 0:
        return 0.5
    return round((wins + 0.5 * first_pass - 1.5 * rejects) / max(1, uses), 4)


def _is_stale_utility(utility: dict[str, Any]) -> bool:
    uses = int(utility.get("uses") or 0)
    wins = int(utility.get("verified_wins") or 0)
    rejects = float(utility.get("skeptic_rejections") or 0.0)
    if rejects >= 2.0 and wins == 0:
        return True
    if uses >= 4 and (wins / uses) < 0.20:
        return True
    return False


def _rule_hygiene_violations(rule: dict[str, Any]) -> list[str]:
    text = "\n".join(
        str(rule.get(k) or "")
        for k in ("title", "trigger", "directive", "summary_l0", "detail_l1")
    )
    file_like_paths = [p for p in (rule.get("path_prefixes") or ()) if "." in Path(str(p)).name]
    violations = list(check_pitfall_hygiene(text, source_paths=file_like_paths))
    for prov in rule.get("provenance") or []:
        if not isinstance(prov, dict):
            continue
        pr_val = prov.get("source_pr")
        pr_int = int(pr_val) if isinstance(pr_val, str) and pr_val.isdigit() else (pr_val if isinstance(pr_val, int) else None)
        v = check_pitfall_hygiene(
            text,
            source_task_id=str(prov.get("source_task_id") or ""),
            source_pr=pr_int,
        )
        for item in v:
            if item not in violations:
                violations.append(item)
    return violations


def _build_index_markdown(snapshot: dict[str, Any], *, max_lines: int = MAX_INDEX_LINES) -> str:
    rules = [
        r
        for r in (snapshot.get("rules") or {}).values()
        if isinstance(r, dict) and r.get("status") == "active"
    ]
    lines: list[str] = [
        "# StoicEval Authoring Dream KB Index",
        f"- Version: `{snapshot.get('version_id')}` | Hash: `{str(snapshot.get('snapshot_hash') or '')[:16]}` | Active Rules: `{len(rules)}`",
        "",
    ]
    tier_labels = {
        "global": "## Tier 1: Global Contract & Exclusivity",
        "runner": "## Tier 2: Runner & Fixture Execution",
        "repo": "## Tier 3: Repository Architecture & Boundaries",
    }
    for tier in TIERS:
        lines.append(tier_labels[tier])
        bucket = sorted(
            (r for r in rules if r.get("tier") == tier),
            key=lambda r: (-int(r.get("support_count") or 0), str(r.get("rule_id") or "")),
        )
        if not bucket:
            lines.append("- *(empty)*")
        for r in bucket:
            scope = (
                "global"
                if tier == "global"
                else (str(r.get("runner")) if tier == "runner" else str(r.get("repo")))
            )
            lines.append(
                f"- `{r['rule_id']}` [{scope}] **{r['title']}** (support={r.get('support_count', 1)})"
            )
        lines.append("")

    if len(lines) > max_lines:
        lines = lines[: max_lines - 1] + [f"- ... ({len(lines) - max_lines + 1} lines pruned to fit {max_lines}-line cap)"]
    return "\n".join(lines).rstrip() + "\n"


class AuthoringDreamKB:
    """Three-tier Dream knowledge base store with staging, promotion, and leakage-guarded retrieval."""

    def __init__(self, root_dir: Path) -> None:
        self.root_dir = Path(root_dir)
        self.active_dir = self.root_dir / "active"
        self.staging_dir = self.root_dir / "staging"
        self.ledger_path = self.root_dir / "dream_ledger.jsonl"

    def _resolve_snapshot_file(self) -> Path:
        direct = self.root_dir / "kb_snapshot.json"
        if direct.is_file():
            return direct
        return self.active_dir / "kb_snapshot.json"

    def load_active_snapshot(self) -> dict[str, Any]:
        snap_file = self._resolve_snapshot_file()
        if not snap_file.is_file():
            return {
                "schema": "stoiceval.authoring_dream_kb.v1",
                "track": "authoring",
                "version_id": "v0000-empty",
                "updated_at": None,
                "snapshot_hash": None,
                "rules": {},
                "relations": [],
                "archived": [],
            }
        return json.loads(snap_file.read_text(encoding="utf-8"))

    # --- Phase 1: Orient ---
    def orient(self) -> dict[str, Any]:
        snap = self.load_active_snapshot()
        rules = snap.get("rules") or {}
        tier_counts = {t: 0 for t in TIERS}
        stale_ids: list[str] = []
        for rid, rule in rules.items():
            if not isinstance(rule, dict):
                continue
            if _is_stale_utility(rule.get("utility") or {}):
                stale_ids.append(rid)
            if rule.get("status") == "active":
                tier = str(rule.get("tier") or "global")
                tier_counts[tier] = tier_counts.get(tier, 0) + 1
        return {
            "current_version": snap.get("version_id"),
            "current_hash": snap.get("snapshot_hash"),
            "total_rules": len(rules),
            "active_by_tier": tier_counts,
            "stale_rule_ids": sorted(stale_ids),
        }

    # --- Phase 2: Gather Signal ---
    def gather_signal(
        self,
        badcases: Iterable[AuthoringBadcase | dict[str, Any]],
        *,
        as_of_iso: str | None = None,
    ) -> list[dict[str, Any]]:
        now_iso = as_of_iso or utc_now_iso()
        signals: list[dict[str, Any]] = []
        seen_ids: set[str] = set()
        for item in badcases:
            row = item.to_dict() if isinstance(item, AuthoringBadcase) else dict(item)
            if not row.get("confirmed", True):
                continue
            quote = str(row.get("evidence_quote") or "").strip()
            anchor_id = str(row.get("anchor_id") or "").strip()
            extra = row.get("extra") if isinstance(row.get("extra"), dict) else {}
            is_emergent = bool(
                anchor_id.startswith("emergent-")
                or isinstance(extra.get("emergent_spec"), dict)
                or row.get("directive")
            )
            if len(quote) < 10 or not anchor_id or (anchor_id not in AUTHORING_ANCHORS and not is_emergent):
                continue
            bid = str(row.get("badcase_id") or "")
            if not bid or bid in seen_ids:
                continue
            seen_ids.add(bid)
            row["source_ts"] = normalize_iso_timestamp(row.get("source_ts"), fallback_iso=None)
            row["gathered_at"] = now_iso
            signals.append(row)
        return signals

    # --- Phase 3 & 4: Consolidate + Prune & Index ---
    def run_dream_cycle(
        self,
        badcases: Iterable[AuthoringBadcase | dict[str, Any]],
        *,
        organizer_fn: Callable[[dict[str, Any], list[str]], dict[str, str] | None] | None = None,
        max_global_rules: int = MAX_GLOBAL_RULES,
        max_runner_rules: int = MAX_RUNNER_RULES_PER_RUNNER,
        max_repo_rules: int = MAX_REPO_RULES_PER_REPO,
        min_emergent_support: int = 2,
        auto_promote: bool = True,
    ) -> dict[str, Any]:
        """Execute full 4-phase Dream cycle into `staging/<version_id>/` and optionally promote."""
        now_iso = utc_now_iso()
        as_of_date = now_iso[:10]
        orient_state = self.orient()
        prior_snap = self.load_active_snapshot()
        prior_rules: dict[str, dict[str, Any]] = {
            k: dict(v) for k, v in (prior_snap.get("rules") or {}).items() if isinstance(v, dict)
        }
        signals = self.gather_signal(badcases, as_of_iso=now_iso)

        # Group signals by `(tier, scope_key, anchor_id)`
        clusters: dict[tuple[str, str, str], dict[str, Any]] = {}
        dynamic_specs: dict[str, AnchorSpec] = {}

        # Seed clusters from existing rules so incremental Dream cycles preserve provenance & utility
        for rid, old_rule in prior_rules.items():
            anchor_id = str(old_rule.get("anchor_id") or "")
            if not anchor_id:
                continue
            if anchor_id not in AUTHORING_ANCHORS:
                dynamic_specs[anchor_id] = build_emergent_anchor_spec(anchor_id, old_rule)
            tier = str(old_rule.get("tier") or "global")
            scope_key = (
                "*"
                if tier == "global"
                else (str(old_rule.get("runner") or "*") if tier == "runner" else str(old_rule.get("repo") or "*"))
            )
            ckey = (tier, scope_key, anchor_id)
            clusters[ckey] = {
                "existing_rule_id": rid,
                "old_rule": old_rule,
                "provenance": {
                    str(p.get("badcase_id")): dict(p)
                    for p in (old_rule.get("provenance") or [])
                    if isinstance(p, dict) and p.get("badcase_id")
                },
                "quotes": [],
                "paths": list(old_rule.get("path_prefixes") or []),
            }

        merged_duplicates = 0
        for sig in signals:
            anchor_id = sig["anchor_id"]
            spec = AUTHORING_ANCHORS.get(anchor_id) or dynamic_specs.get(anchor_id)
            if spec is None:
                spec = build_emergent_anchor_spec(anchor_id, sig)
                dynamic_specs[anchor_id] = spec
            tier = spec.tier
            scope_key = (
                "*"
                if tier == "global"
                else (
                    str(sig.get("runner") or spec.default_runner)
                    if tier == "runner"
                    else infer_repo_from_task_id(str(sig.get("source_task_id") or ""), str(sig.get("repo") or "*"))
                )
            )
            if tier == "repo" and scope_key == "*":
                continue
            ckey = (tier, scope_key, anchor_id)
            bucket = clusters.setdefault(
                ckey,
                {
                    "existing_rule_id": None,
                    "old_rule": None,
                    "provenance": {},
                    "quotes": [],
                    "paths": [],
                },
            )
            bid = sig["badcase_id"]
            sig_extra = sig.get("extra") if isinstance(sig.get("extra"), dict) else {}
            if bid in bucket["provenance"]:
                merged_duplicates += 1
            else:
                if bucket["provenance"]:
                    merged_duplicates += 1
                bucket["provenance"][bid] = {
                    "badcase_id": bid,
                    "source_task_id": sig.get("source_task_id") or "",
                    "source_pr": sig.get("source_pr"),
                    "related_prs": list((sig_extra.get("related_prs")) or []),
                    "source_ts": sig.get("source_ts"),
                    "source_kind": sig.get("source_kind") or "",
                    "co_emitted": bool(sig_extra.get("co_emitted")),
                }
            bucket["quotes"].append(str(sig["evidence_quote"]))
            bucket["paths"].extend(sig.get("path_prefixes") or [])

        consolidated_rules: dict[str, dict[str, Any]] = {}
        relations: list[dict[str, Any]] = list(prior_snap.get("relations") or [])
        archived: list[dict[str, Any]] = list(prior_snap.get("archived") or [])
        hygiene_quarantined: list[str] = []

        for (tier, scope_key, anchor_id), bucket in sorted(clusters.items()):
            is_emergent_anchor = anchor_id not in AUTHORING_ANCHORS
            spec = AUTHORING_ANCHORS.get(anchor_id) or dynamic_specs[anchor_id]
            prov_list = sorted(
                bucket["provenance"].values(),
                key=lambda p: (str(p.get("source_ts") or ""), str(p.get("badcase_id") or "")),
            )
            if not prov_list:
                continue

            rule_hash = hashlib.sha256(f"{tier}|{scope_key}|{anchor_id}".encode("utf-8")).hexdigest()[:12]
            rule_id = f"akb-{rule_hash}"
            old_rule = bucket["old_rule"] or {}
            utility = dict(
                old_rule.get("utility")
                or {"uses": 0, "verified_wins": 0, "first_pass_wins": 0, "skeptic_rejections": 0}
            )

            title = normalize_temporal_prose(spec.title, as_of_date)
            trigger = normalize_temporal_prose(spec.trigger, as_of_date)
            directive = normalize_temporal_prose(spec.directive, as_of_date)
            summary_l0 = normalize_temporal_prose(spec.summary_l0 or spec.trigger, as_of_date)
            detail_l1 = normalize_temporal_prose(spec.detail_l1 or spec.directive, as_of_date)

            definition_upgraded = bool(
                not is_emergent_anchor
                and old_rule
                and not old_rule.get("organizer_customized")
                and (
                    old_rule.get("directive") != directive
                    or old_rule.get("detail_l1") != detail_l1
                    or list(old_rule.get("modes") or []) != list(spec.modes)
                )
            )
            if definition_upgraded:
                utility = {"uses": 0, "verified_wins": 0, "first_pass_wins": 0, "skeptic_rejections": 0}

            organizer_customized = bool(old_rule.get("organizer_customized"))
            if organizer_fn is not None and bucket["quotes"]:
                candidate_override = organizer_fn(
                    {
                        "rule_id": rule_id,
                        "tier": tier,
                        "scope": scope_key,
                        "anchor_id": anchor_id,
                        "title": title,
                        "trigger": trigger,
                        "directive": directive,
                        "summary_l0": summary_l0,
                        "detail_l1": detail_l1,
                    },
                    bucket["quotes"][:8],
                )
                if isinstance(candidate_override, dict):
                    cand_title = normalize_temporal_prose(str(candidate_override.get("title") or title), as_of_date)
                    cand_trigger = normalize_temporal_prose(str(candidate_override.get("trigger") or trigger), as_of_date)
                    cand_dir = normalize_temporal_prose(str(candidate_override.get("directive") or directive), as_of_date)
                    # Synchronize L0/L1 progressive disclosure fields so consolidated wording is never shadowed
                    cand_l0 = normalize_temporal_prose(
                        str(candidate_override.get("summary_l0") or cand_dir[:140]),
                        as_of_date,
                    )
                    cand_l1 = normalize_temporal_prose(
                        str(candidate_override.get("detail_l1") or cand_dir),
                        as_of_date,
                    )
                    test_rule = {
                        "title": cand_title,
                        "trigger": cand_trigger,
                        "directive": cand_dir,
                        "summary_l0": cand_l0,
                        "detail_l1": cand_l1,
                        "path_prefixes": normalize_path_prefixes(bucket["paths"]),
                        "provenance": prov_list,
                    }
                    if not _rule_hygiene_violations(test_rule):
                        if cand_dir != directive and old_rule.get("directive") and old_rule.get("directive") != cand_dir:
                            relations.append(
                                {
                                    "older_id": rule_id,
                                    "newer_id": rule_id,
                                    "kind": "superseded",
                                    "reason": "Dream organizer updated directive wording",
                                    "ts": now_iso,
                                }
                            )
                        title, trigger, directive, summary_l0, detail_l1 = (
                            cand_title,
                            cand_trigger,
                            cand_dir,
                            cand_l0,
                            cand_l1,
                        )
                        organizer_customized = True

            raw_prefixes = [*spec.default_path_prefixes, *bucket["paths"]] if tier == "repo" else []
            prefixes = normalize_path_prefixes(raw_prefixes) if tier == "repo" else []
            primary_support = sum(1 for p in prov_list if not p.get("co_emitted"))
            distinct_tasks = len({p.get("source_task_id") for p in prov_list if p.get("source_task_id")})
            if _is_stale_utility(utility):
                rule_status = "stale"
            elif is_emergent_anchor and len(prov_list) < max(1, min_emergent_support) and not organizer_customized:
                rule_status = "candidate"
            else:
                rule_status = "active"
            rule_obj = {
                "rule_id": rule_id,
                "anchor_id": anchor_id,
                "emergent": is_emergent_anchor,
                "organizer_customized": organizer_customized,
                "tier": tier,
                "archetype": spec.archetype if tier == "repo" else "*",
                "runner": "*" if tier == "global" else (scope_key if tier == "runner" else spec.default_runner),
                "repo": scope_key if tier == "repo" else "*",
                "path_prefixes": prefixes,
                "modes": list(spec.modes),
                "title": title,
                "trigger": trigger,
                "directive": directive,
                "summary_l0": summary_l0,
                "detail_l1": detail_l1,
                "error_signatures": list(spec.error_signatures),
                "support_count": len(prov_list),
                "primary_support_count": primary_support,
                "distinct_tasks": distinct_tasks,
                "provenance": prov_list,
                "utility": utility,
                "utility_score": _utility_score(utility),
                "status": rule_status,
                "consolidated_at": now_iso,
            }
            violations = _rule_hygiene_violations(rule_obj)
            if violations:
                rule_obj["status"] = "quarantined"
                rule_obj["hygiene_violations"] = violations
                hygiene_quarantined.append(rule_id)
            consolidated_rules[rule_id] = rule_obj

        # --- Phase 4: Prune & Index ---
        pruned_ids: list[str] = []

        def _prune_bucket(items: list[dict[str, Any]], cap: int) -> None:
            ranked = sorted(
                items,
                key=lambda r: (
                    -float(r.get("utility_score") or 0.0),
                    -int(r.get("support_count") or 0),
                    -int(r.get("distinct_tasks") or 0),
                    str(r.get("rule_id") or ""),
                ),
            )
            for overflow in ranked[cap:]:
                overflow["status"] = "archived_pruned"
                pruned_ids.append(overflow["rule_id"])
                archived.append(
                    {
                        "rule_id": overflow["rule_id"],
                        "reason": "tier_budget_pruned",
                        "ts": now_iso,
                    }
                )

        active_globals = [r for r in consolidated_rules.values() if r["status"] == "active" and r["tier"] == "global"]
        _prune_bucket(active_globals, max_global_rules)

        runners_seen = sorted({r["runner"] for r in consolidated_rules.values() if r["tier"] == "runner"})
        for r_name in runners_seen:
            bucket = [
                r
                for r in consolidated_rules.values()
                if r["status"] == "active" and r["tier"] == "runner" and r["runner"] == r_name
            ]
            _prune_bucket(bucket, max_runner_rules)

        repos_seen = sorted({r["repo"] for r in consolidated_rules.values() if r["tier"] == "repo"})
        for repo_name in repos_seen:
            bucket = [
                r
                for r in consolidated_rules.values()
                if r["status"] == "active" and r["tier"] == "repo" and r["repo"] == repo_name
            ]
            _prune_bucket(bucket, max_repo_rules)

        public_rules_digest_payload = {
            rid: {
                k: v
                for k, v in r.items()
                if k not in {"provenance", "utility", "utility_score", "consolidated_at"}
            }
            for rid, r in sorted(consolidated_rules.items())
            if r.get("status") == "active"
        }
        snap_hash = sha256_json(public_rules_digest_payload)
        existing_versions = sorted(p.name for p in self.staging_dir.glob("v*") if p.is_dir()) if self.staging_dir.is_dir() else []
        seq = len(existing_versions) + 1
        version_id = f"v{seq:04d}-{now_iso.replace(':', '').replace('-', '')}"

        snapshot = {
            "schema": "stoiceval.authoring_dream_kb.v1",
            "track": "authoring",
            "version_id": version_id,
            "updated_at": now_iso,
            "snapshot_hash": snap_hash,
            "rules": consolidated_rules,
            "relations": relations[-200:],
            "archived": archived[-200:],
        }
        index_md = _build_index_markdown(snapshot)

        stage_out = self.staging_dir / version_id
        stage_out.mkdir(parents=True, exist_ok=True)
        atomic_write_json(stage_out / "kb_snapshot.json", snapshot)
        atomic_write_text(stage_out / "INDEX.md", index_md)

        promoted = False
        if auto_promote and not hygiene_quarantined:
            self.promote_staged(version_id)
            promoted = True

        active_after = [r for r in consolidated_rules.values() if r["status"] == "active"]
        summary = {
            "version_id": version_id,
            "snapshot_hash": snap_hash,
            "promoted": promoted,
            "orient": orient_state,
            "signals_gathered": len(signals),
            "merged_duplicates": merged_duplicates,
            "active_rules_total": len(active_after),
            "active_by_tier": {
                t: sum(1 for r in active_after if r["tier"] == t) for t in TIERS
            },
            "pruned_ids": pruned_ids,
            "hygiene_quarantined_ids": hygiene_quarantined,
            "index_lines": len(index_md.splitlines()),
            "staged_dir": str(stage_out),
            "active_dir": str(self.active_dir) if promoted else None,
        }
        self._append_ledger({"ts": now_iso, "event": "dream_cycle", **summary})
        return summary

    def promote_staged(self, version_id: str) -> dict[str, Any]:
        stage_out = self.staging_dir / version_id
        snap_path = stage_out / "kb_snapshot.json"
        if not snap_path.is_file():
            raise FileNotFoundError(f"Staged snapshot not found: {snap_path}")
        snap = json.loads(snap_path.read_text(encoding="utf-8"))
        for rid, rule in (snap.get("rules") or {}).items():
            if isinstance(rule, dict) and rule.get("status") == "active":
                viols = _rule_hygiene_violations(rule)
                if viols:
                    raise ValueError(f"Cannot promote {version_id}: rule {rid} has hygiene violations {viols}")
        self.active_dir.mkdir(parents=True, exist_ok=True)
        atomic_write_json(self.active_dir / "kb_snapshot.json", snap)
        idx_path = stage_out / "INDEX.md"
        if idx_path.is_file():
            shutil.copyfile(idx_path, self.active_dir / "INDEX.md")
        else:
            atomic_write_text(self.active_dir / "INDEX.md", _build_index_markdown(snap))
        return {"promoted_version": version_id, "snapshot_hash": snap.get("snapshot_hash")}

    def rollback_to(self, version_id: str) -> dict[str, Any]:
        res = self.promote_staged(version_id)
        self._append_ledger({"ts": utc_now_iso(), "event": "rollback", **res})
        return res

    def record_outcome(
        self,
        rule_ids: Iterable[str],
        *,
        verified: bool,
        first_pass: bool = False,
        skeptic_rejected: bool = False,
        violated_rule_ids: Iterable[str] | None = None,
    ) -> dict[str, Any]:
        """Update closed-loop utility counters with targeted blame (preventing bystander guilt-by-association)."""
        snap_file = self._resolve_snapshot_file()
        if not snap_file.is_file():
            return {"updated": 0, "newly_stale": []}
        snap = json.loads(snap_file.read_text(encoding="utf-8"))
        rules = snap.get("rules") or {}
        unique_ids = {str(r) for r in rule_ids if str(r).strip()}
        violated_set = {str(r) for r in (violated_rule_ids or ()) if str(r).strip()}
        updated = 0
        newly_stale: list[str] = []
        for rid in unique_ids:
            rule = rules.get(rid)
            if not isinstance(rule, dict):
                continue
            util = rule.setdefault(
                "utility",
                {"uses": 0, "verified_wins": 0, "first_pass_wins": 0, "skeptic_rejections": 0},
            )
            if skeptic_rejected and violated_set and rid not in violated_set:
                # Bystander rule in a targeted-blame failure: do not penalize innocent co-disclosed rules
                continue
            util["uses"] = int(util.get("uses") or 0) + 1
            if verified and not skeptic_rejected:
                util["verified_wins"] = int(util.get("verified_wins") or 0) + 1
                if first_pass:
                    util["first_pass_wins"] = int(util.get("first_pass_wins") or 0) + 1
            if skeptic_rejected:
                # Dampen unattributed multi-rule rejection penalty so co-disclosed rules aren't prematurely retired
                rej_weight = 1.0 if (rid in violated_set or len(unique_ids) == 1) else 0.5
                prev_rej = float(util.get("skeptic_rejections") or 0.0)
                new_rej = round(prev_rej + rej_weight, 2)
                util["skeptic_rejections"] = int(new_rej) if new_rej.is_integer() else new_rej
            rule["utility_score"] = _utility_score(util)
            if rule.get("status") == "active" and _is_stale_utility(util):
                rule["status"] = "stale"
                newly_stale.append(rid)
            updated += 1
        if updated:
            snap["updated_at"] = utc_now_iso()
            atomic_write_json(snap_file, snap)
        return {"updated": updated, "newly_stale": sorted(newly_stale)}

    # --- Selective 3-Tier Leakage-Guarded Retrieval & L0/L1/L2 Progressive Disclosure ---
    def _eligible_rules_ranked(
        self,
        *,
        repo: str,
        runner: str = "",
        mode: str = "probe_type_a",
        task_id: str = "",
        pr_number: str | int | None = None,
        paths: Iterable[str] = (),
        query_text: str = "",
        as_of_ts: str | None = None,
    ) -> tuple[str | None, list[dict[str, Any]]]:
        snap = self.load_active_snapshot()
        snap_hash = snap.get("snapshot_hash")
        raw_rules = snap.get("rules") or {}
        if not raw_rules:
            return snap_hash, []

        norm_repo = infer_repo_from_task_id(task_id, repo)
        norm_runner = infer_runner(norm_repo, runner)
        cutoff = normalize_iso_timestamp(as_of_ts, fallback_iso=None)
        pr_str = str(pr_number).strip() if pr_number is not None and str(pr_number).strip() else None
        path_list = list(paths or ())

        eligible: list[dict[str, Any]] = []
        for rule in raw_rules.values():
            if not isinstance(rule, dict) or rule.get("status") != "active":
                continue
            modes = rule.get("modes") or ["*"]
            if "*" not in modes and mode not in modes:
                continue
            tier = rule.get("tier")
            if tier == "runner" and rule.get("runner") not in {"*", norm_runner}:
                continue
            if tier == "repo" and rule.get("repo") not in {"*", norm_repo}:
                continue

            # Provenance-level leakage guard: retain rule iff >=1 supporting badcase is strictly outside
            # the current task_id, outside the current PR (including chain related_prs), and before `cutoff`.
            provs = rule.get("provenance") or []
            valid_support = 0
            for p in provs:
                if not isinstance(p, dict):
                    continue
                if task_id and p.get("source_task_id") == task_id:
                    continue
                p_pr = str(p.get("source_pr") or "").strip()
                rel_prs = {str(x).strip() for x in (p.get("related_prs") or ()) if str(x).strip()}
                if pr_str and ((p_pr and p_pr == pr_str) or pr_str in rel_prs):
                    continue
                if cutoff:
                    p_ts = normalize_iso_timestamp(p.get("source_ts"), fallback_iso=None)
                    if p_ts and p_ts >= cutoff:
                        continue
                valid_support += 1
            if provs and valid_support == 0:
                continue

            pr_int = int(pr_str) if pr_str and pr_str.isdigit() else None
            if check_pitfall_hygiene(
                "\n".join(
                    str(rule.get(k) or "")
                    for k in ("title", "trigger", "directive", "summary_l0", "detail_l1")
                ),
                source_task_id=task_id,
                source_pr=pr_int,
            ):
                continue

            eligible.append({**rule, "_valid_support": valid_support or int(rule.get("support_count") or 1)})

        if not eligible:
            return snap_hash, []

        bm25_docs = [
            {
                "id": r["rule_id"],
                "title": r["title"],
                "topic": f"{r['anchor_id']} {r.get('summary_l0') or ''}",
                "path_prefixes": r.get("path_prefixes") or [],
                "applicability": r["trigger"],
                "statement": f"{r['directive']} {r.get('detail_l1') or ''}",
                "scope_level": "module" if r.get("path_prefixes") else "repo",
            }
            for r in eligible
        ]
        retriever = BilingualBM25(bm25_docs)
        q_str = f"{mode} {norm_repo} {norm_runner} {' '.join(path_list[:6])} {(query_text or '')[:800]}".strip()
        bm25_scores = {doc["id"]: sc for sc, doc in retriever.score(q_str, paths=path_list)}

        clean_q_paths = [str(p).strip().lstrip("./").lower() for p in path_list if str(p).strip()]

        def _direct_prefix_bonus(r: dict[str, Any]) -> float:
            if not clean_q_paths or r.get("tier") != "repo":
                return 0.0
            prefs = [str(px).strip().lstrip("./").rstrip("/").lower() for px in (r.get("path_prefixes") or ())]
            for cp in clean_q_paths:
                if any(cp == px or cp.startswith(px + "/") for px in prefs if px):
                    return 6.0
            return 0.0

        def _rank_key(r: dict[str, Any]) -> tuple[float, float, int, str]:
            lex = float(bm25_scores.get(r["rule_id"], 0.0)) + _direct_prefix_bonus(r)
            util = float(r.get("utility_score") or 0.5)
            sup = int(r.get("primary_support_count") or r.get("_valid_support") or 1)
            return (-round(lex + 1.5 * util + min(sup, 10) * 0.25, 4), -util, -sup, str(r["rule_id"]))

        ranked = sorted(eligible, key=_rank_key)
        return snap_hash, ranked

    def retrieve_for_authoring(
        self,
        *,
        repo: str,
        runner: str = "",
        mode: str = "probe_type_a",
        task_id: str = "",
        pr_number: str | int | None = None,
        paths: Iterable[str] = (),
        query_text: str = "",
        as_of_ts: str | None = None,
        max_chars: int = 2200,
        max_rules: int = 5,
    ) -> tuple[str | None, list[dict[str, Any]]]:
        """Retrieve a compact, balanced 3-tier checklist strictly excluding current task/PR & future facts."""
        snap_hash, eligible_ranked = self._eligible_rules_ranked(
            repo=repo,
            runner=runner,
            mode=mode,
            task_id=task_id,
            pr_number=pr_number,
            paths=paths,
            query_text=query_text,
            as_of_ts=as_of_ts,
        )
        if not eligible_ranked:
            return snap_hash, []

        globals_ranked = [r for r in eligible_ranked if r["tier"] == "global"]
        runners_ranked = [r for r in eligible_ranked if r["tier"] == "runner"]
        repos_ranked = [r for r in eligible_ranked if r["tier"] == "repo"]

        # Balanced 3-tier allocation: prioritize repo + runner specificity, then fill global rules
        plan: list[dict[str, Any]] = []
        plan.extend(repos_ranked[:2])
        plan.extend(runners_ranked[:1])
        plan.extend(globals_ranked[:2])
        chosen_ids = {r["rule_id"] for r in plan}
        leftovers = [r for r in eligible_ranked if r["rule_id"] not in chosen_ids]
        plan.extend(leftovers)

        selected: list[dict[str, Any]] = []
        used_chars = 0
        tier_order = {"global": 0, "runner": 1, "repo": 2}
        for r in plan:
            if len(selected) >= max_rules:
                break
            compact = {
                "rule_id": r["rule_id"],
                "tier": r["tier"],
                "archetype": r.get("archetype") or "*",
                "runner": r["runner"],
                "repo": r["repo"],
                "path_prefixes": list(r.get("path_prefixes") or []),
                "anchor_id": r["anchor_id"],
                "title": r["title"],
                "trigger": r["trigger"],
                "directive": r["directive"],
                "summary_l0": r.get("summary_l0") or r["trigger"],
                "detail_l1": r.get("detail_l1") or r["directive"],
                "support_count": r["_valid_support"],
            }
            line_est = len(f"- [{compact['tier'].upper()}] {compact['title']}: {compact['trigger']} -> {compact['directive']}\n")
            if selected and used_chars + line_est > max_chars:
                continue
            selected.append(compact)
            used_chars += line_est

        selected.sort(key=lambda r: (tier_order.get(r["tier"], 9), r["rule_id"]))
        return snap_hash, selected

    def create_progressive_session(
        self,
        *,
        repo: str,
        runner: str = "",
        mode: str = "probe_type_a",
        task_id: str = "",
        pr_number: str | int | None = None,
        paths: Iterable[str] = (),
        query_text: str = "",
        as_of_ts: str | None = None,
        allow_l1_lookup: bool = True,
        l0_max_chars: int = 1350,
    ) -> "AuthoringProgressiveSession":
        """Create a 3-stage L0 (micro-kernel + index) -> L1 (on-demand/path) -> L2 (error-triggered) session."""
        norm_repo = infer_repo_from_task_id(task_id, repo)
        snap_hash, eligible_ranked = self._eligible_rules_ranked(
            repo=norm_repo,
            runner=runner,
            mode=mode,
            task_id=task_id,
            pr_number=pr_number,
            paths=paths,
            query_text=query_text,
            as_of_ts=as_of_ts,
        )
        return AuthoringProgressiveSession(
            snapshot_hash=snap_hash,
            repo=norm_repo,
            archetype=infer_archetype(norm_repo),
            mode=mode,
            eligible_ranked=eligible_ranked,
            allow_l1_lookup=allow_l1_lookup,
            l0_max_chars=l0_max_chars,
        )

    def _append_ledger(self, record: dict[str, Any]) -> None:
        self.root_dir.mkdir(parents=True, exist_ok=True)
        with self.ledger_path.open("a", encoding="utf-8") as fd:
            fd.write(json.dumps(record, ensure_ascii=False) + "\n")


ARCHETYPE_STRATEGY_BANNERS: dict[str, dict[str, str]] = {
    "pure_compiler_sql": {
        "*": (
            "Archetype [Compiler / SQL Kernel]: Drive assertions with declarative black-box inputs "
            "(SQL queries, DataFrame expressions, or inline `mdtest` snippets) without mocks; probe "
            "symmetric sibling paths (Lazy vs Eager, Planner vs IR, Base vs Dialect generators)."
        ),
    },
    "stateful_runtime": {
        "a_feature": (
            "Archetype [Stateful Runtime]: Test the modified component directly via its exported module/session "
            "interface or official lightweight unit fixture (do NOT wire a full-stack HTTP/ASGI server from scratch)."
        ),
        "*": (
            "Archetype [Stateful Runtime]: Use real component initialization or existing lightweight unit fixtures "
            "(never bare `__new__` object shells); verify async revision ordering and PP/DP or IPC contracts."
        ),
    },
    "gpu_mlir_compiler": {
        "*": (
            "Archetype [GPU / MLIR Compiler]: For compiler/IR/verifier edits (`lib/`, `include/`, `language`), "
            "compile offline via `triton.compile(ASTSource(...), target=GPUTarget('cuda', 89, 32))`; for runtime "
            "or CUDA kernel edits, isolate `TRITON_CACHE_DIR` and compare 4090 tensors against PyTorch."
        ),
    },
}


def _format_card_scope(rule: dict[str, Any]) -> str:
    tier = str(rule.get("tier") or "global").upper()
    if tier == "RUNNER" and rule.get("runner") and rule["runner"] != "*":
        return f"RUNNER:{rule['runner']}"
    if tier == "REPO" and rule.get("repo") and rule["repo"] != "*":
        short_repo = str(rule["repo"]).split("/")[-1]
        prefs = list(rule.get("path_prefixes") or [])
        if prefs:
            return f"REPO:{short_repo}:{prefs[0]}"
        return f"REPO:{short_repo}"
    return "GLOBAL"


class AuthoringProgressiveSession:
    """Stateful L0 -> L1 -> L2 progressive disclosure controller for a single authoring unit."""

    def __init__(
        self,
        *,
        snapshot_hash: str | None,
        repo: str,
        archetype: str,
        mode: str,
        eligible_ranked: list[dict[str, Any]],
        allow_l1_lookup: bool = True,
        l0_max_chars: int = 1350,
    ) -> None:
        self.snapshot_hash = snapshot_hash
        self.repo = repo
        self.archetype = archetype
        self.mode = mode
        self.eligible_ranked = list(eligible_ranked)
        self.by_id = {str(r["rule_id"]): r for r in self.eligible_ranked}
        self.allow_l1_lookup = allow_l1_lookup
        self.l0_max_chars = l0_max_chars

        self.l0_core_ids: list[str] = []
        self.l0_catalog_ids: list[str] = []
        self.l1_expanded_ids: list[str] = []
        self.l2_error_ids: list[str] = []

    @property
    def all_disclosed_rule_ids(self) -> list[str]:
        seen: list[str] = []
        for rid in [*self.l0_core_ids, *self.l1_expanded_ids, *self.l2_error_ids]:
            if rid not in seen:
                seen.append(rid)
        return seen

    def to_metadata(self, *, enabled: bool = True) -> dict[str, Any]:
        return {
            "enabled": enabled,
            "disclosure_mode": "progressive_l0_l1_l2",
            "archetype": self.archetype,
            "snapshot_hash": self.snapshot_hash,
            "rule_ids": self.all_disclosed_rule_ids,
            "l0_core_ids": list(self.l0_core_ids),
            "l0_catalog_ids": list(self.l0_catalog_ids),
            "l1_expanded_ids": list(self.l1_expanded_ids),
            "l2_error_ids": list(self.l2_error_ids),
        }

    def render_l0_guidance(self) -> str:
        """Stage L0: Archetype strategy + 2 micro-kernel 1-liners + compact 1-line Card Index."""
        if not self.eligible_ranked:
            return ""
        tag = f" (snapshot `{self.snapshot_hash[:12]}`)" if self.snapshot_hash else ""
        arch_map = ARCHETYPE_STRATEGY_BANNERS.get(self.archetype) or {}
        banner = arch_map.get(self.mode) or arch_map.get("*") or ""

        repos_ranked = [r for r in self.eligible_ranked if r["tier"] == "repo"]
        globals_ranked = [r for r in self.eligible_ranked if r["tier"] == "global"]
        runners_ranked = [r for r in self.eligible_ranked if r["tier"] == "runner"]

        core_rules: list[dict[str, Any]] = []
        if repos_ranked:
            core_rules.append(repos_ranked[0])
        if globals_ranked:
            core_rules.append(globals_ranked[0])
        elif runners_ranked:
            core_rules.append(runners_ranked[0])

        self.l0_core_ids = [str(r["rule_id"]) for r in core_rules]
        core_set = set(self.l0_core_ids)
        catalog_candidates = [
            *repos_ranked[1:3],
            *runners_ranked[:2],
            *[g for g in globals_ranked if str(g["rule_id"]) not in core_set][:2],
        ]

        lines: list[str] = [f"## Authoring Guidance (Progressive Dream KB{tag})"]
        if banner:
            lines.append(f"- **{banner}**")
        for r in core_rules:
            short_sum = str(r.get("summary_l0") or r.get("directive") or "")
            lines.append(f"- **[{_format_card_scope(r)} | {r['rule_id']}] {r['title']}** — {short_sum}")

        used = sum(len(ln) + 1 for ln in lines)
        cat_lines: list[str] = []
        self.l0_catalog_ids = []
        for r in catalog_candidates:
            rid = str(r["rule_id"])
            if rid in core_set or rid in self.l0_catalog_ids:
                continue
            short_sum = str(r.get("summary_l0") or r.get("trigger") or "")
            entry = f"  - `{rid}` [{_format_card_scope(r)}]: {short_sum}"
            if cat_lines and used + len(entry) + 120 > self.l0_max_chars:
                break
            cat_lines.append(entry)
            self.l0_catalog_ids.append(rid)
            used += len(entry) + 1

        if cat_lines:
            lines.append("- **On-Demand Playbook Index**:")
            lines.extend(cat_lines)
            if self.allow_l1_lookup:
                lines.append(
                    '  *(During lookup turns, request `{"action":"read_kb","card_id":"<id>"}` to expand full '
                    "fixture templates & recovery recipes; submodule cards also auto-attach when reading matching paths.)*"
                )
        return "\n".join(lines)

    def expand_card_l1(self, card_id: str) -> str:
        """Stage L1a: Explicitly expand a requested KB card's full directive + detail_l1 playbook."""
        cid = (card_id or "").strip()
        if not cid:
            return "(missing card_id)"
        rule = self.by_id.get(cid)
        if rule is None:
            matches = [r for rid, r in self.by_id.items() if rid.startswith(cid) or cid in str(r.get("anchor_id") or "")]
            rule = matches[0] if len(matches) == 1 else None
        if rule is None:
            avail = ", ".join(sorted(self.by_id.keys())[:8])
            return f"(unknown or ineligible card_id `{cid}`; available cards: {avail})"
        rid = str(rule["rule_id"])
        if rid not in self.l1_expanded_ids:
            self.l1_expanded_ids.append(rid)
        detail = str(rule.get("detail_l1") or rule.get("directive") or "")
        return (
            f"[KB Playbook {rid} | {_format_card_scope(rule)} | {rule['title']}]\n"
            f"Directive: {rule['directive']}\n"
            f"Playbook: {detail}"
        )

    def auto_disclose_for_paths_l1(self, read_paths: Iterable[str]) -> str:
        """Stage L1b: Auto-attach an undisclosed Tier-3 submodule card when repository reads hit its path prefix."""
        clean_paths = [str(p).strip().lstrip("./").lower() for p in (read_paths or ()) if str(p).strip()]
        if not clean_paths:
            return ""
        for r in self.eligible_ranked:
            if r.get("tier") != "repo":
                continue
            rid = str(r["rule_id"])
            if rid in self.l1_expanded_ids:
                continue
            prefs = [str(px).strip().lstrip("./").rstrip("/").lower() for px in (r.get("path_prefixes") or ())]
            if any(
                cp == px or cp.startswith(px + "/")
                for cp in clean_paths
                for px in prefs
                if px
            ):
                self.l1_expanded_ids.append(rid)
                detail = str(r.get("detail_l1") or r.get("directive") or "")
                return (
                    f"\n[Auto-Disclosed Submodule Playbook {rid} | {r['title']}]\n"
                    f"{detail}"
                )
        return ""

    def render_l2_error_guidance(
        self,
        *,
        verdict: dict[str, Any] | None = None,
        attempt_error: str = "",
        max_cards: int = 2,
    ) -> str:
        """Stage L2: After a failed verification attempt, disclose targeted diagnostic recovery playbooks."""
        if not self.eligible_ranked:
            return ""
        v = verdict or {}
        status = str(v.get("status") or "").lower()
        stderr = str(v.get("stderr_tail") or "").lower()
        main_failed = bool(v.get("main_failed"))
        pr_failed = bool(v.get("pr_failed"))
        err_blob = f"{status}\n{stderr}\n{(attempt_error or '').lower()}"

        scored: list[tuple[float, dict[str, Any]]] = []
        for idx, r in enumerate(self.eligible_ranked):
            aid = str(r.get("anchor_id") or "")
            tier = str(r.get("tier") or "")
            sc = 0.0

            if (status == "pre_existing_not_regression" or (main_failed and self.mode in {"b_trap", "probe_type_a"})) and aid == "pre-existing-behavior-attribution":
                sc += 30.0
            if status in {"persists_after_fix", "refuted_by_fix"} and aid == "persists-after-fix-non-target":
                sc += 30.0
            if (status == "clean_no_regression" or (status and status not in {"invalid_poc", "apply_error"} and not pr_failed and self.mode == "b_trap") or (status and status not in {"invalid_poc", "apply_error"} and not main_failed and self.mode == "a_feature")) and aid == "non-exclusive-feature-or-trap":
                sc += 26.0
            if status == "apply_error" and aid == "pytest-patch-delivery-fragility":
                sc += 30.0
            if status in {"insufficient_audit_context", "invalid_spec", "missing_marker"} and aid == "incomplete-audit-or-contract-citation":
                sc += 30.0
            if status == "invalid_poc":
                if tier == "runner":
                    sc += 18.0
                elif tier == "repo":
                    sc += 10.0

            for sig in r.get("error_signatures") or ():
                s_low = str(sig).lower().strip()
                if s_low and s_low in err_blob:
                    sc += 8.0

            if sc > 0:
                scored.append((sc - idx * 0.01, r))

        scored.sort(key=lambda pair: -pair[0])
        chosen = [r for _, r in scored[:max_cards]]
        if not chosen:
            return self.render_l0_guidance()

        tag = f" (snapshot `{self.snapshot_hash[:12]}`)" if self.snapshot_hash else ""
        lines = [
            f"## L2 Error-Targeted Recovery Playbook (Dream KB{tag})",
            "Apply the diagnostic recovery steps below to fix the exact verification failure from the previous attempt:",
        ]
        for r in chosen:
            rid = str(r["rule_id"])
            if rid not in self.l2_error_ids:
                self.l2_error_ids.append(rid)
            detail = str(r.get("detail_l1") or r.get("directive") or "")
            lines.append(
                f"- **[{_format_card_scope(r)} | {rid}] {r['title']}**\n"
                f"  - Rule: {r['directive']}\n"
                f"  - Recovery: {detail}"
            )
        return "\n".join(lines)


def render_authoring_kb_guidance(rules: list[dict[str, Any]], snapshot_hash: str | None = None) -> str:
    """Format retrieved 3-tier Dream KB rules into a concise prompt block for task synthesis."""
    if not rules:
        return ""
    tag = f" (snapshot `{snapshot_hash[:12]}`)" if snapshot_hash else ""
    bullets: list[str] = []
    for r in rules:
        tier = str(r.get("tier") or "global").upper()
        scope = ""
        if tier == "RUNNER" and r.get("runner") and r["runner"] != "*":
            scope = f":{r['runner']}"
        elif tier == "REPO" and r.get("repo") and r["repo"] != "*":
            scope = f":{r['repo'].split('/')[-1]}"
        bullets.append(
            f"- **[{tier}{scope} | {r['rule_id']}] {r['title']}** — {r['trigger']}: {r['directive']}"
        )
    return (
        f"## Authoring Pitfall Checklist (3-Tier Dream KB{tag})\n"
        "Apply every applicable checklist rule below so the synthesized test passes deterministic "
        "3-state/exclusivity verification on the first attempt (never mention rule IDs in test code):\n"
        + "\n".join(bullets)
    )
