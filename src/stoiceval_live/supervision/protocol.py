"""Structured inter-agent message protocol, blind-isolation enforcement, and trace export."""

from __future__ import annotations

import json
import re
import threading
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from stoiceval_live.utils import sha256_json, utc_now_iso

PROTOCOL_VERSION = "1.0"

VALID_PERFORMATIVES: tuple[str, ...] = (
    "ASSIGN_REVIEW",
    "FINDING_REPORT",
    "DEDUP_SUMMARY",
    "VOTE_BALLOT",
    "QUORUM_RESULT",
    "HUMAN_INTERRUPT",
    "HUMAN_DECISION",
    "FINAL_VERDICT",
)

BLIND_AGENT_PREFIXES: tuple[str, ...] = (
    "finder:",
    "voter:",
    "synthesizer",
    "single_reviewer",
)

FORBIDDEN_BLIND_KEYS: frozenset[str] = frozenset(
    {
        "ground_truth",
        "ground_truth_label",
        "anchors",
        "revert_pr_number",
        "revert_title",
    }
)


class ProtocolViolationError(ValueError):
    """Raised when an AgentMessage violates schema, integrity, or blind-isolation rules."""


def compute_envelope_sha256(envelope_without_hash: dict[str, Any]) -> str:
    """Compute canonical SHA-256 checksum over an AgentMessage envelope (excluding envelope_sha256)."""
    body = {k: v for k, v in envelope_without_hash.items() if k != "envelope_sha256"}
    return sha256_json(body)


@dataclass(frozen=True)
class AgentMessage:
    """Canonical FIPA-ACL-inspired envelope for inter-agent communication."""

    msg_id: str
    trace_id: str
    parent_msg_id: str | None
    timestamp: str
    sender: str
    recipient: str
    performative: str
    round: int
    payload_schema: str
    payload: dict[str, Any]
    metrics: dict[str, Any] = field(default_factory=dict)
    protocol_version: str = PROTOCOL_VERSION
    envelope_sha256: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AgentMessage:
        if not isinstance(data, dict):
            raise ProtocolViolationError("AgentMessage data must be a JSON object")
        return cls(
            msg_id=str(data.get("msg_id") or ""),
            trace_id=str(data.get("trace_id") or ""),
            parent_msg_id=(
                str(data["parent_msg_id"])
                if data.get("parent_msg_id") is not None
                else None
            ),
            timestamp=str(data.get("timestamp") or ""),
            sender=str(data.get("sender") or ""),
            recipient=str(data.get("recipient") or ""),
            performative=str(data.get("performative") or ""),
            round=int(data.get("round", 1)),
            payload_schema=str(data.get("payload_schema") or ""),
            payload=dict(data.get("payload") or {})
            if isinstance(data.get("payload"), dict)
            else data.get("payload"),  # type: ignore[arg-type]
            metrics=dict(data.get("metrics") or {})
            if isinstance(data.get("metrics"), dict)
            else {},
            protocol_version=str(data.get("protocol_version") or PROTOCOL_VERSION),
            envelope_sha256=str(data.get("envelope_sha256") or ""),
        )


def _find_forbidden_keys(obj: Any, *, forbidden: frozenset[str], path: str = "") -> str | None:
    if isinstance(obj, dict):
        for key, val in obj.items():
            key_str = str(key)
            cur = f"{path}.{key_str}" if path else key_str
            if key_str in forbidden:
                return cur
            nested = _find_forbidden_keys(val, forbidden=forbidden, path=cur)
            if nested is not None:
                return nested
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            nested = _find_forbidden_keys(item, forbidden=forbidden, path=f"{path}[{idx}]")
            if nested is not None:
                return nested
    return None


def _is_blind_recipient(recipient: str) -> bool:
    low = (recipient or "").strip().lower()
    return any(low.startswith(prefix) for prefix in BLIND_AGENT_PREFIXES)


def validate_message(msg: AgentMessage, *, enforce_blind_isolation: bool = True) -> None:
    """Validate AgentMessage schema, envelope checksum, and blind-agent isolation."""
    if not msg.msg_id.strip():
        raise ProtocolViolationError("AgentMessage requires non-empty msg_id")
    if not msg.trace_id.strip():
        raise ProtocolViolationError("AgentMessage requires non-empty trace_id")
    if not msg.sender.strip():
        raise ProtocolViolationError("AgentMessage requires non-empty sender")
    if not msg.recipient.strip():
        raise ProtocolViolationError("AgentMessage requires non-empty recipient")
    if msg.performative not in VALID_PERFORMATIVES:
        raise ProtocolViolationError(f"Unsupported performative: {msg.performative!r}")
    if not isinstance(msg.payload, dict):
        raise ProtocolViolationError("AgentMessage payload must be a dict")
    if not isinstance(msg.metrics, dict):
        raise ProtocolViolationError("AgentMessage metrics must be a dict")
    if not msg.envelope_sha256:
        raise ProtocolViolationError("AgentMessage requires non-empty envelope_sha256")

    expected_hash = compute_envelope_sha256(msg.to_dict())
    if msg.envelope_sha256 != expected_hash:
        raise ProtocolViolationError(
            f"AgentMessage envelope_sha256 mismatch for {msg.msg_id}"
        )

    if enforce_blind_isolation and _is_blind_recipient(msg.recipient):
        leaked_path = _find_forbidden_keys(msg.payload, forbidden=FORBIDDEN_BLIND_KEYS)
        if leaked_path is not None:
            raise ProtocolViolationError(
                f"Blind isolation violation: forbidden key {leaked_path!r} sent to {msg.recipient!r}"
            )


class MessageBus:
    """Thread-safe inter-agent message bus with protocol validation and JSONL audit log."""

    def __init__(
        self,
        *,
        trace_id: str,
        trace_path: Path | None = None,
        enforce_blind_isolation: bool = True,
    ) -> None:
        self.trace_id = trace_id
        self.trace_path = Path(trace_path) if trace_path is not None else None
        self.enforce_blind_isolation = enforce_blind_isolation
        self._lock = threading.Lock()
        self._counter = 0
        self._messages: list[AgentMessage] = []
        if self.trace_path is not None:
            self.trace_path.parent.mkdir(parents=True, exist_ok=True)
            self.trace_path.write_text("", encoding="utf-8")

    @property
    def messages(self) -> list[AgentMessage]:
        with self._lock:
            return list(self._messages)

    def emit(
        self,
        *,
        sender: str,
        recipient: str,
        performative: str,
        payload_schema: str,
        payload: dict[str, Any],
        parent_msg_id: str | None = None,
        round: int = 1,
        metrics: dict[str, Any] | None = None,
    ) -> AgentMessage:
        if not isinstance(payload, dict):
            raise ProtocolViolationError("Message payload must be a dict")
        clean_metrics = dict(metrics or {})
        with self._lock:
            next_num = self._counter + 1
            msg_id = f"msg-{next_num:04d}"
            timestamp = utc_now_iso()
            base_dict: dict[str, Any] = {
                "protocol_version": PROTOCOL_VERSION,
                "msg_id": msg_id,
                "trace_id": self.trace_id,
                "parent_msg_id": parent_msg_id,
                "timestamp": timestamp,
                "sender": sender,
                "recipient": recipient,
                "performative": performative,
                "round": int(round),
                "payload_schema": payload_schema,
                "payload": payload,
                "metrics": clean_metrics,
            }
            digest = compute_envelope_sha256(base_dict)
            msg = AgentMessage(
                **base_dict,
                envelope_sha256=digest,
            )
            validate_message(msg, enforce_blind_isolation=self.enforce_blind_isolation)
            self._counter = next_num
            self._messages.append(msg)
            if self.trace_path is not None:
                line = json.dumps(msg.to_dict(), ensure_ascii=False, sort_keys=True) + "\n"
                with self.trace_path.open("a", encoding="utf-8") as fd:
                    fd.write(line)
            return msg


def load_messages(trace_path: Path) -> list[AgentMessage]:
    """Load and validate AgentMessages from a JSONL trace file."""
    messages: list[AgentMessage] = []
    for raw in Path(trace_path).read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            continue
        msg = AgentMessage.from_dict(json.loads(line))
        validate_message(msg)
        messages.append(msg)
    return messages


def _extract_tokens(metrics: dict[str, Any]) -> int:
    usage = metrics.get("usage")
    src = usage if isinstance(usage, dict) else metrics
    if not isinstance(src, dict):
        return 0
    total = src.get("total_tokens")
    if isinstance(total, (int, float)) and not isinstance(total, bool):
        return int(total)
    prompt_t = src.get("prompt_tokens")
    comp_t = src.get("completion_tokens")
    p_val = int(prompt_t) if isinstance(prompt_t, (int, float)) and not isinstance(prompt_t, bool) else 0
    c_val = int(comp_t) if isinstance(comp_t, (int, float)) and not isinstance(comp_t, bool) else 0
    return p_val + c_val


def _extract_seconds(metrics: dict[str, Any]) -> float:
    val = metrics.get("seconds")
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return float(val)
    return 0.0


def summarize_trace(messages: list[AgentMessage]) -> dict[str, Any]:
    """Aggregate message counts, performatives, token usage, and latency by sender."""
    by_performative: dict[str, int] = {}
    by_sender: dict[str, dict[str, Any]] = {}
    total_tokens = 0
    total_seconds = 0.0

    for msg in messages:
        by_performative[msg.performative] = by_performative.get(msg.performative, 0) + 1
        tokens = _extract_tokens(msg.metrics)
        secs = _extract_seconds(msg.metrics)
        total_tokens += tokens
        total_seconds += secs
        entry = by_sender.setdefault(
            msg.sender,
            {"count": 0, "total_tokens": 0, "seconds": 0.0},
        )
        entry["count"] += 1
        entry["total_tokens"] += tokens
        entry["seconds"] = round(entry["seconds"] + secs, 3)

    return {
        "total_messages": len(messages),
        "by_performative": by_performative,
        "by_sender": by_sender,
        "total_tokens": total_tokens,
        "total_seconds": round(total_seconds, 3),
    }


def _sanitize_participant_id(raw: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_]", "_", raw)
    if not cleaned or not cleaned[0].isalpha():
        cleaned = f"p_{cleaned}"
    return cleaned


def _clean_mermaid_text(text: str) -> str:
    return (
        str(text)
        .replace('"', "'")
        .replace("\n", " ")
        .replace("\r", " ")
        .replace(";", ",")
        .replace("<", "(")
        .replace(">", ")")
    )


def _format_arrow_label(msg: AgentMessage) -> str:
    detail_parts: list[str] = []
    if msg.payload_schema:
        detail_parts.append(msg.payload_schema)
    payload = msg.payload
    if msg.performative == "FINDING_REPORT" and "findings" in payload:
        detail_parts.append(f"findings={len(payload.get('findings') or [])}")
    elif msg.performative == "DEDUP_SUMMARY":
        detail_parts.append(
            f"raw={payload.get('raw_count', 0)} to dedup={payload.get('deduped_count', 0)}"
        )
    elif msg.performative == "VOTE_BALLOT" and "ballot" in payload:
        detail_parts.append(f"votes={len(payload.get('ballot') or {})}")
    elif msg.performative == "QUORUM_RESULT":
        detail_parts.append(
            f"confirmed={len(payload.get('confirmed_blocking') or [])},quorum={payload.get('quorum', 0)}"
        )
    elif msg.performative == "HUMAN_INTERRUPT":
        detail_parts.append(str(payload.get("point") or "HITL"))
    elif msg.performative == "HUMAN_DECISION":
        detail_parts.append(str(payload.get("action") or "decided"))
    elif msg.performative == "FINAL_VERDICT":
        detail_parts.append(str(payload.get("decision") or "verdict"))

    tokens = _extract_tokens(msg.metrics)
    if tokens > 0:
        detail_parts.append(f"{tokens} tok")
    suffix = f" ({', '.join(detail_parts)})" if detail_parts else ""
    return _clean_mermaid_text(f"{msg.performative}{suffix}")


def export_mermaid_sequence(messages: list[AgentMessage]) -> str:
    """Render a Mermaid sequenceDiagram from recorded AgentMessage envelopes."""
    lines = ["sequenceDiagram"]
    if not messages:
        lines.append("    Note over orchestrator: No protocol messages recorded")
        return "\n".join(lines) + "\n"

    participants: list[str] = []
    aliases: dict[str, str] = {}
    used_ids: set[str] = set()
    for msg in messages:
        for role in (msg.sender, msg.recipient):
            if role not in aliases:
                base = _sanitize_participant_id(role)
                pid = base
                idx = 2
                while pid in used_ids:
                    pid = f"{base}_{idx}"
                    idx += 1
                used_ids.add(pid)
                aliases[role] = pid
                participants.append(role)

    for role in participants:
        pid = aliases[role]
        lines.append(f'    participant {pid} as "{_clean_mermaid_text(role)}"')

    for msg in messages:
        src = aliases[msg.sender]
        dst = aliases[msg.recipient]
        label = _format_arrow_label(msg)
        lines.append(f"    {src}->>{dst}: {label}")

    return "\n".join(lines) + "\n"
