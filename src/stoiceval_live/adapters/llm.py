"""Pluggable LLM, structured-output, and read-only workspace probe adapters."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
import http.client
import json
import os
from pathlib import Path
import re
import ssl
import time
from typing import Any, Protocol
import urllib.error
import urllib.request


@dataclass
class TurnResult:
    """Structured JSON answer plus provider metadata and token usage."""

    data: dict[str, Any]
    usage: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)


class StructuredLLMProvider(Protocol):
    """Any LLM backend capable of returning a JSON object matching a JSON schema."""

    def structured_turn(
        self,
        *,
        prompt: str,
        instructions: str,
        output_schema: dict[str, Any],
        model: str,
        effort: str = "high",
        timeout_sec: int = 240,
    ) -> TurnResult: ...


class WorkspaceProbeProvider(Protocol):
    """Read-only workspace inspector used by Blind Spec-Probe."""

    def inspect_workspace(
        self,
        *,
        repo_root: Path,
        instruction: str,
        system_instructions: str,
        output_schema: dict[str, Any],
        model: str,
        effort: str = "high",
        timeout_sec: int = 300,
    ) -> TurnResult: ...


def _extract_json_object(text: str) -> dict[str, Any]:
    raw = text.strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```(?:json)?\s*\n?", "", raw)
        raw = re.sub(r"\n?```\s*$", "", raw)
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass
    start = raw.find("{")
    end = raw.rfind("}")
    if start != -1 and end > start:
        parsed = json.loads(raw[start : end + 1])
        if isinstance(parsed, dict):
            return parsed
    raise ValueError("LLM response did not contain a valid JSON object")


class OpenAICompatibleProvider:
    """Zero-dependency OpenAI-compatible Chat Completions structured-output provider.

    Works with OpenAI, OpenRouter, DeepSeek, Gemini OpenAI-compat, vLLM, etc.
    """

    def __init__(
        self,
        *,
        api_key: str | None = None,
        api_base: str | None = None,
        extra_headers: dict[str, str] | None = None,
        max_retries: int = 5,
    ) -> None:
        self.api_key = api_key or os.environ.get("STOICEVAL_API_KEY") or os.environ.get("OPENAI_API_KEY", "")
        base = api_base or os.environ.get("STOICEVAL_API_BASE") or os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
        self.api_base = base.rstrip("/")
        self.extra_headers = dict(extra_headers or {})
        self.max_retries = max(1, max_retries)

    def _post_chat(self, payload: dict[str, Any], timeout_sec: int) -> dict[str, Any]:
        if not self.api_key:
            raise RuntimeError(
                "Missing API key: set STOICEVAL_API_KEY or OPENAI_API_KEY"
            )
        url = f"{self.api_base}/chat/completions"
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
            **self.extra_headers,
        }
        last_exc: Exception | None = None
        for attempt in range(self.max_retries):
            req = urllib.request.Request(url, data=body, headers=headers, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                    return json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as exc:
                last_exc = exc
                err_body = exc.read().decode("utf-8", errors="replace")[:500]
                if exc.code in {400, 401, 403, 404, 422}:
                    raise RuntimeError(f"LLM HTTP {exc.code}: {err_body}") from exc
                if attempt + 1 >= self.max_retries:
                    raise RuntimeError(f"LLM HTTP {exc.code}: {err_body}") from exc
                time.sleep(min(2.0**attempt, 16.0))
            except (urllib.error.URLError, TimeoutError, OSError, http.client.HTTPException, ssl.SSLError) as exc:
                last_exc = exc
                if attempt + 1 >= self.max_retries:
                    raise RuntimeError(f"LLM request failed: {exc}") from exc
                time.sleep(min(2.0**attempt, 16.0))
        raise RuntimeError(f"LLM request failed: {last_exc}")

    def structured_turn(
        self,
        *,
        prompt: str,
        instructions: str,
        output_schema: dict[str, Any],
        model: str,
        effort: str = "high",
        timeout_sec: int = 240,
    ) -> TurnResult:
        schema_hint = (
            instructions
            + "\n\nReturn ONLY a single valid JSON object strictly conforming to this JSON Schema "
            "(use the exact property names, enum values, and types):\n"
            + json.dumps(output_schema, ensure_ascii=False)
        )
        payload: dict[str, Any] = {
            "model": model,
            "messages": [
                {"role": "system", "content": schema_hint},
                {"role": "user", "content": prompt},
            ],
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "stoiceval_structured_output",
                    "strict": True,
                    "schema": output_schema,
                },
            },
        }
        try:
            resp = self._post_chat(payload, timeout_sec)
        except RuntimeError as exc:
            # Fallback to json_object mode for providers that do not support json_schema strict mode
            if "400" in str(exc) or "json_schema" in str(exc).lower():
                payload["response_format"] = {"type": "json_object"}
                resp = self._post_chat(payload, timeout_sec)
            else:
                raise
        choices = resp.get("choices") or []
        if not choices:
            raise RuntimeError("LLM returned empty choices")
        content = (choices[0].get("message") or {}).get("content") or ""
        data = _extract_json_object(content)
        return TurnResult(
            data=data,
            usage=dict(resp.get("usage") or {}),
            metadata={"provider": "openai-compatible", "model": model, "effort": effort},
        )


class GeminiStudioProvider:
    """Zero-dependency official Google AI Studio / Gemini API structured-output provider.

    Uses `GEMINI_API_KEY` or `GOOGLE_API_KEY` (never reads `STOICEVAL_API_KEY` or
    `OPENAI_API_KEY` so Ultra API credits stay strictly isolated from proxy credentials).
    """

    DEFAULT_API_BASE = "https://generativelanguage.googleapis.com/v1beta"
    DEFAULT_MODEL = "gemini-4-hydrogen"
    ESCALATION_MODEL = "gemini-4-neon"

    def __init__(
        self,
        *,
        api_key: str | None = None,
        api_base: str | None = None,
        max_retries: int = 5,
    ) -> None:
        self.api_key = (
            api_key
            or os.environ.get("GEMINI_API_KEY")
            or os.environ.get("GOOGLE_API_KEY")
            or ""
        ).strip()
        base = api_base or os.environ.get("GEMINI_API_BASE") or self.DEFAULT_API_BASE
        self.api_base = base.rstrip("/")
        self.max_retries = max(1, max_retries)

    def _post_generate(self, model: str, payload: dict[str, Any], timeout_sec: int) -> dict[str, Any]:
        if not self.api_key:
            raise RuntimeError("Missing Gemini API key: set GEMINI_API_KEY or GOOGLE_API_KEY")
        clean_model = model.removeprefix("models/")
        url = f"{self.api_base}/models/{clean_model}:generateContent"
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": self.api_key,
        }
        last_exc: Exception | None = None
        for attempt in range(self.max_retries):
            req = urllib.request.Request(url, data=body, headers=headers, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                    return json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as exc:
                last_exc = exc
                err_body = exc.read().decode("utf-8", errors="replace")[:500]
                if exc.code in {400, 401, 403, 404, 422}:
                    raise RuntimeError(f"Gemini HTTP {exc.code}: {err_body}") from exc
                if attempt + 1 >= self.max_retries:
                    raise RuntimeError(f"Gemini HTTP {exc.code}: {err_body}") from exc
                time.sleep(min(2.0**attempt, 16.0))
            except (urllib.error.URLError, TimeoutError, OSError, http.client.HTTPException, ssl.SSLError) as exc:
                last_exc = exc
                if attempt + 1 >= self.max_retries:
                    raise RuntimeError(f"Gemini request failed: {exc}") from exc
                time.sleep(min(2.0**attempt, 16.0))
        raise RuntimeError(f"Gemini request failed: {last_exc}")

    def structured_turn(
        self,
        *,
        prompt: str,
        instructions: str,
        output_schema: dict[str, Any],
        model: str,
        effort: str = "high",
        timeout_sec: int = 240,
    ) -> TurnResult:
        schema_hint = (
            instructions
            + "\n\nReturn ONLY a single valid JSON object strictly conforming to this JSON Schema "
            "(use the exact property names, enum values, and types):\n"
            + json.dumps(output_schema, ensure_ascii=False)
        )
        payload: dict[str, Any] = {
            "systemInstruction": {"parts": [{"text": schema_hint}]},
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {"responseMimeType": "application/json"},
        }
        resp = self._post_generate(model, payload, timeout_sec)
        candidates = resp.get("candidates") or []
        if not candidates:
            raise RuntimeError("Gemini returned empty candidates")
        parts = ((candidates[0].get("content") or {}).get("parts")) or []
        text = "\n".join(
            str(p.get("text"))
            for p in parts
            if isinstance(p, dict) and p.get("text") and not p.get("thought")
        )
        data = _extract_json_object(text)
        um = resp.get("usageMetadata") or {}
        usage = {
            "prompt_tokens": int(um.get("promptTokenCount") or 0),
            "completion_tokens": int(um.get("candidatesTokenCount") or 0),
            "total_tokens": int(um.get("totalTokenCount") or 0),
        }
        return TurnResult(
            data=data,
            usage=usage,
            metadata={"provider": "gemini-studio", "model": model, "effort": effort},
        )


def _safe_resolve_under(root: Path, rel_path: str) -> Path:
    root_resolved = root.resolve()
    candidate = (root_resolved / rel_path).resolve()
    if not candidate.is_relative_to(root_resolved):
        raise ValueError(f"Path escapes workspace root: {rel_path}")
    return candidate


_DEMOTED_TREE_PREFIXES: tuple[str, ...] = (
    "docs/",
    "doc/",
    "examples/",
    "benchmarks/",
    "benchmark/",
    "scripts/",
    "assets/",
)


def _list_repo_files(
    repo_root: Path,
    limit: int = 250,
    *,
    query_hint: str = "",
    scan_cap: int = 6000,
) -> list[str]:
    candidates: list[str] = []
    for path in sorted(repo_root.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(repo_root).as_posix()
        if any(part.startswith(".") or part == "__pycache__" for part in path.relative_to(repo_root).parts):
            continue
        candidates.append(rel)
        if len(candidates) >= scan_cap:
            break
    if len(candidates) <= limit and not query_hint:
        return candidates[:limit]

    hint_tokens = {
        tok.lower()
        for tok in re.findall(r"[A-Za-z_][A-Za-z0-9_]{2,}", query_hint or "")
        if len(tok) >= 3
    }

    def _rank(rel: str) -> tuple[int, int, str]:
        low = rel.lower()
        demoted = 1 if low.startswith(_DEMOTED_TREE_PREFIXES) else 0
        hits = sum(1 for tok in hint_tokens if tok in low) if hint_tokens else 0
        return (-hits, demoted, rel)

    ranked = sorted(candidates, key=_rank)
    return ranked[:limit]


def _grep_repo(repo_root: Path, pattern: str, max_hits: int = 40) -> list[str]:
    rx = re.compile(pattern, re.IGNORECASE)
    hits: list[str] = []
    for rel in _list_repo_files(repo_root, limit=1500):
        fp = repo_root / rel
        if fp.stat().st_size > 256_000:
            continue
        try:
            text = fp.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        for idx, line in enumerate(text.splitlines(), start=1):
            if rx.search(line):
                hits.append(f"{rel}:{idx}: {line[:200]}")
                if len(hits) >= max_hits:
                    return hits
    return hits


def _slice_around_line(content: str, line_no: int, *, radius: int = 35, max_chars: int = 6000) -> str:
    lines = content.splitlines()
    if not lines:
        return ""
    lo = max(0, line_no - 1 - radius)
    hi = min(len(lines), line_no + radius)
    excerpt = f"# lines {lo + 1}-{hi}\n" + "\n".join(lines[lo:hi])
    return excerpt[:max_chars]


class ReadOnlyWorkspaceProbe:
    """Provider-agnostic read-only workspace inspector for Blind Spec-Probe.

    Performs a bounded two-stage read-only inspection over the unpacked baseline
    snapshot (no reference.patch, no tests.patch):
      1. Lists repository layout and asks the LLM which files/patterns to inspect.
      2. Reads only the requested baseline files (strictly confined to repo_root)
         and produces the final blind contract verdict.
    """

    def __init__(
        self,
        llm: StructuredLLMProvider,
        *,
        max_files: int = 16,
        max_file_chars: int = 16000,
        max_greps: int = 6,
    ) -> None:
        self.llm = llm
        self.max_files = max_files
        self.max_file_chars = max_file_chars
        self.max_greps = max_greps

    def inspect_workspace(
        self,
        *,
        repo_root: Path,
        instruction: str,
        system_instructions: str,
        output_schema: dict[str, Any],
        model: str,
        effort: str = "high",
        timeout_sec: int = 300,
    ) -> TurnResult:
        file_tree = _list_repo_files(repo_root, limit=500, query_hint=instruction)
        plan_schema = {
            "type": "object",
            "additionalProperties": False,
            "required": ["files_to_read", "grep_patterns"],
            "properties": {
                "files_to_read": {"type": "array", "items": {"type": "string"}},
                "grep_patterns": {"type": "array", "items": {"type": "string"}},
            },
        }
        plan_prompt = json.dumps(
            {
                "instruction": instruction,
                "repository_files": file_tree,
                "request": (
                    f"Select up to {self.max_files} baseline files to read and "
                    f"up to {self.max_greps} regex patterns to grep."
                ),
            },
            ensure_ascii=False,
        )
        plan_turn = self.llm.structured_turn(
            prompt=plan_prompt,
            instructions=(
                "You are planning a read-only inspection of a baseline repository "
                "for a Blind Spec-Probe. Return JSON with files_to_read and grep_patterns."
            ),
            output_schema=plan_schema,
            model=model,
            effort=effort,
            timeout_sec=min(timeout_sec, 120),
        )
        files_read: dict[str, str] = {}
        inspected_actions: list[dict[str, Any]] = []
        for rel in (plan_turn.data.get("files_to_read") or [])[: self.max_files]:
            try:
                target = _safe_resolve_under(repo_root, str(rel))
                if target.is_file():
                    files_read[str(rel)] = target.read_text(
                        encoding="utf-8", errors="replace"
                    )[: self.max_file_chars]
                    inspected_actions.append({"action": "read_file", "path": str(rel), "exit_code": 0})
            except (ValueError, OSError):
                inspected_actions.append({"action": "read_file", "path": str(rel), "exit_code": 1})

        grep_results: dict[str, list[str]] = {}
        for pat in (plan_turn.data.get("grep_patterns") or [])[: self.max_greps]:
            try:
                hits = _grep_repo(repo_root, str(pat), max_hits=50)
                grep_results[str(pat)] = hits
                inspected_actions.append({"action": "grep", "pattern": str(pat), "hits": len(hits), "exit_code": 0})
            except re.error:
                inspected_actions.append({"action": "grep", "pattern": str(pat), "hits": 0, "exit_code": 1})

        # Multi-hop follow-up: auto-materialize surrounding code windows for top grep hits in unread files
        if len(files_read) < self.max_files:
            for hits in grep_results.values():
                for hit in hits:
                    if len(files_read) >= self.max_files:
                        break
                    parts = hit.split(":", 2)
                    if len(parts) < 2 or not parts[1].isdigit():
                        continue
                    rel_hit, ln_no = parts[0], int(parts[1])
                    if rel_hit in files_read:
                        continue
                    try:
                        target = _safe_resolve_under(repo_root, rel_hit)
                        if target.is_file() and target.stat().st_size <= 256_000:
                            raw_txt = target.read_text(encoding="utf-8", errors="replace")
                            files_read[rel_hit] = _slice_around_line(
                                raw_txt,
                                ln_no,
                                max_chars=min(self.max_file_chars, 6000),
                            )
                            inspected_actions.append(
                                {"action": "auto_read_grep_hit", "path": rel_hit, "line": ln_no, "exit_code": 0}
                            )
                    except (ValueError, OSError):
                        continue

        final_prompt = json.dumps(
            {
                "instruction": instruction,
                "repository_files": file_tree[:250],
                "inspected_baseline_files": files_read,
                "grep_hits": grep_results,
            },
            ensure_ascii=False,
        )
        verdict_turn = self.llm.structured_turn(
            prompt=final_prompt,
            instructions=system_instructions,
            output_schema=output_schema,
            model=model,
            effort=effort,
            timeout_sec=timeout_sec,
        )
        return TurnResult(
            data=verdict_turn.data,
            usage=verdict_turn.usage,
            metadata={
                **verdict_turn.metadata,
                "probe_runtime": "readonly-workspace-probe",
                "inspected_actions": inspected_actions,
            },
        )


class CallableLLMProvider:
    """Deterministic callback-backed LLM provider for offline tests and demos."""

    def __init__(
        self,
        handler: Callable[[str, str, dict[str, Any], str], dict[str, Any]],
    ) -> None:
        self.handler = handler
        self.calls: list[dict[str, Any]] = []

    def structured_turn(
        self,
        *,
        prompt: str,
        instructions: str,
        output_schema: dict[str, Any],
        model: str,
        effort: str = "high",
        timeout_sec: int = 240,
    ) -> TurnResult:
        self.calls.append(
            {
                "prompt": prompt,
                "instructions": instructions,
                "schema_required": output_schema.get("required"),
                "model": model,
                "effort": effort,
            }
        )
        data = self.handler(prompt, instructions, output_schema, model)
        return TurnResult(
            data=data,
            usage={"prompt_tokens": 0, "completion_tokens": 0},
            metadata={"provider": "callable", "model": model, "effort": effort},
        )
