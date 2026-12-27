"""Mine reviewable precedents without reading patches, labels or evaluation traces."""

import json
import re
from collections import Counter
from pathlib import Path

from stoiceval_live.memory.repository import _render, cohort, references_pr
from stoiceval_live.utils import parse_instant, sha256_file

SCOPE = re.compile(
    r"\b(out of (?:the )?scope|no-go for|not (?:a goal|planned)|"
    r"decided (?:against|not to)|should (?:live|be) (?:in a separate|a plugin)|"
    r"dedicated plugin|won't (?:support|implement|add))\b",
    re.I,
)
DESIGN = re.compile(
    r"\b(trade-?offs?|instead of|rather than|alternative (?:is|would|was)|"
    r"(?:we |I )(?:chose|prefer|opted for|avoid))\b",
    re.I,
)
REASON = re.compile(
    r"\b(because|since|as it|so that|in order to|due to|to avoid|allows? us|"
    r"otherwise|would (?:require|mean|break)|makes? (?:it|this)|"
    r"caus(?:e[sd]?|ing)|regressions?(?! tests?\b)|broke|breaks|panics?|fail(?:s|ure|ed))\b",
    re.I,
)
STRUCTURE = re.compile(
    r"\b(architecture|namespace[s]?|config|design|interface|abstraction|API|dependencies|dependency|"
    r"implementation|representation|layer|framework|module|parser|plugin|cache|"
    r"performance|memory|compatibility|maintainability|complexity|overhead)\b",
    re.I,
)


def paragraphs(body):
    for raw in re.split(r"\n\s*\n", body.replace("\r\n", "\n")):
        quote = " ".join(raw.split())
        if quote and not quote.startswith((">", "~~~", "```", "Signed-off-by:", "Co-authored-by:")):
            if len(quote) <= 450:
                yield quote
            else:
                yield from re.split(r"(?<=[.!?]) (?=[A-Z])", quote)


def _eligible(row, cutoff, excluded):
    return (
        row.get("created_at")
        and row.get("updated_at")
        and parse_instant(row["created_at"]) <= parse_instant(row["updated_at"]) < cutoff
        and not references_pr(row["body"], excluded)
    )


def discussion_leads(path, repo, cutoff, excluded, reverts):
    # Association and the historical issue state cannot be proven by a local export.
    for issue in json.loads(path.read_text(encoding="utf-8")):
        pull = re.fullmatch(rf"https://github.com/{re.escape(repo)}/pull/(\d+)", issue["url"], re.I)
        if pull:
            sha = reverts.get(int(pull[1]))
            if sha and _eligible(issue, cutoff, excluded):
                for q in paragraphs(issue["body"]):
                    if len(q) >= 60 and not re.search(r"https?://", q):
                        yield dict(
                            url=issue["url"],
                            author=issue["author"],
                            updated_at=issue["updated_at"],
                            quote=q,
                            revert_commit=sha,
                        )
                        break
            continue
        match = re.fullmatch(
            rf"https://github.com/{re.escape(repo)}/issues/(\d+)", issue["url"], re.I
        )
        if not match or int(match[1]) in excluded or issue.get("state_reason") != "not_planned":
            continue
        if not issue.get("closed_at") or parse_instant(issue["closed_at"]) >= cutoff:
            continue
        for c in issue["comments"]:
            if not re.fullmatch(re.escape(issue["url"]) + r"#issuecomment-\d+", c["url"]):
                continue
            if not _eligible(c, cutoff, excluded):
                continue
            for q in paragraphs(c["body"]):
                if SCOPE.search(q) or DESIGN.search(q) and STRUCTURE.search(q):
                    yield dict(
                        url=c["url"], author=c["author"], updated_at=c["updated_at"], quote=q
                    )
                    break


def mine(checkout: Path, task_dirs: list[Path], discussions: Path | None = None):
    git, targets, bases, cutoff, excluded = cohort(checkout, task_dirs)
    repo = targets[0]["repo"]
    common = git("merge-base", "--octopus", *bases).strip() if len(bases) > 1 else bases[0]
    # Verify the common root explicitly even on non-linear release branches.
    for base in bases:
        git("merge-base", "--is-ancestor", common, base)
    raw = git("log", "--no-merges", "--no-show-signature", "-z", "--format=%H%x00%cI%x00%B", common)
    fields = raw.removesuffix("\0").split("\0") if raw else []
    counts = Counter(
        scanned=len(fields) // 3, scope=0, architecture=0, regression=0, revert_titles=0
    )
    matches = []
    reverts = {}
    seen = set()
    for i in range(0, len(fields), 3):
        sha, ts, message = fields[i : i + 3]
        if parse_instant(ts) >= cutoff or references_pr(message, excluded):
            counts["excluded"] += 1
            continue
        title, _, body = message.partition("\n")
        revert = bool(re.match(r"^revert\b", title, re.I))
        if revert:
            counts["revert_titles"] += 1
            if pr := re.search(r"\(#(\d+)\)$", title):
                reverts[int(pr[1])] = sha
        for quote in paragraphs(body):
            if revert and REASON.search(quote):
                dim = "regression"
            elif not revert and SCOPE.search(quote) and REASON.search(quote):
                dim = "scope"
            elif (
                not revert
                and DESIGN.search(quote)
                and REASON.search(quote)
                and STRUCTURE.search(quote)
            ):
                dim = "architecture"
            else:
                continue
            entry = dict(dimension=dim, kind="precedent", quote=quote, sources=[dict(commit=sha)])
            try:
                _render([entry])
            except ValueError:
                continue
            if quote.casefold() in seen:
                continue
            seen.add(quote.casefold())
            matches.append(dict(subject=title, timestamp=ts, entry=entry))
            counts[dim] += 1
            break
    # Keep the host-side evidence index complete. Shortlist round-robin by dimension.
    matches.sort(
        key=lambda m: (parse_instant(m["timestamp"]), m["entry"]["sources"][0]["commit"]),
        reverse=True,
    )
    groups = [
        [m["entry"] for m in matches if m["entry"]["dimension"] == dim]
        for dim in ("scope", "architecture", "regression")
    ]
    candidates = []
    while any(groups) and len(candidates) < 10:
        for group in groups:
            if group and len(candidates) < 10:
                candidates.append(group.pop(0))
    leads = (
        list(discussion_leads(discussions, repo, cutoff, excluded, reverts)) if discussions else []
    )
    counts.update(discussion_leads=len(leads), shortlisted=len(candidates))
    return dict(
        schema="repository-decisions-v1",
        repo=repo,
        targets=targets,
        common=common,
        cutoff=cutoff.isoformat(),
        counts=dict(counts),
        matches=matches,
        candidates=candidates,
        discussion_digest=sha256_file(discussions) if discussions else None,
        discussion_leads=leads,
    )
