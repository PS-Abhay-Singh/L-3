"""What the AI is shown from the code, shared by the ticket brief and the RCA.

`apply_actions` runs the AI's valid requests (read lines, list commits, find paths) against the
code that was gathered. `CodeContext` renders everything read so far as masked, fenced data
blocks. Secrets are masked here, once, before anything leaves the machine.
"""

from __future__ import annotations

import re

from rca_agent.agent.prompts import _neutralise
from rca_agent.agent.rca_retrieval import Retrieval, excerpt_range
from rca_agent.agent.redaction import redact, redact_code
from rca_agent.agent.trace_analysis import _data_block
from rca_agent.integrations.code_source import CodeSource, CodeSourceError
from rca_agent.models import CodeAction
from rca_agent.textutil import trim_middle

MAX_ACTIONS_PER_ROUND = 4
MAX_FOUND_PATHS = 20
LISTING_CHARS = 4000


def clean_attr(value: str) -> str:
    """Keep an attribute value from closing the tag or the quote."""
    return re.sub(r"[<>\"\r\n]+", "'", value)


def merge_ranges(ranges: list[tuple[int, int]]) -> list[tuple[int, int]]:
    merged: list[tuple[int, int]] = []
    for start, end in sorted(ranges):
        if merged and start <= merged[-1][1] + 1:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


async def apply_actions(
    actions: list[CodeAction],
    source: CodeSource,
    repos: list[str],
    retrieval: Retrieval,
    found: list[str],
    warnings: list[str],
    max_total_chars: int,
) -> int:
    """Run the AI's requests that are valid. Returns how many changed what the AI can see."""
    if len(actions) > MAX_ACTIONS_PER_ROUND:
        warnings.append(f"Only the first {MAX_ACTIONS_PER_ROUND} requested actions were used.")
    applied = 0
    for action in actions[:MAX_ACTIONS_PER_ROUND]:
        repo, target = action.repo, action.target
        if repo not in repos:
            warnings.append(
                f"A request for '{target}' in '{repo}' was ignored: that repository is not "
                "mapped for this project."
            )
            continue
        tree = retrieval.tree.get(repo, [])
        ref = retrieval.read_ref(repo)
        if action.kind == "find_files":
            fragment = target.strip().lower()
            if fragment:
                matches = [p for p in tree if fragment in p.lower()][:MAX_FOUND_PATHS]
                found.append(f"{repo}: {', '.join(matches) or f'(no path contains {fragment})'}")
                applied += 1
        elif target not in tree:
            warnings.append(
                f"A request for '{target}' in '{repo}' was ignored: it is not in the file listing."
            )
        elif action.kind == "commits":
            try:
                commits = await source.recent_commits(repo, ref, target, 5)
            except CodeSourceError:
                commits = []
            retrieval.commits[(repo, target)] = commits
            applied += 1
        else:
            applied += await _read(action, source, retrieval, warnings, max_total_chars)
    return applied


async def _read(
    action: CodeAction,
    source: CodeSource,
    retrieval: Retrieval,
    warnings: list[str],
    max_total_chars: int,
) -> int:
    repo, path = action.repo, action.target
    remaining = max_total_chars - retrieval.code_chars()
    if remaining <= 0:
        warnings.append(f"The code limit was reached, so '{path}' was not read.")
        return 0
    text = retrieval.store.get(repo, path)
    if text is None:
        try:
            text = await source.read_file(repo, path, retrieval.read_ref(repo))
        except CodeSourceError:
            text = None
        if text is None:
            warnings.append(f"'{repo}/{path}' could not be read (too big, binary or missing).")
            return 0
        retrieval.store.add(repo, path, retrieval.refs[repo], text)
    excerpt = excerpt_range(text, action.start_line, action.end_line, remaining)
    if excerpt is None:
        warnings.append(f"'{repo}/{path}' did not fit in the code limit.")
        return 0
    if any(
        low <= excerpt.start and excerpt.end <= high
        for low, high in retrieval.sent.get((repo, path), [])
    ):
        return 0  # the AI has already seen those lines
    retrieval.add_excerpt(repo, path, excerpt)
    return 1


class CodeContext:
    """Masks text once (and counts the masked secrets once) and renders the code read so far."""

    def __init__(self, retrieval: Retrieval) -> None:
        self.redactions = 0
        self._retrieval = retrieval
        self._cache: dict[tuple[object, ...], tuple[str, str]] = {}

    def mask(
        self, key: tuple[object, ...], text: str, *, count: bool = True, code: bool = False
    ) -> str:
        """Mask `text`. The same `key` is only counted the first time (it is resent each round)."""
        if key in self._cache and self._cache[key][0] == text:
            return self._cache[key][1]
        masked, hits = (redact_code if code else redact)(text)
        if count and key not in self._cache:
            self.redactions += hits
        self._cache[key] = (text, masked)
        return masked

    def parts(self, found: list[str]) -> list[str]:
        """Code read so far, commit history, pull requests, find_files results, file listing."""
        retrieval = self._retrieval
        code: list[str] = []
        for (repo, path), excerpts in retrieval.excerpts.items():
            ref = retrieval.refs.get(repo, "")
            for e in excerpts:
                header = f'kind="code" repo="{clean_attr(repo)}" path="{clean_attr(path)}"'
                masked = self.mask(("code", repo, path, e.start, e.end), e.text, code=True)
                code.append(
                    f'<evidence {header} ref="{clean_attr(ref)}" lines="{e.start}-{e.end}">\n'
                    f"{_neutralise(masked)}\n</evidence>"
                )
        history = [
            f"{repo}/{path}: {c.sha[:12]} {c.date[:10]} {c.author} - {c.message}"
            for (repo, path), commits in retrieval.commits.items()
            for c in commits
        ]
        parts = ["Code read so far:\n" + ("\n".join(code) if code else "(nothing matched yet)")]
        if history:
            parts.append(
                _data_block(
                    "commit history", self.mask(("history", len(history)), "\n".join(history))
                )
            )
        if retrieval.pull_requests:
            parts.append(
                _data_block(
                    "pull requests", self.mask(("prs",), "\n".join(retrieval.pull_requests))
                )
            )
        if found:
            parts.append(
                _data_block(
                    "find_files results", self.mask(("found", len(found)), "\n".join(found))
                )
            )
        parts.append(_data_block("file listing", self._listing()))
        return parts

    def _listing(self) -> str:
        lines = []
        for repo, paths in self._retrieval.tree.items():
            cut = " (list was cut)" if repo in self._retrieval.truncated else ""
            lines.append(f"{repo}{cut}:\n" + "\n".join(f"  {p}" for p in paths))
        return self.mask(("listing",), trim_middle("\n".join(lines), LISTING_CHARS), count=False)
