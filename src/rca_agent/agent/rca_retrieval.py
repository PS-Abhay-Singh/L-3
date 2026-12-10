"""Phase 3, step one: find the code that is most likely to explain the confirmed culprit.

No AI is used here. Keywords come from the confirmed culprit and the trace digest (stage name,
names of the cited steps, related decision facts, steps the trace rules flagged, and the
engineer's hints). Paths are scored against them, the best files are fetched, and the parts of
each file around a keyword hit become numbered excerpts for the AI to read.
"""

from __future__ import annotations

import asyncio
import re
from dataclasses import dataclass, field

from rca_agent.agent.redaction import MASK
from rca_agent.config import Settings
from rca_agent.integrations.code_source import (
    CodeSource,
    CodeSourceError,
    CommitInfo,
    branch_for,
)
from rca_agent.models import ConfirmedCulprit

MAX_FETCH = 12  # files fetched before their contents are scored
MAX_EXCERPT_FILES = 6  # files kept as excerpts
FETCH_CONCURRENCY = 5
COMMITS_PER_FILE = 5
EXCERPT_WINDOW = 40  # lines of context around a hit
MAX_LINE_CHARS = 400  # a longer line (minified or generated code) is cut when shown

_STOPWORDS = {
    "this", "that", "with", "from", "have", "step", "steps", "trace", "span", "chain",
    "generation", "default", "true", "false", "null", "none", "when", "into", "what",
    "which", "their", "there", "were", "been", "than", "then", "them", "only", "also",
    "used", "line", "self", "return", "import", "outcome",
}  # fmt: skip
_CAMEL = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")
_WORD = re.compile(r"[A-Za-z0-9]+")
_STEP_LINE = re.compile(r"(?m)^ *\[([^\]\s]{1,64})\] (.+?) \[[A-Z_?]+\]")
_FLAGGED_STEP = re.compile(r"Step '([^']+)' \[[^\]]*\] has level")
_DEFINITION = (
    "def ",
    "class ",
    "async def ",
    "function ",
    "export ",
    "func ",
    "public ",
    "private ",
)


def split_words(text: str) -> list[str]:
    """Identifier text as lowercase words: snake_case, camelCase and dots are split."""
    spaced = _CAMEL.sub(" ", text)
    words = [w.lower() for w in _WORD.findall(spaced)]
    return [w for w in words if len(w) >= 4 and not w.isdigit() and w not in _STOPWORDS]


def extract_keywords(culprit: ConfirmedCulprit, digest: str, hints: str) -> dict[str, int]:
    """Word -> weight. Highest weight wins when a word comes from several places."""
    weights: dict[str, int] = {}

    def add(text: str, weight: int) -> None:
        for word in split_words(text):
            weights[word] = max(weights.get(word, 0), weight)

    add(culprit.stage, 5)
    step_words: set[str] = set()
    for step_id, name in _STEP_LINE.findall(digest):
        if step_id in culprit.observation_ids:
            add(name, 4)
            step_words.update(split_words(name))
    related = set(split_words(culprit.stage)) | step_words
    for key in _fact_keys(digest):
        words = set(split_words(key))
        if key.startswith("gate.") or words & related:
            add(key, 3 if words & related else 2)
    for name in _FLAGGED_STEP.findall(digest):
        add(name, 2)
    add(hints, 6)
    return weights


def _fact_keys(digest: str) -> list[str]:
    """Keys of the "Decision facts" lines in the digest (`- key: value`)."""
    keys: list[str] = []
    inside = False
    for line in digest.splitlines():
        if line.startswith("Decision facts"):
            inside = True
        elif inside and line.startswith("- "):
            keys.append(line[2:].split(":", 1)[0].strip())
        elif inside:
            inside = False
    return keys


def score_path(path: str, keywords: dict[str, int]) -> int:
    words = set(split_words(path))
    return sum(weight for word, weight in keywords.items() if word in words)


def _line_score(line: str, keywords: dict[str, int]) -> int:
    words = set(split_words(line))
    score = sum(weight for word, weight in keywords.items() if word in words)
    if score and line.lstrip().startswith(_DEFINITION):
        score *= 2  # a definition is a better anchor than a mention
    return score


@dataclass
class Excerpt:
    start: int  # 1-based, inclusive
    end: int
    text: str  # the lines, each prefixed with its line number


def make_excerpts(
    text: str, keywords: dict[str, int], *, window: int = EXCERPT_WINDOW, max_chars: int
) -> list[Excerpt]:
    """Numbered windows around the lines that match keywords, best first, within `max_chars`."""
    lines = text.splitlines()
    if max_chars <= 0 or not lines:
        return []
    hits = sorted(
        ((score, i + 1) for i, line in enumerate(lines) if (score := _line_score(line, keywords))),
        key=lambda hit: (-hit[0], hit[1]),
    )
    half = max(window // 2, 1)
    chosen: list[tuple[int, int]] = []
    for _, number in hits:
        if any(start <= number <= end for start, end in chosen):
            continue
        candidate = _merge([*chosen, (max(1, number - half), min(len(lines), number + half))])
        if _size(lines, candidate) <= max_chars:
            chosen = candidate
        elif not chosen:
            chosen = [_shrink(lines, number, half, max_chars)]
            break
        else:
            break
    return [Excerpt(start, end, _render(lines, start, end)) for start, end in chosen]


def _merge(windows: list[tuple[int, int]]) -> list[tuple[int, int]]:
    merged: list[tuple[int, int]] = []
    for start, end in sorted(windows):
        if merged and start <= merged[-1][1] + 1:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def _cut(line: str) -> str:
    return line if len(line) <= MAX_LINE_CHARS else line[:MAX_LINE_CHARS] + " ...[line cut]"


def _render(lines: list[str], start: int, end: int) -> str:
    return "\n".join(f"{n:>4}| {_cut(lines[n - 1])}" for n in range(start, end + 1))


def _size(lines: list[str], windows: list[tuple[int, int]]) -> int:
    return sum(len(_render(lines, s, e)) for s, e in windows)


def _shrink(lines: list[str], number: int, half: int, max_chars: int) -> tuple[int, int]:
    """A window around `number` cut down to fit `max_chars` (always at least the hit line)."""
    start, end = max(1, number - half), min(len(lines), number + half)
    while end > number and len(_render(lines, start, end)) > max_chars:
        end -= 1
    while start < number and len(_render(lines, start, end)) > max_chars:
        start += 1
    return start, end


_PEM = re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z ]*PRIVATE KEY-----")


def _mask_keys(text: str) -> str:
    """Mask private keys in a whole file, one mask per line so line numbers stay the same."""
    return _PEM.sub(lambda m: "\n".join([MASK] * (m.group(0).count("\n") + 1)), text)


class FileStore:
    """Every file text fetched during one RCA, so citations can be checked against it."""

    def __init__(self) -> None:
        self._files: dict[tuple[str, str], tuple[str, str]] = {}

    def add(self, repo: str, path: str, ref: str, text: str) -> None:
        self._files[(repo, path)] = (ref, _mask_keys(text))

    def get(self, repo: str, path: str) -> str | None:
        entry = self._files.get((repo, path))
        return entry[1] if entry else None

    def ref(self, repo: str, path: str) -> str | None:
        entry = self._files.get((repo, path))
        return entry[0] if entry else None

    def line_count(self, repo: str, path: str) -> int:
        text = self.get(repo, path)
        return len(text.splitlines()) if text is not None else 0

    def slice(self, repo: str, path: str, start: int, end: int) -> str | None:
        """Lines `start`..`end` (1-based, inclusive) joined with newlines."""
        text = self.get(repo, path)
        if text is None:
            return None
        return "\n".join(text.splitlines()[max(start, 1) - 1 : max(end, 0)])


@dataclass
class Retrieval:
    store: FileStore = field(default_factory=FileStore)
    tree: dict[str, list[str]] = field(default_factory=dict)  # repo -> code paths
    refs: dict[str, str] = field(default_factory=dict)  # repo -> branch read
    heads: dict[str, str | None] = field(default_factory=dict)  # repo -> head commit
    pinned: dict[str, str] = field(default_factory=dict)  # repo -> commit every read uses
    truncated: list[str] = field(default_factory=list)  # repos whose listing was cut
    excerpts: dict[tuple[str, str], list[Excerpt]] = field(default_factory=dict)
    commits: dict[tuple[str, str], list[CommitInfo]] = field(default_factory=dict)
    pull_requests: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)  # repositories that had to be skipped
    # The line ranges of each file the AI has been shown; only these can be cited.
    sent: dict[tuple[str, str], list[tuple[int, int]]] = field(default_factory=dict)

    def read_ref(self, repo: str) -> str:
        """What to pass to the code source when reading `repo`: the pinned commit if there is
        one (so a push during the run cannot change what was read), else the branch name."""
        return self.pinned.get(repo) or self.refs[repo]

    def add_excerpt(self, repo: str, path: str, excerpt: Excerpt) -> None:
        self.excerpts.setdefault((repo, path), []).append(excerpt)
        self.sent.setdefault((repo, path), []).append((excerpt.start, excerpt.end))

    def code_chars(self) -> int:
        return sum(len(e.text) for items in self.excerpts.values() for e in items)


async def gather(
    source: CodeSource,
    repos: list[str],
    keywords: dict[str, int],
    ticket_key: str,
    settings: Settings,
    branch: str | None = None,
) -> Retrieval:
    """List the repos, fetch the best-matching files and prepare excerpts, commits and PRs.

    With a branch (from the request, REPO_BRANCH_MAP or CODE_BRANCH) each repo is read at the
    commit that branch points to now; a repo without the branch is skipped, never read at another
    branch. With none, each repo's default branch is read.
    """
    result = Retrieval()
    candidates: list[tuple[int, str, str]] = []
    failures: list[CodeSourceError] = []
    for repo in repos:
        try:
            wanted = branch_for(settings, repo, branch)
            if wanted:
                ref, head = await source.resolve_ref(repo, wanted)
            else:
                ref = await source.default_ref(repo)
                head = await source.head_commit(repo, ref)
            paths, truncated = await source.list_files(repo, head or ref)
        except CodeSourceError as exc:
            failures.append(exc)
            result.warnings.append(f"The repository '{repo}' was skipped: {exc}")
            continue
        result.refs[repo] = ref
        result.heads[repo] = head
        if wanted and head:
            result.pinned[repo] = head
        result.tree[repo] = paths
        if truncated:
            result.truncated.append(repo)
        candidates.extend(
            (score, repo, path) for path in paths if (score := score_path(path, keywords)) > 0
        )
        result.pull_requests.extend(
            f"{repo}: {pr}" for pr in await source.find_pull_requests(repo, ticket_key)
        )
    if failures and not result.refs:
        raise failures[0]  # nothing could be read at all: tell the engineer why
    candidates.sort(key=lambda c: (-c[0], c[1], c[2]))
    best = candidates[:MAX_FETCH]

    gate = asyncio.Semaphore(FETCH_CONCURRENCY)

    async def fetch(repo: str, path: str) -> str | None:
        async with gate:
            try:
                return await source.read_file(repo, path, result.read_ref(repo))
            except (CodeSourceError, OSError):
                return None

    texts = await asyncio.gather(*(fetch(repo, path) for _, repo, path in best))
    ranked: list[tuple[int, str, str, str]] = []
    for (path_score, repo, path), text in zip(best, texts, strict=True):
        if text is None:
            continue
        result.store.add(repo, path, result.refs[repo], text)
        content_score = sum(_line_score(line, keywords) for line in text.splitlines())
        ranked.append((path_score * 2 + min(content_score, 200), repo, path, text))
    ranked.sort(key=lambda r: (-r[0], r[1], r[2]))
    kept = ranked[:MAX_EXCERPT_FILES]

    per_file = settings.max_code_chars // max(len(kept), 1)
    for _, repo, path, text in kept:
        # If the path matched but no line did, show the top of the file instead.
        excerpts = make_excerpts(text, keywords, max_chars=per_file) or _head(text, per_file)
        for excerpt in excerpts:
            result.add_excerpt(repo, path, excerpt)
        try:
            result.commits[(repo, path)] = await source.recent_commits(
                repo, result.read_ref(repo), path, COMMITS_PER_FILE
            )
        except CodeSourceError:
            result.commits[(repo, path)] = []
    return result


def _head(text: str, max_chars: int) -> list[Excerpt]:
    lines = text.splitlines()
    end = min(len(lines), EXCERPT_WINDOW)
    while end > 1 and len(_render(lines, 1, end)) > max_chars:
        end -= 1
    return [Excerpt(1, end, _render(lines, 1, end))] if lines else []


def excerpt_range(text: str, start: int, end: int, max_chars: int) -> Excerpt | None:
    """Numbered lines `start`..`end` (0 and 0 mean the whole file), cut at the end to fit."""
    lines = text.splitlines()
    if not lines or max_chars <= 0:
        return None
    first = 1 if start < 1 or end < start else min(start, len(lines))
    last = len(lines) if start < 1 or end < start else min(end, len(lines))
    while last > first and len(_render(lines, first, last)) > max_chars:
        last -= max(1, (last - first) // 8)
    if len(_render(lines, first, last)) > max_chars:
        return None
    return Excerpt(first, last, _render(lines, first, last))
