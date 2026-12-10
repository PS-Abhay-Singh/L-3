"""Where Phase 3 reads code from: Bitbucket (read-only) or, in dev mode, sample repos on disk.

Both implement `CodeSource`. Nothing here ever writes. Files that look like secrets are never
listed or read, whatever the source.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Literal, Protocol

from rca_agent.config import Settings

_CODE_EXTENSIONS = {
    ".py", ".ts", ".tsx", ".js", ".jsx", ".java", ".go", ".rb", ".cs", ".kt", ".rs", ".sql",
    ".yaml", ".yml", ".toml", ".json", ".cfg", ".ini", ".md",
}  # fmt: skip
_SKIPPED_DIRS = {"node_modules", "vendor", "dist", "build", ".git", "__pycache__", ".venv"}
_SKIPPED_NAMES = {"package-lock.json"}
_SKIPPED_SUFFIXES = (".pem", ".key", ".map", ".lock")
_SKIPPED_PREFIXES = (".env", "id_rsa", "secrets", "credentials")
# Data and config files (not source code) whose name suggests they hold a secret.
_CONFIG_EXTENSIONS = {".json", ".yaml", ".yml", ".toml", ".cfg", ".ini"}
_SECRET_NAME = re.compile(
    r"secret|credential|password|passwd|service[-_]?account|adminsdk|(?<![a-z])token(?![a-z])"
)


class CodeSourceError(Exception):
    """A problem reading code. The message is written for the user."""


@dataclass(frozen=True)
class CommitInfo:
    sha: str
    date: str
    author: str
    message: str  # the first line only


@dataclass(frozen=True)
class BranchInfo:
    name: str
    commit: str  # the branch's head commit ("" when unknown)
    date: str  # when that commit was made ("" when unknown)


def branch_for(settings: Settings, repo: str, requested: str | None) -> str | None:
    """The branch (or commit) to read `repo` at: the request, else the repo's own entry, else
    CODE_BRANCH. None means the repo's default branch (the behaviour before branches existed)."""
    for value in (requested, settings.repo_branch_map.get(repo), settings.code_branch):
        if value and value.strip():
            return value.strip()
    return None


class CodeSource(Protocol):
    name: Literal["bitbucket", "sample"]

    def repos_for_project(self, project: str) -> list[str]: ...

    async def default_ref(self, repo: str) -> str: ...

    async def head_commit(self, repo: str, ref: str) -> str | None: ...

    async def resolve_ref(self, repo: str, branch: str) -> tuple[str, str | None]:
        """The branch (or commit) and the commit it points to now. Raises CodeSourceError if the
        repo has no such branch: never falls back to another branch."""
        ...

    async def list_branches(self, repo: str, query: str, limit: int) -> list[BranchInfo]:
        """Branches whose name contains `query`, newest first."""
        ...

    async def list_files(self, repo: str, ref: str) -> tuple[list[str], bool]:
        """Code paths in the repo, and whether the list was cut at the cap."""
        ...

    async def read_file(self, repo: str, path: str, ref: str) -> str | None:
        """File text, or None if it is missing, too big, binary, or not a code path."""
        ...

    async def recent_commits(
        self, repo: str, ref: str, path: str | None, limit: int = 5
    ) -> list[CommitInfo]: ...

    async def find_pull_requests(self, repo: str, ticket_key: str) -> list[str]:
        """Pull requests whose title mentions the ticket key. Best effort: never raises."""
        ...

    async def aclose(self) -> None: ...


def is_code_path(path: str) -> bool:
    """True for files worth reading as code. Secret-looking and vendored paths are rejected."""
    if not path or path.startswith("/") or "\\" in path:
        return False
    pure = PurePosixPath(path)
    parts = pure.parts
    if ".." in parts or any(part.lower() in _SKIPPED_DIRS for part in parts[:-1]):
        return False
    name = pure.name.lower()
    if (
        name in _SKIPPED_NAMES
        or name.endswith(_SKIPPED_SUFFIXES)
        or name.startswith(_SKIPPED_PREFIXES)
        or ".min." in name
    ):
        return False
    if pure.suffix.lower() in _CONFIG_EXTENSIONS and _SECRET_NAME.search(pure.stem.lower()):
        return False
    return pure.suffix.lower() in _CODE_EXTENSIONS


def decode_code(content: bytes, max_bytes: int) -> str | None:
    """Text of a file's bytes, or None if it is too big or looks binary."""
    if len(content) > max_bytes or b"\x00" in content:
        return None
    return content.decode("utf-8", errors="replace")


class LocalSampleCodeSource:
    """Sample repositories in a folder (`<root>/<repo>/...`), for dev mode and tests."""

    name: Literal["bitbucket", "sample"] = "sample"

    def __init__(
        self,
        root: Path,
        *,
        project_repo_map: dict[str, list[str]] | None = None,
        max_listing: int = 3000,
        max_file_bytes: int = 200_000,
    ) -> None:
        self._root = root
        self._map = project_repo_map
        self._max_listing = max_listing
        self._max_file_bytes = max_file_bytes

    def repos_for_project(self, project: str) -> list[str]:
        if self._map is not None and project in self._map:
            return list(self._map[project])
        try:
            data = json.loads((self._root / "repos.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return []
        repos = data.get(project) if isinstance(data, dict) else None
        return [str(r) for r in repos] if isinstance(repos, list) else []

    async def default_ref(self, repo: str) -> str:
        return "main"

    async def head_commit(self, repo: str, ref: str) -> str | None:
        return None

    async def resolve_ref(self, repo: str, branch: str) -> tuple[str, str | None]:
        return branch, None  # sample repos have one version of the code

    async def list_branches(self, repo: str, query: str, limit: int) -> list[BranchInfo]:
        return [BranchInfo("main", "", "")]

    async def list_files(self, repo: str, ref: str) -> tuple[list[str], bool]:
        base = self._repo_dir(repo)
        if base is None:
            raise CodeSourceError(f"Sample repository '{repo}' not found in {self._root}.")
        paths: list[str] = []
        for file in sorted(base.rglob("*")):
            if not file.is_file():
                continue
            relative = file.relative_to(base).as_posix()
            if not is_code_path(relative):
                continue
            if len(paths) >= self._max_listing:
                return paths, True
            paths.append(relative)
        return paths, False

    async def read_file(self, repo: str, path: str, ref: str) -> str | None:
        base = self._repo_dir(repo)
        if base is None or not is_code_path(path):
            return None
        file = (base / path).resolve()
        if base.resolve() not in file.parents or not file.is_file():
            return None
        return decode_code(file.read_bytes(), self._max_file_bytes)

    async def recent_commits(
        self, repo: str, ref: str, path: str | None, limit: int = 5
    ) -> list[CommitInfo]:
        return []

    async def find_pull_requests(self, repo: str, ticket_key: str) -> list[str]:
        return []

    async def aclose(self) -> None:
        return None

    def _repo_dir(self, repo: str) -> Path | None:
        candidate = self._root / repo
        if "/" in repo or "\\" in repo or ".." in repo or not candidate.is_dir():
            return None
        return candidate


def code_source_name(settings: Settings) -> Literal["bitbucket", "sample"] | None:
    """Which code source would be used, without building it."""
    if settings.bitbucket_workspace and settings.bitbucket_api_token:
        return "bitbucket"
    return "sample" if settings.dev_mode else None


def build_code_source(settings: Settings) -> CodeSource:
    """Bitbucket if it is configured, else the sample repos in dev mode, else a clear error."""
    from rca_agent.integrations.bitbucket import BitbucketClient  # avoids an import cycle

    if settings.bitbucket_workspace and settings.bitbucket_api_token:
        return BitbucketClient(settings)
    if settings.dev_mode:
        return LocalSampleCodeSource(
            settings.sample_repos_dir,
            project_repo_map=settings.project_repo_map or None,
            max_listing=settings.max_code_listing,
            max_file_bytes=settings.max_code_file_bytes,
        )
    raise CodeSourceError(
        "No code source is configured. Set BITBUCKET_WORKSPACE, BITBUCKET_EMAIL and "
        "BITBUCKET_API_TOKEN in .env (or use DEV_MODE=true for the sample repositories)."
    )
