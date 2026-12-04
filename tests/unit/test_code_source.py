from __future__ import annotations

from pathlib import Path

import pytest

from rca_agent.config import Settings
from rca_agent.integrations.bitbucket import BitbucketClient
from rca_agent.integrations.code_source import (
    CodeSourceError,
    LocalSampleCodeSource,
    build_code_source,
    is_code_path,
)

SAMPLE_REPOS = Path(__file__).resolve().parents[2] / "data" / "sample_repos"


@pytest.mark.parametrize(
    "path",
    [
        "supervisor/gates/company_resolution.py",
        "src/app.ts",
        "config/settings.yaml",
        "README.md",
        "pkg/Deep/Handler.java",
    ],
)
def test_code_paths_are_allowed(path: str) -> None:
    assert is_code_path(path)


@pytest.mark.parametrize(
    "path",
    [
        ".env",
        "app/.env.production",
        "keys/server.pem",
        "deploy/id_rsa",
        "deploy/id_rsa.pub",
        "config/secrets.yaml",
        "config/credentials.json",
        "node_modules/x/index.js",
        "a/vendor/b.py",
        "dist/app.js",
        "build/out.py",
        ".git/config",
        "poetry.lock",
        "package-lock.json",
        "static/app.min.js",
        "static/app.js.map",
        "logo.png",
        "../outside.py",
        "/abs/path.py",
    ],
)
def test_other_paths_are_rejected(path: str) -> None:
    assert not is_code_path(path)


def make_repo(root: Path) -> Path:
    repo = root / "repo-a"
    (repo / "pkg").mkdir(parents=True)
    (repo / "pkg" / "a.py").write_bytes(b"def a():\n    return 1\n")  # bytes: no CRLF on Windows
    (repo / ".env").write_text("OPENAI_API_KEY=sk-FAKEFAKEFAKEFAKEFAKE0000\n", encoding="utf-8")
    (repo / "logo.png").write_bytes(b"\x89PNG")
    (repo / "big.py").write_text("x = 1\n" * 100, encoding="utf-8")
    (repo / "bin.py").write_bytes(b"x = 1\x00\x01")
    return repo


async def test_local_source_lists_only_code_and_never_reads_secrets(tmp_path: Path) -> None:
    make_repo(tmp_path)
    source = LocalSampleCodeSource(tmp_path, max_listing=100, max_file_bytes=200)
    paths, truncated = await source.list_files("repo-a", "main")
    assert sorted(paths) == ["big.py", "bin.py", "pkg/a.py"] and truncated is False
    assert await source.read_file("repo-a", ".env", "main") is None
    assert await source.read_file("repo-a", "logo.png", "main") is None
    assert await source.read_file("repo-a", "pkg/a.py", "main") == "def a():\n    return 1\n"


async def test_local_source_skips_big_binary_and_escaping_paths(tmp_path: Path) -> None:
    make_repo(tmp_path)
    (tmp_path / "outside.py").write_text("secret = 1\n", encoding="utf-8")
    source = LocalSampleCodeSource(tmp_path, max_listing=100, max_file_bytes=200)
    assert await source.read_file("repo-a", "big.py", "main") is None  # 600 bytes > cap
    assert await source.read_file("repo-a", "bin.py", "main") is None  # NUL byte
    assert await source.read_file("repo-a", "../outside.py", "main") is None
    assert await source.read_file("missing-repo", "a.py", "main") is None
    assert await source.read_file("repo-a", "nope.py", "main") is None


async def test_local_source_listing_is_capped(tmp_path: Path) -> None:
    repo = tmp_path / "r"
    repo.mkdir()
    for i in range(5):
        (repo / f"f{i}.py").write_text("x = 1\n", encoding="utf-8")
    source = LocalSampleCodeSource(tmp_path, max_listing=3, max_file_bytes=1000)
    paths, truncated = await source.list_files("r", "main")
    assert len(paths) == 3 and truncated is True
    with pytest.raises(CodeSourceError, match="r"):
        await source.list_files("absent", "main")


async def test_local_source_has_no_history() -> None:
    source = LocalSampleCodeSource(SAMPLE_REPOS)
    assert source.name == "sample"
    assert await source.default_ref("ai-supervisor") == "main"
    assert await source.head_commit("ai-supervisor", "main") is None
    assert await source.recent_commits("ai-supervisor", "main", None) == []
    assert await source.find_pull_requests("ai-supervisor", "AI-101") == []


def test_sample_repo_maps_the_ai_project() -> None:
    assert LocalSampleCodeSource(SAMPLE_REPOS).repos_for_project("AI") == ["ai-supervisor"]
    assert LocalSampleCodeSource(SAMPLE_REPOS).repos_for_project("NOPE") == []
    mapped = LocalSampleCodeSource(SAMPLE_REPOS, project_repo_map={"AI": ["other"]})
    assert mapped.repos_for_project("AI") == ["other"]


def test_build_code_source_rule() -> None:
    dev = Settings(_env_file=None, dev_mode=True)  # type: ignore[call-arg]
    assert build_code_source(dev).name == "sample"

    live = Settings(  # type: ignore[call-arg]
        _env_file=None,
        dev_mode=False,
        bitbucket_workspace="ws",
        bitbucket_email="me@example.com",
        bitbucket_api_token="tok",  # noqa: S106
    )
    assert isinstance(build_code_source(live), BitbucketClient)
    # Bitbucket wins over the sample even in dev mode, when it is configured.
    both = live.model_copy(update={"dev_mode": True})
    assert isinstance(build_code_source(both), BitbucketClient)

    with pytest.raises(CodeSourceError, match="BITBUCKET_WORKSPACE.*BITBUCKET_API_TOKEN"):
        build_code_source(Settings(_env_file=None, dev_mode=False))  # type: ignore[call-arg]
