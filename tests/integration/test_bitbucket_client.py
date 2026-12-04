from __future__ import annotations

import inspect
from typing import Any

import httpx
import pytest
import respx

from rca_agent.config import Settings
from rca_agent.integrations import bitbucket
from rca_agent.integrations.bitbucket import BitbucketClient
from rca_agent.integrations.code_source import CodeSourceError

BASE = "https://api.bitbucket.org/2.0/repositories/ws/repo"
TOKEN = "tok-secret-123"  # noqa: S105


@pytest.fixture(autouse=True)
def no_retry_delay(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(bitbucket, "RETRY_DELAY_SECONDS", 0)


@pytest.fixture
def settings() -> Settings:
    return Settings(  # type: ignore[call-arg]
        _env_file=None,
        dev_mode=False,
        bitbucket_workspace="ws",
        bitbucket_email="me@example.com",
        bitbucket_api_token=TOKEN,
        max_code_listing=1000,
        max_code_file_bytes=1000,
        project_repo_map={"AI": ["repo"]},
    )


def files(*paths: str) -> list[dict[str, Any]]:
    return [{"path": p, "type": "commit_file", "size": 10} for p in paths]


@respx.mock
async def test_default_branch_and_head_commit(settings: Settings) -> None:
    respx.get(BASE).mock(return_value=httpx.Response(200, json={"mainbranch": {"name": "dev"}}))
    head = respx.get(f"{BASE}/commits/dev").mock(
        return_value=httpx.Response(200, json={"values": [{"hash": "abcdef1234567890"}]})
    )
    client = BitbucketClient(settings)
    assert client.name == "bitbucket" and client.repos_for_project("AI") == ["repo"]
    assert await client.default_ref("repo") == "dev"
    assert await client.head_commit("repo", "dev") == "abcdef1234567890"
    assert head.calls[0].request.url.params["pagelen"] == "1"
    await client.aclose()


@respx.mock
async def test_listing_follows_pages_and_skips_directories_and_non_code(
    settings: Settings,
) -> None:
    def page(request: httpx.Request) -> httpx.Response:
        if request.url.params.get("page") == "2":
            return httpx.Response(200, json={"values": files("pkg/b.py", "logo.png")})
        values = [*files("a.py", ".env"), {"path": "pkg", "type": "commit_directory"}]
        return httpx.Response(
            200, json={"values": values, "next": f"{BASE}/src/main/?page=2&pagelen=100"}
        )

    route = respx.get(f"{BASE}/src/main/").mock(side_effect=page)
    client = BitbucketClient(settings)
    paths, truncated = await client.list_files("repo", "main")
    assert paths == ["a.py", "pkg/b.py"] and truncated is False
    assert route.call_count == 2
    first = route.calls[0].request.url.params
    assert first["pagelen"] == "100" and first["max_depth"] == "10"
    await client.aclose()


@respx.mock
async def test_listing_stops_at_the_cap(settings: Settings) -> None:
    capped = settings.model_copy(update={"max_code_listing": 3})

    def page(request: httpx.Request) -> httpx.Response:
        n = int(request.url.params.get("page", "1"))
        return httpx.Response(
            200,
            json={
                "values": files(f"f{n}a.py", f"f{n}b.py"),
                "next": f"{BASE}/src/main/?page={n + 1}",
            },
        )

    route = respx.get(f"{BASE}/src/main/").mock(side_effect=page)
    client = BitbucketClient(capped)
    paths, truncated = await client.list_files("repo", "main")
    assert len(paths) == 3 and truncated is True and route.call_count == 2
    await client.aclose()


@respx.mock
async def test_read_file_text_and_the_limits(settings: Settings) -> None:
    respx.get(f"{BASE}/src/main/pkg/a%20b.py").mock(
        return_value=httpx.Response(200, text="x = 1\n")
    )
    respx.get(f"{BASE}/src/main/big.py").mock(return_value=httpx.Response(200, text="x" * 2000))
    respx.get(f"{BASE}/src/main/bin.py").mock(return_value=httpx.Response(200, content=b"a\x00b"))
    respx.get(f"{BASE}/src/main/gone.py").mock(return_value=httpx.Response(404))
    client = BitbucketClient(settings)
    assert await client.read_file("repo", "pkg/a b.py", "main") == "x = 1\n"
    assert await client.read_file("repo", "big.py", "main") is None
    assert await client.read_file("repo", "bin.py", "main") is None
    assert await client.read_file("repo", "gone.py", "main") is None
    await client.aclose()


@respx.mock
async def test_secret_files_are_never_requested(settings: Settings) -> None:
    anything = respx.get(url__regex=r".*").mock(return_value=httpx.Response(200, text="SECRET"))
    client = BitbucketClient(settings)
    for path in (".env", "keys/server.pem", "config/secrets.yaml", "../etc/passwd"):
        assert await client.read_file("repo", path, "main") is None
    assert anything.call_count == 0
    await client.aclose()


@respx.mock
async def test_recent_commits_are_parsed(settings: Settings) -> None:
    route = respx.get(f"{BASE}/commits/main").mock(
        return_value=httpx.Response(
            200,
            json={
                "values": [
                    {
                        "hash": "abcdef1234567890",
                        "date": "2026-11-30T10:00:00+00:00",
                        "message": "Fix resolver\n\nlong body",
                        "author": {"raw": "Dev One <dev@example.com>"},
                    }
                ]
            },
        )
    )
    client = BitbucketClient(settings)
    [commit] = await client.recent_commits("repo", "main", "pkg/a.py", limit=3)
    assert commit.sha == "abcdef1234567890" and commit.message == "Fix resolver"
    assert commit.date == "2026-11-30T10:00:00+00:00" and commit.author.startswith("Dev One")
    params = route.calls[0].request.url.params
    assert params["path"] == "pkg/a.py" and params["pagelen"] == "3"
    await client.aclose()


@respx.mock
async def test_pull_requests_are_best_effort(settings: Settings) -> None:
    respx.get(f"{BASE}/pullrequests").mock(
        side_effect=[
            httpx.Response(
                200, json={"values": [{"id": 12, "title": "AI-101 fix", "state": "MERGED"}]}
            ),
            httpx.Response(500),
            httpx.Response(500),
        ]
    )
    client = BitbucketClient(settings)
    assert await client.find_pull_requests("repo", "AI-101") == ["#12 AI-101 fix (MERGED)"]
    assert await client.find_pull_requests("repo", "AI-101") == []  # failure is swallowed
    await client.aclose()


@respx.mock
@pytest.mark.parametrize(
    ("status", "fragment"),
    [
        (401, "rejected the token"),
        (403, "read:repository"),
        (404, "PROJECT_REPO_MAP"),
    ],
)
async def test_errors_name_the_likely_cause(settings: Settings, status: int, fragment: str) -> None:
    respx.get(BASE).mock(return_value=httpx.Response(status))
    client = BitbucketClient(settings)
    with pytest.raises(CodeSourceError, match=fragment) as caught:
        await client.default_ref("repo")
    assert TOKEN not in str(caught.value)
    await client.aclose()


@respx.mock
async def test_one_retry_on_429_then_success(settings: Settings) -> None:
    route = respx.get(BASE).mock(
        side_effect=[
            httpx.Response(429),
            httpx.Response(200, json={"mainbranch": {"name": "main"}}),
        ]
    )
    client = BitbucketClient(settings)
    assert await client.default_ref("repo") == "main" and route.call_count == 2
    await client.aclose()


@respx.mock
async def test_gives_up_after_one_retry_and_reports_unreachable(settings: Settings) -> None:
    route = respx.get(BASE).mock(return_value=httpx.Response(503))
    client = BitbucketClient(settings)
    with pytest.raises(CodeSourceError, match="Bitbucket"):
        await client.default_ref("repo")
    assert route.call_count == 2
    respx.get(BASE).mock(side_effect=httpx.ConnectError("boom"))
    with pytest.raises(CodeSourceError, match="Cannot reach Bitbucket"):
        await client.default_ref("repo")
    await client.aclose()


def test_the_client_is_read_only() -> None:
    source = inspect.getsource(bitbucket)
    for verb in (".post(", ".put(", ".delete(", ".patch("):
        assert verb not in source
    assert not any(hasattr(BitbucketClient, m) for m in ("post", "put", "delete", "patch"))


@respx.mock
async def test_pages_of_vendored_files_cannot_be_followed_forever(settings: Settings) -> None:
    def page(request: httpx.Request) -> httpx.Response:
        n = int(request.url.params.get("page", "1"))
        return httpx.Response(
            200,
            json={
                "values": files(f"node_modules/p{n}/a.js", f"dist/b{n}.js"),
                "next": f"{BASE}/src/main/?page={n + 1}",
            },
        )

    route = respx.get(f"{BASE}/src/main/").mock(side_effect=page)
    client = BitbucketClient(settings)
    paths, truncated = await client.list_files("repo", "main")
    assert paths == [] and truncated is True  # the engineer is told the list was cut
    assert route.call_count <= settings.max_code_listing // 100 + 5
    await client.aclose()
