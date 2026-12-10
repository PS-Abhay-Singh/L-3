"""Branches: resolving a branch to its commit, and listing branches (Bitbucket, mocked)."""

from __future__ import annotations

import httpx
import pytest
import respx

from rca_agent.config import Settings
from rca_agent.integrations import bitbucket
from rca_agent.integrations.bitbucket import BitbucketClient
from rca_agent.integrations.code_source import BranchInfo, CodeSourceError, LocalSampleCodeSource

BASE = "https://api.bitbucket.org/2.0/repositories/ws/repo"
BRANCH = "backup/prod/from-2026-11-18"


@pytest.fixture(autouse=True)
def no_retry_delay(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(bitbucket, "RETRY_DELAY_SECONDS", 0)


@pytest.fixture
def client() -> BitbucketClient:
    settings = Settings(  # type: ignore[call-arg]
        _env_file=None,
        dev_mode=False,
        bitbucket_workspace="ws",
        bitbucket_email="me@example.com",
        bitbucket_api_token="tok",  # noqa: S106
        project_repo_map={"AI": ["repo"]},
    )
    return BitbucketClient(settings)


@respx.mock
async def test_a_branch_with_slashes_resolves_to_its_head_commit(client: BitbucketClient) -> None:
    route = respx.get(f"{BASE}/commits").mock(
        return_value=httpx.Response(200, json={"values": [{"hash": "abc123def4567890"}]})
    )
    assert await client.resolve_ref("repo", BRANCH) == (BRANCH, "abc123def4567890")
    params = route.calls[0].request.url.params
    assert (
        params["include"] == BRANCH and params["pagelen"] == "1"
    )  # a query value: slashes are safe
    await client.aclose()


@respx.mock
async def test_a_missing_branch_is_a_clear_error_that_names_it(client: BitbucketClient) -> None:
    respx.get(f"{BASE}/commits").mock(return_value=httpx.Response(404))
    with pytest.raises(CodeSourceError, match="backup/prod/from-2026-11-18"):
        await client.resolve_ref("repo", BRANCH)
    respx.get(f"{BASE}/commits").mock(return_value=httpx.Response(200, json={"values": []}))
    with pytest.raises(CodeSourceError, match="not found"):
        await client.resolve_ref("repo", BRANCH)
    await client.aclose()


@respx.mock
async def test_a_blank_branch_is_never_resolved(client: BitbucketClient) -> None:
    route = respx.get(f"{BASE}/commits").mock(return_value=httpx.Response(200, json={}))
    with pytest.raises(CodeSourceError):
        await client.resolve_ref("repo", "  ")
    assert not route.called
    await client.aclose()


@respx.mock
async def test_branches_are_listed_newest_first_and_filtered(client: BitbucketClient) -> None:
    route = respx.get(f"{BASE}/refs/branches").mock(
        return_value=httpx.Response(
            200,
            json={
                "values": [
                    {
                        "name": BRANCH,
                        "target": {"hash": "aaa111bbb222", "date": "2026-11-18T10:00:00"},
                    },
                    {"name": "main", "target": {"hash": "ccc333", "date": "2026-10-01T09:00:00"}},
                    {"name": "broken"},  # no target: still listed, without a commit
                ]
            },
        )
    )
    found = await client.list_branches("repo", "backup/prod", 50)
    assert found == [
        BranchInfo(BRANCH, "aaa111bbb222", "2026-11-18T10:00:00"),
        BranchInfo("main", "ccc333", "2026-10-01T09:00:00"),
        BranchInfo("broken", "", ""),
    ]
    params = route.calls[0].request.url.params
    assert params["sort"] == "-target.date" and params["pagelen"] == "50"
    assert params["q"] == 'name ~ "backup/prod"'
    await client.aclose()


@respx.mock
async def test_a_quote_in_the_filter_cannot_change_the_query(client: BitbucketClient) -> None:
    route = respx.get(f"{BASE}/refs/branches").mock(
        return_value=httpx.Response(200, json={"values": []})
    )
    await client.list_branches("repo", 'x" OR name ~ "y\\', 10)
    assert route.calls[0].request.url.params["q"] == 'name ~ "x OR name ~ y"'
    await client.list_branches("repo", "", 10)
    assert "q" not in route.calls[1].request.url.params
    await client.aclose()


@respx.mock
async def test_the_page_size_is_capped_at_100(client: BitbucketClient) -> None:
    route = respx.get(f"{BASE}/refs/branches").mock(
        return_value=httpx.Response(200, json={"values": []})
    )
    await client.list_branches("repo", "", 5000)
    assert route.calls[0].request.url.params["pagelen"] == "100"
    await client.aclose()


async def test_the_sample_source_has_one_branch_and_ignores_the_requested_one(tmp_path) -> None:  # type: ignore[no-untyped-def]
    source = LocalSampleCodeSource(tmp_path)
    assert await source.resolve_ref("any", BRANCH) == (BRANCH, None)
    assert await source.list_branches("any", "", 50) == [BranchInfo("main", "", "")]
