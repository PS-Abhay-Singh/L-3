"""The read-only OpenSearch client (HTTP mocked with respx)."""

from __future__ import annotations

import base64
import inspect
import json
from typing import Any

import httpx
import pytest
import respx

from rca_agent.config import Settings
from rca_agent.term_check import client as client_module
from rca_agent.term_check.client import HL_CLOSE, HL_OPEN, OpenSearchClient, TermCheckError

BASE = "https://os.example.com:9200"
URL = f"{BASE}/finance_reports_lucene_v3/_search"
PASSWORD = "s3cret-pw"


def settings(**extra: Any) -> Settings:
    values: dict[str, Any] = {
        "opensearch_url": BASE,
        "opensearch_user": "reader",
        "opensearch_password": PASSWORD,
        "opensearch_max_snippets": 3,
        "opensearch_max_chunks": 5,
    }
    values.update(extra)
    return Settings(_env_file=None, **values)  # type: ignore[call-arg]


@pytest.fixture(autouse=True)
def no_retry_wait(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(client_module, "RETRY_DELAY_SECONDS", 0)


def hits(*chunks: tuple[int, str], total: int | None = None) -> dict[str, Any]:
    return {
        "hits": {
            "total": {"value": len(chunks) if total is None else total, "relation": "eq"},
            "hits": [
                {"_source": {"chunk_index": n, "file_name": "70241.pdf", "content": text}}
                for n, text in chunks
            ],
        }
    }


def buckets(*names: str) -> dict[str, Any]:
    return {"aggregations": {"files": {"buckets": [{"key": n, "doc_count": 3} for n in names]}}}


def sent(route: respx.Route, index: int = 0) -> dict[str, Any]:
    body: dict[str, Any] = json.loads(route.calls[index].request.content)
    return body


# --- setup ------------------------------------------------------------------------------------


def test_missing_settings_say_what_to_set() -> None:
    for missing in ({"opensearch_url": ""}, {"opensearch_user": ""}, {"opensearch_password": None}):
        with pytest.raises(TermCheckError) as info:
            OpenSearchClient(settings(**missing))
        assert info.value.kind == "not_configured" and "OPENSEARCH_URL" in str(info.value)


@respx.mock
async def test_the_login_is_sent_as_basic_auth_to_the_index() -> None:
    route = respx.post(URL).mock(return_value=httpx.Response(200, json=buckets("70241.pdf")))
    client = OpenSearchClient(settings())
    await client.find_files("70241.pdf")
    await client.aclose()
    expected = "Basic " + base64.b64encode(f"reader:{PASSWORD}".encode()).decode()
    assert route.calls[0].request.headers["authorization"] == expected


# --- finding the file -------------------------------------------------------------------------


@respx.mock
async def test_an_exact_file_name_is_looked_up_with_a_term_query() -> None:
    route = respx.post(URL).mock(return_value=httpx.Response(200, json=buckets("70241.pdf")))
    client = OpenSearchClient(settings())
    assert await client.find_files("70241.pdf") == ["70241.pdf"]
    assert route.call_count == 1
    assert sent(route)["query"] == {"term": {"file_name.keyword": "70241.pdf"}}
    await client.aclose()


@respx.mock
async def test_without_an_exact_hit_a_prefix_search_lists_the_matches() -> None:
    route = respx.post(URL).mock(
        side_effect=[
            httpx.Response(200, json=buckets()),
            httpx.Response(200, json=buckets("70241.pdf", "70241_v2.pdf")),
        ]
    )
    client = OpenSearchClient(settings())
    assert await client.find_files("70241") == ["70241.pdf", "70241_v2.pdf"]
    assert sent(route, 1)["query"] == {"prefix": {"file_name.keyword": {"value": "70241"}}}
    await client.aclose()


@respx.mock
async def test_a_missing_file_gives_an_empty_list() -> None:
    respx.post(URL).mock(return_value=httpx.Response(200, json=buckets()))
    client = OpenSearchClient(settings())
    assert await client.find_files("nope.pdf") == []
    await client.aclose()


# --- the phrase search (the Dev Tools query) ---------------------------------------------------


@respx.mock
async def test_phrase_search_sends_the_dev_tools_query_and_reads_the_hits() -> None:
    body = hits((2, f"the {HL_OPEN}senior notes{HL_CLOSE} are"), total=7)
    body["hits"]["hits"][0]["highlight"] = {"content": [f"the {HL_OPEN}senior notes{HL_CLOSE} are"]}
    body["hits"]["hits"][0]["_source"].pop("content")
    route = respx.post(URL).mock(return_value=httpx.Response(200, json=body))
    client = OpenSearchClient(settings())
    total, found = await client.phrase_search("70241.pdf", ["senior notes"])
    await client.aclose()
    assert total == 7 and [(h.chunk, h.snippet) for h in found] == [
        (2, f"the {HL_OPEN}senior notes{HL_CLOSE} are")
    ]
    query = sent(route)
    assert query["size"] == 3 and query["track_total_hits"] is True
    assert query["_source"] == ["chunk_index", "file_name"]  # never the report text
    assert query["sort"] == [{"chunk_index": "asc"}]
    assert query["query"]["bool"]["filter"] == [{"term": {"file_name.keyword": "70241.pdf"}}]
    assert query["query"]["bool"]["must"] == [{"match_phrase": {"content": "senior notes"}}]
    field = query["highlight"]["fields"]["content"]
    assert field["fragment_size"] == 200
    assert query["highlight"]["pre_tags"] == [HL_OPEN]


@respx.mock
async def test_several_phrases_become_one_should_query() -> None:
    route = respx.post(URL).mock(return_value=httpx.Response(200, json=hits()))
    client = OpenSearchClient(settings())
    await client.phrase_search("70241.pdf", ["senior notes", "Senior Notes"])
    await client.aclose()
    bool_query = sent(route)["query"]["bool"]
    assert bool_query["should"] == [
        {"match_phrase": {"content": "senior notes"}},
        {"match_phrase": {"content": "Senior Notes"}},
    ]
    assert bool_query["minimum_should_match"] == 1 and "must" not in bool_query


@respx.mock
@pytest.mark.parametrize("term", ['5" "notes"', "a\\b", "what*", "who?", "x:y AND z", "a/b", "(a)"])
async def test_a_term_is_only_ever_a_json_value_never_query_syntax(term: str) -> None:
    route = respx.post(URL).mock(return_value=httpx.Response(200, json=hits()))
    client = OpenSearchClient(settings())
    await client.phrase_search("70241.pdf", [term])
    await client.find_files(term)
    await client.aclose()
    first = sent(route, 0)
    assert first["query"]["bool"]["must"] == [{"match_phrase": {"content": term}}]
    for call in route.calls:
        text = call.request.content.decode()
        for forbidden in ("query_string", "simple_query_string", "wildcard", "regexp"):
            assert forbidden not in text


# --- reading every chunk ----------------------------------------------------------------------


@respx.mock
async def test_chunks_are_paged_in_order_with_search_after(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(client_module, "PAGE_SIZE", 2)
    route = respx.post(URL).mock(
        side_effect=[
            httpx.Response(200, json=_with_sort(hits((1, "a"), (2, "b")))),
            httpx.Response(200, json=_with_sort(hits((3, "c")))),
        ]
    )
    client = OpenSearchClient(settings(opensearch_max_chunks=10))
    chunks, cut = await client.iter_chunks("70241.pdf")
    await client.aclose()
    assert [(c.number, c.text) for c in chunks] == [(1, "a"), (2, "b"), (3, "c")]
    assert cut is False and route.call_count == 2
    first, second = sent(route, 0), sent(route, 1)
    assert first["sort"] == [{"chunk_index": "asc"}] and "search_after" not in first
    assert first["_source"] == ["chunk_index", "content"] and first["size"] == 2
    assert second["search_after"] == [2]


def _with_sort(body: dict[str, Any]) -> dict[str, Any]:
    for hit in body["hits"]["hits"]:
        hit["sort"] = [hit["_source"]["chunk_index"]]
    return body


@respx.mock
async def test_more_chunks_than_the_cap_are_cut_off_and_say_so() -> None:
    route = respx.post(URL).mock(
        return_value=httpx.Response(
            200, json=_with_sort(hits(*[(n, f"t{n}") for n in range(1, 5)]))
        )
    )
    client = OpenSearchClient(settings(opensearch_max_chunks=3))
    chunks, cut = await client.iter_chunks("70241.pdf")
    await client.aclose()
    assert [c.number for c in chunks] == [1, 2, 3] and cut is True
    assert sent(route)["size"] == 4  # one more than the cap, to know whether there is more


@respx.mock
async def test_a_file_of_exactly_the_cap_is_not_cut_off() -> None:
    respx.post(URL).mock(
        return_value=httpx.Response(200, json=_with_sort(hits((1, "a"), (2, "b"))))
    )
    client = OpenSearchClient(settings(opensearch_max_chunks=2))
    chunks, cut = await client.iter_chunks("70241.pdf")
    await client.aclose()
    assert len(chunks) == 2 and cut is False


@respx.mock
async def test_paging_stops_when_a_page_makes_no_progress(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(client_module, "PAGE_SIZE", 2)
    page = _with_sort(hits((1, "a"), (1, "a again")))  # duplicate chunk numbers: a bad index
    route = respx.post(URL).mock(return_value=httpx.Response(200, json=page))
    client = OpenSearchClient(settings(opensearch_max_chunks=100))
    chunks, _ = await client.iter_chunks("70241.pdf")
    await client.aclose()
    assert route.call_count == 2 and len(chunks) == 2  # the repeated page is not added again


# --- errors -----------------------------------------------------------------------------------


@respx.mock
@pytest.mark.parametrize("status", [401, 403])
async def test_a_rejected_login_is_an_auth_error_without_the_password(status: int) -> None:
    respx.post(URL).mock(return_value=httpx.Response(status, text="nope"))
    client = OpenSearchClient(settings())
    with pytest.raises(TermCheckError) as info:
        await client.find_files("70241.pdf")
    await client.aclose()
    assert info.value.kind == "auth" and "OPENSEARCH_PASSWORD" in str(info.value)
    assert PASSWORD not in str(info.value) and PASSWORD not in repr(info.value)


@respx.mock
async def test_an_unreachable_server_is_reported_apart_from_a_timeout() -> None:
    respx.post(URL).mock(side_effect=httpx.ConnectError("boom"))
    client = OpenSearchClient(settings())
    with pytest.raises(TermCheckError) as info:
        await client.find_files("70241.pdf")
    await client.aclose()
    assert info.value.kind == "unreachable" and "OPENSEARCH_URL" in str(info.value)


@respx.mock
async def test_a_slow_server_is_a_timeout_and_is_not_retried() -> None:
    route = respx.post(URL).mock(side_effect=httpx.ReadTimeout("slow"))
    client = OpenSearchClient(settings())
    with pytest.raises(TermCheckError) as info:
        await client.find_files("70241.pdf")
    await client.aclose()
    assert info.value.kind == "timeout" and route.call_count == 1


@respx.mock
async def test_a_busy_server_is_retried_once_then_works() -> None:
    route = respx.post(URL).mock(
        side_effect=[httpx.Response(503), httpx.Response(200, json=buckets("70241.pdf"))]
    )
    client = OpenSearchClient(settings())
    assert await client.find_files("70241.pdf") == ["70241.pdf"]
    await client.aclose()
    assert route.call_count == 2


@respx.mock
async def test_a_server_that_keeps_failing_is_a_server_error() -> None:
    respx.post(URL).mock(return_value=httpx.Response(500, text="internal secret detail"))
    client = OpenSearchClient(settings())
    with pytest.raises(TermCheckError) as info:
        await client.find_files("70241.pdf")
    await client.aclose()
    assert info.value.kind == "server" and "500" in str(info.value)
    assert "internal secret detail" not in str(info.value)


@respx.mock
async def test_a_missing_index_is_explained() -> None:
    respx.post(URL).mock(return_value=httpx.Response(404, json={"error": "index_not_found"}))
    client = OpenSearchClient(settings())
    with pytest.raises(TermCheckError) as info:
        await client.find_files("70241.pdf")
    await client.aclose()
    assert info.value.kind == "server" and "OPENSEARCH_INDEX" in str(info.value)


@respx.mock
async def test_a_reply_that_is_not_json_is_a_server_error() -> None:
    respx.post(URL).mock(return_value=httpx.Response(200, text="<html>proxy</html>"))
    client = OpenSearchClient(settings())
    with pytest.raises(TermCheckError) as info:
        await client.find_files("70241.pdf")
    await client.aclose()
    assert info.value.kind == "server"


# --- safety ------------------------------------------------------------------------------------


def test_the_client_only_searches() -> None:
    source = inspect.getsource(client_module.OpenSearchClient)
    for verb in ("put", "delete", "patch", "get", "head", "request", "stream", "send"):
        assert f"_client.{verb}(" not in source
    assert source.count("_client.post(") == 1  # the one place a request leaves
    assert "/_search" in source
    for path in ("/_bulk", "/_update", "/_delete", "/_doc", "/_create"):
        assert path not in source


def test_certificate_checking_follows_the_settings(tmp_path: Any) -> None:
    ca = tmp_path / "ca.pem"
    ca.write_text("x")
    assert client_module.verify_option(settings()) is True
    assert client_module.verify_option(settings(opensearch_verify_certs=False)) is False
    assert client_module.verify_option(settings(opensearch_ca_certs=ca)) == str(ca)


@pytest.mark.parametrize(
    "url", ["vpc-x.us-east-1.es.amazonaws.com", "//host/path", "ftp://host", "host:9200"]
)
def test_a_url_without_http_or_https_is_explained_before_any_request(url: str) -> None:
    with pytest.raises(TermCheckError) as info:
        OpenSearchClient(settings(opensearch_url=url))
    assert info.value.kind == "not_configured"
    assert "https://" in str(info.value) and "OPENSEARCH_URL" in str(info.value)


def test_a_url_with_a_path_is_rejected_because_the_app_adds_its_own() -> None:
    with pytest.raises(TermCheckError, match="host address only"):
        OpenSearchClient(settings(opensearch_url=f"{BASE}/_dashboards/app/dev_tools"))
