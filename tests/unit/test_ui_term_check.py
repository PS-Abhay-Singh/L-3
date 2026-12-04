"""The Term check page (a separate Streamlit page) and its helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from streamlit.testing.v1 import AppTest

from rca_agent.ui.term_check_helpers import (
    build_term_request,
    chunk_label,
    parse_terms,
    result_label,
)

ROOT = Path(__file__).resolve().parents[2]
PAGE = ROOT / "src" / "rca_agent" / "ui" / "pages" / "1_Term_check.py"
APP = ROOT / "src" / "rca_agent" / "ui" / "app.py"

FOUND = {
    "term": "senior notes",
    "found": True,
    "match_count": 2,
    "matches": [
        {"chunks": [2], "snippet": "the **senior notes** are due"},
        {"chunks": [4, 5], "snippet": "more **senior notes** here"},
    ],
    "variants_tried": [],
    "method": "phrase",
    "cut_off": False,
}
MISSING = {
    "term": "zzz",
    "found": False,
    "match_count": 0,
    "matches": [],
    "variants_tried": ["ZZZ", "Zzz"],
    "method": "none",
    "cut_off": False,
}
RESPONSE = {
    "file_name": "70241",
    "file_found": True,
    "matched_file": "70241.pdf",
    "ambiguous_files": [],
    "terms": [FOUND, MISSING],
    "chunks_scanned": 12,
    "warnings": [],
}


class FakeResponse:
    def __init__(self, data: Any, status: int = 200) -> None:
        self._data = data
        self.status_code = status
        self.text = data if isinstance(data, str) else json.dumps(data)

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise httpx.HTTPStatusError(
                "bad",
                request=httpx.Request("POST", "http://x"),
                response=httpx.Response(self.status_code, text=self.text),
            )

    def json(self) -> Any:
        return self._data


class Api:
    def __init__(self) -> None:
        self.posts: list[tuple[str, Any, float | None]] = []
        self.routes: dict[tuple[str, str], FakeResponse] = {
            ("GET", "/term-check/status"): FakeResponse(
                {"configured": True, "index": "finance_reports_lucene_v3"}
            ),
            ("POST", "/term-check"): FakeResponse(RESPONSE),
        }

    def __call__(self, method: str, url: str, **kwargs: Any) -> FakeResponse:
        path = "/" + url.split("://", 1)[1].split("/", 1)[1]
        if method == "POST":
            self.posts.append((path, kwargs.get("json"), kwargs.get("timeout")))
        return self.routes[(method, path)]


@pytest.fixture
def api(monkeypatch: pytest.MonkeyPatch) -> Api:
    fake = Api()
    monkeypatch.setattr(httpx, "request", fake)
    return fake


def start() -> AppTest:
    at = AppTest.from_file(str(PAGE), default_timeout=30).run()
    assert not at.exception
    return at


def check(at: AppTest, file_name: str = "70241", terms: str = "senior notes\nzzz") -> AppTest:
    at.text_input(key="tc_file").set_value(file_name)
    at.text_area(key="tc_terms").set_value(terms)
    at.run()
    next(b for b in at.button if b.label == "Check terms").click().run()
    assert not at.exception
    return at


def shown(at: AppTest) -> str:
    return " ".join(m.value for m in at.markdown)


# --- helpers ------------------------------------------------------------------------------------


def test_terms_are_one_per_line_and_keep_their_commas() -> None:
    assert parse_terms("senior notes\n\n  Smith, John  \r\nx") == [
        "senior notes",
        "Smith, John",
        "x",
    ]
    assert parse_terms("") == []


def test_build_request_trims_and_checks_before_anything_is_sent() -> None:
    assert build_term_request(" 70241.pdf ", "a\nb") == {
        "file_name": "70241.pdf",
        "terms": ["a", "b"],
    }
    for name, terms in [("", "a"), ("a.pdf", ""), ("a.pdf", "  \n "), ("a/b.pdf", "a")]:
        with pytest.raises(ValueError):
            build_term_request(name, terms)
    with pytest.raises(ValueError, match="At most 20"):
        build_term_request("a.pdf", "\n".join(f"t{i}" for i in range(21)))
    with pytest.raises(ValueError, match="200 characters"):
        build_term_request("a.pdf", "x" * 201)


def test_labels_say_how_a_term_was_found() -> None:
    assert result_label(FOUND) == "Found in 2 chunks"
    assert "variant" in result_label({**FOUND, "method": "variant", "match_count": 1})
    assert "chunk boundary" in result_label({**FOUND, "method": "joined"})
    assert result_label(MISSING) == "Not found"
    assert "cut off" in result_label({**MISSING, "cut_off": True}).lower()
    assert chunk_label([3]) == "Chunk 3" and chunk_label([3, 4]) == "Chunks 3-4"
    assert chunk_label([]) == "Chunk ?"


# --- the page -----------------------------------------------------------------------------------


def test_the_page_starts_with_a_form_and_asks_nothing_of_opensearch(api: Api) -> None:
    at = start()
    assert at.title[0].value == "Term check"
    assert any(b.label == "Check terms" and not b.disabled for b in at.button)
    assert api.posts == []


def test_not_configured_says_what_to_set_and_disables_the_button(api: Api) -> None:
    api.routes[("GET", "/term-check/status")] = FakeResponse({"configured": False, "index": "i"})
    at = start()
    assert any("OPENSEARCH_URL" in i.value for i in at.info)
    assert all(b.disabled for b in at.button if b.label == "Check terms")


def test_empty_input_shows_an_error_and_posts_nothing(api: Api) -> None:
    at = check(start(), file_name="", terms="")
    assert at.error and api.posts == []
    at = check(start(), file_name="70241.pdf", terms="  ")
    assert at.error and api.posts == []


def test_a_check_posts_the_file_and_terms_then_shows_each_result(api: Api) -> None:
    at = check(start())
    (path, body, timeout) = api.posts[-1]
    assert path == "/term-check" and body == {
        "file_name": "70241",
        "terms": ["senior notes", "zzz"],
    }
    assert timeout is not None and timeout >= 30
    text = shown(at)
    assert "70241.pdf" in text and "the **senior notes** are due" in text
    assert "Chunk 2" in text and "Chunks 4-5" in text
    assert ":green-badge[Found]" in text and ":red-badge[Not found]" in text
    assert {m.label: m.value for m in at.metric} == {
        "Terms found": "1 of 2",
        "Chunks scanned": "12",
    }
    assert any("ZZZ" in c.value for c in at.caption)  # the variants that were tried


def test_a_missing_file_is_a_clear_message_not_an_error(api: Api) -> None:
    api.routes[("POST", "/term-check")] = FakeResponse(
        {**RESPONSE, "file_found": False, "matched_file": None, "terms": []}
    )
    at = check(start())
    assert not at.error and any("No file named" in w.value for w in at.warning)


def test_several_matching_files_are_listed_and_the_exact_name_is_asked_for(api: Api) -> None:
    api.routes[("POST", "/term-check")] = FakeResponse(
        {
            **RESPONSE,
            "matched_file": None,
            "terms": [],
            "ambiguous_files": ["70241.pdf", "70241_v2.pdf"],
            "warnings": ["'70241' matches 2 files. Type the exact file name."],
        }
    )
    at = check(start())
    text = shown(at)
    assert "70241_v2.pdf" in text and any("exact file name" in w.value for w in at.warning)


def test_a_cut_off_warning_is_shown(api: Api) -> None:
    api.routes[("POST", "/term-check")] = FakeResponse(
        {
            **RESPONSE,
            "terms": [{**MISSING, "cut_off": True}],
            "warnings": ["a.pdf has more chunks than the limit, so only the first 5000 were read."],
        }
    )
    at = check(start())
    assert any("only the first 5000" in w.value for w in at.warning)


def test_report_text_in_a_snippet_cannot_inject_html(api: Api) -> None:
    api.routes[("POST", "/term-check")] = FakeResponse(
        {
            **RESPONSE,
            "terms": [{**FOUND, "matches": [{"chunks": [1], "snippet": "**x** &lt;img&gt;"}]}],
        }
    )
    assert "<img" not in shown(check(start()))


def test_an_api_error_is_shown_and_the_page_stays(api: Api) -> None:
    api.routes[("POST", "/term-check")] = FakeResponse("OpenSearch rejected the login", 502)
    at = check(start())
    assert not at.exception
    assert at.error and "502" in at.error[0].value and "rejected the login" in at.error[0].value


def test_an_unreachable_api_is_explained(api: Api, monkeypatch: pytest.MonkeyPatch) -> None:
    def down(method: str, url: str, **kwargs: Any) -> FakeResponse:
        raise httpx.ConnectError("down")

    monkeypatch.setattr(httpx, "request", down)
    at = AppTest.from_file(str(PAGE), default_timeout=30).run()
    assert not at.exception and at.error and "Cannot reach the API" in at.error[0].value
