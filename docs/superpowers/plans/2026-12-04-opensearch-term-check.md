# OpenSearch Term Check Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Status:** BUILT (Tasks 1 to 6) on branch `opensearch-term-check`, tested against mocks and a local fake OpenSearch. Task 7 (the real index) is still the owner's.

**Goal:** On its own Streamlit page, let an engineer type a report file name and one or more terms and see, per term, whether the term appears in that file in the `finance_reports_lucene_v3` OpenSearch index, with chunk numbers and short snippets.

**Architecture:** A self-contained feature, separate from the ticket flow: one new package `src/rca_agent/term_check/` (models, read-only OpenSearch client, search logic), one API router file, one Streamlit page file. No AI model is involved and no Jira, Bitbucket or ticket state is touched. The search is plain code with fixed query templates.

**Tech Stack:** Python 3.13, `httpx` (already a dependency), `pydantic` v2, FastAPI, Streamlit multipage (`pages/`), `respx` and `pytest` for tests. No new dependency.

**Spec:** none. This plan is the design; the "Decisions" section below is what the owner approves.

## Project status this plan builds on

Phases 1 to 3 are on `main` (`7f69de8`): Jira tickets, evidence checks, trace/evidence culprit finding, RCA from Bitbucket code, the In Progress list, a Jira cache, and a full-width Streamlit UI. 503 tests pass; `ruff` (line length 100) and `mypy --strict` are clean. The UI is one script, `src/rca_agent/ui/app.py`, run with `streamlit run src/rca_agent/ui/app.py`; the API is `rca_agent.api.main:app`. Settings live in one `Settings` class in `config.py` (secrets are `SecretStr`, blank env values mean "not set"). Integrations are small `httpx` clients (`integrations/jira.py`, `integrations/bitbucket.py`) tested with `respx`; API tests override dependencies with `app.dependency_overrides`; UI tests use Streamlit `AppTest` with a fake `httpx.request`.

## What changed from the first draft of this plan

| First draft | This plan | Why |
|---|---|---|
| `opensearch-py` library | Plain `httpx` client | Already a dependency, same style and `respx` mocking as Jira/Bitbucket, no new package. The feature needs only `_search` (and `_mapping` in the check script). |
| Files `integrations/opensearch.py`, `agent/term_check.py` | One package `src/rca_agent/term_check/` | `agent/` holds AI code and this has none. One folder plus two small files elsewhere means the feature can be removed cleanly. |
| "A Streamlit section" | A separate Streamlit **page** `ui/pages/1_Term_check.py` | Matches "different page" and leaves `app.py` and its tests untouched. |
| `requirements.txt` change | No change | No new dependency. |
| "Later, call it from the ticket flow" | Out of scope | The feature stays isolated, as requested. |
| Prefix match "finds `70241.pdf`" | If the prefix matches more than one file, ask for the exact name | `70241` could match `70241.pdf` and `70241_v2.pdf`; silently picking one gives a wrong answer. |
| Fetch all chunks "with paging" | `search_after` paging, capped by `OPENSEARCH_MAX_CHUNKS`, chunks fetched once per request | `from`+`size` stops at 10,000; scroll and point-in-time need extra permissions a read-only user may lack. |
| Snippets shown as returned | Snippets pass through the project's existing `neutralise()` before display | Report text is untrusted; the UI renders Markdown. |
| Error handling "clear errors" | Mapped to the project's conventions: 503 not configured, 502 for rejected login, unreachable, timeout and server errors, each with its own message | Same as Jira (`502 Jira request failed`) and the code source. |
| Not mentioned | `DEV_MODE` is ignored by this feature; no caching; nothing stored | Jira and Bitbucket switch to sample data in dev mode; a term check against an index has no sample version, so it is either configured or shows "not configured". |

## Global Constraints

- Read-only: the client sends only `POST /{index}/_search` (a read) and, in the check script, `GET /{index}/_mapping`. A test asserts the client source has no other request paths or verbs.
- Query text is never built into a query string: file name and term go into JSON fields of fixed templates (`term`, `prefix`, `match_phrase`). Never `query_string`, `wildcard` or `regexp`.
- Credentials only from `.env` via `Settings`; the password is a `SecretStr`; never logged or returned by the API.
- Nothing from report text or terms is logged. Snippets are capped at about 200 characters.
- Certificate checking stays on (`OPENSEARCH_VERIFY_CERTS=true` by default); a private CA goes in `OPENSEARCH_CA_CERTS`.
- Input limits: file name 1 to 200 characters from `[A-Za-z0-9._ -]`; term 1 to 200 characters, no control characters; at most 20 terms per request (duplicates removed).
- Same code style as the project: `from __future__ import annotations`, `mypy --strict`, ruff line length 100.
- Do not edit `.env.example` or `.gitignore`; the owner does. The lines to add are listed in Task 6.

## Review Focus

- A term containing quotes, backslashes, `*`, `?`, `:` or `/` is searched literally and cannot change the query shape (test on the request body).
- A prefix that matches several files returns the list and searches none of them.
- A file with more than the chunk cap says "cut off" and never claims "not found" as if it had read everything.
- A phrase split across two chunks is found and reported with both chunk numbers.
- Wrong password, unreachable host and slow server each give a different, readable message, and the password never appears in any response.

## File structure

- Create `src/rca_agent/term_check/__init__.py`, `models.py`, `client.py`, `checker.py`
- Create `src/rca_agent/api/term_check.py` (router, `include_router` added to `main.py`: the one line of shared code touched)
- Create `src/rca_agent/ui/pages/1_Term_check.py`, `src/rca_agent/ui/term_check_helpers.py`
- Modify `src/rca_agent/config.py` (settings only), `src/rca_agent/api/main.py` (one `include_router`), `README.md`
- Create `scripts/check_opensearch.py`
- Tests: `tests/unit/test_term_check_models.py`, `tests/integration/test_opensearch_client.py`, `tests/unit/test_term_checker.py`, `tests/integration/test_term_check_api.py`, `tests/unit/test_ui_term_check.py`

## Task 0: Owner prerequisites (not code)

- [ ] A read-only OpenSearch user that can only search `finance_reports_lucene_v3`.
- [ ] In Dev Tools run `GET finance_reports_lucene_v3/_mapping`. Confirm `content` is `text`, `file_name.keyword` exists, and that `chunk_index` (the chunk number field used in the Dev Tools query you shared) is a sortable number field. It is used for ordered paging and for chunk numbers in results.
- [ ] The machine running the API can reach the OpenSearch address (VPN, same network or allowed IP).
- [ ] Do file names always end in `.pdf`? Is the full name unique per file, or can two files share a number prefix?
- [ ] Does the cluster use a private certificate (then `OPENSEARCH_CA_CERTS` is needed)?

## Task 1: Settings and models

**Files:** modify `config.py`; create `term_check/__init__.py`, `term_check/models.py`; test `tests/unit/test_term_check_models.py`

**Interfaces, produces:**
- Settings: `opensearch_url: str = ""`, `opensearch_index: str = "finance_reports_lucene_v3"`, `opensearch_user: str = ""`, `opensearch_password: SecretStr | None`, `opensearch_verify_certs: bool = True`, `opensearch_ca_certs: Path | None = None`, `opensearch_timeout_seconds: float = 15`, `opensearch_max_snippets: int = Field(5, ge=1, le=50)`, `opensearch_max_chunks: int = Field(5000, ge=1)`, `opensearch_chunk_field: str = "chunk_index"`.
- `TermCheckRequest(file_name: str, terms: list[str])` with the Global Constraints validation (trimmed, de-duplicated, errors as `ValidationError`).
- `TermMatch(chunks: list[int], snippet: str)`.
- `TermResult(term: str, found: bool, match_count: int, matches: list[TermMatch], variants_tried: list[str], method: Literal["phrase", "variant", "joined", "none"], cut_off: bool)`.
- `TermCheckResponse(file_name: str, file_found: bool, matched_file: str | None, ambiguous_files: list[str], terms: list[TermResult], chunks_scanned: int | None, warnings: list[str])`.

- [ ] Write tests: valid request; empty or over-long file name; disallowed characters (`/`, `*`, `"`); more than 20 terms; blank term; control character in a term; duplicates removed; defaults of the new settings; negative or zero limits rejected.
- [ ] Run, see them fail. Implement the settings and models. Run, see them pass.
- [ ] Commit.

## Task 2: Read-only OpenSearch client

**Files:** create `term_check/client.py`; test `tests/integration/test_opensearch_client.py`

**Interfaces, produces:**
- `class TermCheckError(Exception)` with `.kind: Literal["not_configured", "auth", "unreachable", "timeout", "server"]`.
- `class OpenSearchClient(settings, client: httpx.AsyncClient | None = None)`; raises `TermCheckError("not_configured")` when URL, user or password is missing. Basic auth, `verify` from settings (or the CA file), timeout from settings, retries on 429/500/502/503/504 like the Bitbucket client.
- `async def find_files(name: str) -> list[str]`: exact `term` on `file_name.keyword`, else `prefix`; returns matching file names (capped at 20).
- `async def phrase_search(file_name: str, phrases: list[str]) -> tuple[int, list[RawHit]]`: one query that is the Dev Tools query below with the file name and phrases filled in as JSON values: `bool.filter` on `file_name.keyword`, `match_phrase` on `content` (one phrase, or a `bool.should` of the variants), `_source` limited to `[opensearch_chunk_field, "file_name"]` so report text is never downloaded, highlight on `content` with fixed markers and `fragment_size` 200, `sort` by the chunk field ascending, `track_total_hits` true; returns the total chunk count and up to `opensearch_max_snippets` hits.
- `async def iter_chunks(file_name: str) -> tuple[list[Chunk], bool]`: `search_after` paging (page size 500) sorted by `opensearch_chunk_field` plus a unique tiebreaker, stops at `opensearch_max_chunks`; the bool says "cut off".
- `async def aclose()`.

- [ ] Write `respx` tests: exact hit; prefix fallback; request bodies use `term`/`prefix`/`match_phrase` with the raw text as a JSON value (including a term with quotes, backslash, `*`, `?`); Basic auth header present; password absent from every error message; 401/403 gives `kind="auth"`; connect error gives `unreachable`; read timeout gives `timeout`; 503 then 200 retries once; 500 forever gives `server`; paging stops at the cap and reports cut off; source inspection test: only `_search` is requested and no `.put(`, `.delete(`, `.patch(`.
- [ ] Run, see them fail. Implement. Run, see them pass. Commit.

## Task 3: Search logic

**Files:** create `term_check/checker.py`; test `tests/unit/test_term_checker.py` (a fake client, no HTTP)

**Interfaces, produces:** `async def check_terms(client, request: TermCheckRequest) -> TermCheckResponse`, and a pure `def variants(term: str) -> list[str]` (original, lower, UPPER, Title, hyphen to space and back, simple singular/plural; at most 6, no duplicates).

Algorithm:
1. Resolve the file: exact name, else prefix. None found: `file_found=False`, no term searched (this is "file not in the index", reported apart from "term not found"). More than one prefix match: `ambiguous_files` filled, nothing searched.
2. Per term, one phrase search of `[term]`. Found: method `phrase`.
3. Not found: one search of all `variants(term)`. Found: method `variant`, `variants_tried` filled.
4. Still not found: fetch the file's chunks once (shared by all remaining terms), join them in order with a newline, normalise case and whitespace, search the term and its variants in the joined text. A hit across a chunk boundary is reported with both chunk numbers (`chunks=[n, n+1]`). Found: method `joined`. If the chunk cap cut the file, a not-found result sets `cut_off=True` and adds a warning, so "not found" is never overstated.
5. Snippets are cut to about 200 characters, passed through `neutralise()` (from `agent/rca_markdown.py`), and the highlight markers are turned into bold markers.

- [ ] Write tests: found by phrase; found only by a variant (plural, hyphen/space); phrase split across two chunks; file missing vs file found but term missing (different fields); ambiguous prefix searches nothing; more than 1000 chunks still scanned in order; cap reached gives `cut_off` and a warning; chunks fetched only once for several terms; a snippet with `![x](http://evil)` and `<img>` is neutralised; `variants` limits and de-duplication.
- [ ] Run, see them fail. Implement. Run, see them pass. Commit.

## Task 4: API router

**Files:** create `api/term_check.py`; modify `api/main.py` (one `app.include_router`); test `tests/integration/test_term_check_api.py`

**Interfaces, produces:** `POST /term-check` (body `TermCheckRequest`, response `TermCheckResponse`); `GET /term-check/status` returning `{"configured": bool, "index": str}`. The client is created per request in a yielding dependency (`get_term_client`, overridable in tests) and closed after, so `main.py`'s lifespan is not touched.

Status mapping: not configured 503 ("Set OPENSEARCH_URL, OPENSEARCH_USER and OPENSEARCH_PASSWORD in .env."); `auth` 502 ("OpenSearch rejected the login: check the user and password."); `unreachable` 502 ("Cannot reach OpenSearch: check the address and VPN."); `timeout` 502 ("OpenSearch took too long to answer."); `server` 502; invalid input 422.

- [ ] Write tests with `TestClient` and an overridden client: success round trip; each error kind maps to its status and message; password never in a body; 422 for bad input; `/term-check/status` configured and not configured; the rest of the API (`/health`, `/tickets`) unchanged.
- [ ] Run, see them fail. Implement. Run, see them pass. Commit.

## Task 5: Streamlit page

**Files:** create `ui/pages/1_Term_check.py`, `ui/term_check_helpers.py`; test `tests/unit/test_ui_term_check.py`

Streamlit shows pages from a `pages/` folder next to the entry script in the sidebar. The ticket page appears there as "app" and the new page as "Term check"; the ticket sidebar below is unchanged. `app.py` is not edited, and `AppTest.from_file(app.py)` tests do not load other pages.

Page layout (full width, like the ticket page): title; a status caption from `GET /term-check/status` (an info box with the `.env` names when not configured); a bordered card with a file name box, a terms box (one per line; a comma stays part of the term) and a **Check terms** button; below it a summary row (terms found of total, chunks scanned) and one bordered result per term: a green or red badge, match count, how it was found (phrase, variant, joined text), the variants tried, and the snippets with chunk numbers. File missing, ambiguous names (listed) and cut-off warnings are shown as their own messages. Errors from the API are shown with the status and detail, like the ticket page (`show_error`).

Helpers (pure, tested): `parse_terms(text) -> list[str]`, `build_term_request(file_name, text) -> dict`, `result_label(result) -> str`.

- [ ] Write `AppTest` tests with a fake `httpx.request`: not-configured message and disabled button; empty file name or terms shows an error and posts nothing; a successful check shows badges, counts, snippets and chunk numbers; file-missing and ambiguous messages; cut-off warning; an API error keeps the page; `parse_terms` cases.
- [ ] Run, see them fail. Implement. Run, see them pass. Commit.

## Task 6: Connection check script, docs

**Files:** create `scripts/check_opensearch.py`; modify `README.md`

- [ ] The script loads `Settings`, then reports in plain steps: address reachable, login accepted, index readable, `content` is `text`, `file_name.keyword` present, the chunk field exists. With a file name and term as arguments it runs the real check and prints the matches. It prints no password and no report text beyond the capped snippets.
- [ ] README: a "Term check" section (what it does, the page, the endpoints, the settings table, that it ignores `DEV_MODE`, how to run the script) and the new test count.
- [ ] Lines for the owner to add to `.env.example` (placeholders only):

```
# Term check (OpenSearch, read-only user)
# OPENSEARCH_URL=https://your-opensearch-host:9200
# OPENSEARCH_INDEX=finance_reports_lucene_v3
# OPENSEARCH_USER=
# OPENSEARCH_PASSWORD=
# OPENSEARCH_VERIFY_CERTS=true
# OPENSEARCH_CA_CERTS=
# OPENSEARCH_TIMEOUT_SECONDS=15
# OPENSEARCH_MAX_SNIPPETS=5
# OPENSEARCH_MAX_CHUNKS=5000
# OPENSEARCH_CHUNK_FIELD=chunk_index
```

- [ ] Run the whole suite, `ruff check src tests`, `ruff format src tests`, `mypy src` (all must be clean). Commit.

## Task 7: Acceptance on the real index (owner's machine)

- [ ] Run `python scripts/check_opensearch.py` then `python scripts/check_opensearch.py 70241.pdf "senior notes"`. Compare the match count and chunk numbers with the same search in Dev Tools.
- [ ] Open the Term check page and repeat. Also try: a missing file, `70241` (prefix), a term with a hyphen, a phrase that spans two chunks.

## Risks

- This environment cannot reach your OpenSearch, so all tests use mocks. Task 7 is the real proof, and the script makes it quick.
- Analyzers may treat words differently from exact text. The variant and joined-text steps cover this, but the acceptance run decides whether more variants are needed.
- The chunk-order field is unknown until Task 0. If chunks have no order field, ordered paging (and cross-chunk phrase detection) cannot be done and step 4 of the search is dropped.
- A very large file costs many page requests in step 4. The chunk cap (default 5000) bounds this, and the result says when it was reached.

## Appendix: the Dev Tools query this plan reproduces

The owner's working query, which Task 2 `phrase_search` sends (as `POST /{index}/_search`; Dev Tools' `GET` with a body is the same request) and whose results Task 7 compares against:

```
GET finance_reports_lucene_v3/_search
{
  "size": 50,
  "_source": ["chunk_index", "file_name"],
  "query": { "bool": {
    "filter": [{ "term":  { "file_name.keyword": "70241.pdf" } }],
    "must":   [{ "match_phrase": { "content": "senior notes" } }]
  }},
  "highlight": { "fields": { "content": { "fragment_size": 200 } } },
  "sort": [{ "chunk_index": "asc" }]
}
```

Differences on purpose: the app builds this body itself from a fixed template (nobody pastes a query into the page), uses `opensearch_max_snippets` (default 5) as `size` while still counting every matching chunk, and adds the variant and joined-text fallbacks when the phrase finds nothing.
