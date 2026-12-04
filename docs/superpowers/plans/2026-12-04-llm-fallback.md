# LLM Fallback (OpenAI, then NVIDIA) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Use an NVIDIA API key, through the OpenAI SDK, as a fallback when OpenAI cannot answer, and make it obvious in code, logs, API and UI when the fallback ran.

**Architecture:** A new `rca_agent/llm/` package: one provider class per vendor (`OpenAIProvider`, `NvidiaProvider`), a `ProviderChain` that tries them in order and records each attempt, and a single `build_chain(settings)` that is the only place stating "OpenAI first, NVIDIA second". `TicketAnalyzer` and `EvidenceChecker` call the chain instead of the OpenAI client directly.

**Tech Stack:** Python 3.11+, OpenAI SDK (`AsyncOpenAI`, `base_url` for NVIDIA), pydantic v2, FastAPI, Streamlit, pytest + pytest-asyncio, ruff, `mypy --strict`.

**Spec:** `docs/superpowers/specs/2026-12-04-llm-fallback-design.md`

## Global Constraints

- OpenAI SDK only. NVIDIA endpoint default `https://integrate.api.nvidia.com/v1`, model default `meta/llama-3.3-70b-instruct`; settings `NVIDIA_API_KEY`, `NVIDIA_MODEL`, `NVIDIA_BASE_URL`. Secrets only in `.env`; `.env.example` gets blank placeholders only.
- Provider order is defined only in `build_chain`: OpenAI (if `OPENAI_API_KEY`), then NVIDIA (if `NVIDIA_API_KEY`). One key set means that provider alone.
- Fallback triggers (the failed provider raises `ProviderError(reason)`): connection error, timeout, rate limit, 5xx, auth error, bad request, no usable output, invalid JSON. A model refusal raises `ModelRefusal` and never falls back.
- Attempt errors carry a short reason string only (e.g. `rate limit`), never raw exception text, ticket text or evidence. Log a WARNING per failed attempt and an INFO for the provider that answered; no secrets or content in logs.
- `AnalysisError` keeps working for existing callers: it moves to `rca_agent/llm/errors.py` and is re-exported from `rca_agent/agent/ticket_analyzer.py`. The API still maps it to 503.
- Existing `TicketAnalyzer(settings, client=...)` and `EvidenceChecker(settings, client=...)` signatures keep working (a `client` becomes a single OpenAI provider). `TicketAnalyzer.brief()` keeps returning `TicketBrief`.
- Done for every task: `pytest`, `ruff check src tests` and `mypy src` clean. No commits or pushes unless the user asks (`tests/`, `*.toml`, `PAY*` are git-ignored; `.gitignore` is user-owned).

## Review Focus

1. A refusal from OpenAI must not call NVIDIA (Task 3).
2. NVIDIA replies that are fenced in ```json, wrapped in prose, empty, or invalid twice (Task 2).
3. Only an NVIDIA key set works alone; no keys in dev mode gives the canned brief; no keys outside dev mode gives a 503 naming both keys (Task 4).
4. When both providers fail the error lists each attempt by short reason, and no raw exception text or content leaks into it or the logs (Task 3).
5. When OpenAI succeeds NVIDIA is never called, and `llm.fallback_used` is false (Task 3).

---

## File structure

| File | Responsibility |
|---|---|
| `src/rca_agent/llm/__init__.py` (create) | Public exports |
| `src/rca_agent/llm/errors.py` (create) | `AnalysisError`, `ModelRefusal`, `AllProvidersFailed`, `ProviderError` |
| `src/rca_agent/llm/models.py` (create) | `Attempt`, `LLMInfo`, `LLMResult` |
| `src/rca_agent/llm/providers.py` (create) | `Provider` protocol, `OpenAIProvider`, `NvidiaProvider` |
| `src/rca_agent/llm/chain.py` (create) | `ProviderChain`, `build_chain`, `configured_provider_names` |
| `src/rca_agent/config.py` (modify) | Three NVIDIA settings |
| `src/rca_agent/models.py` (modify) | `TicketBriefResponse`; `EvidenceCheck.llm` |
| `src/rca_agent/agent/ticket_analyzer.py`, `agent/evidence.py` (modify) | Use the chain |
| `src/rca_agent/api/main.py` (modify) | `/health` providers, brief response, evidence `llm` |
| `src/rca_agent/ui/helpers.py`, `ui/app.py` (modify) | Provider captions and sidebar |
| `.env.example`, `README.md` (modify) | Settings and docs |

---

### Task 1: Settings, errors and info models

**Files:**
- Create: `src/rca_agent/llm/__init__.py`, `src/rca_agent/llm/errors.py`, `src/rca_agent/llm/models.py`
- Modify: `src/rca_agent/config.py`, `src/rca_agent/agent/ticket_analyzer.py` (replace the local `AnalysisError` class with `from rca_agent.llm.errors import AnalysisError`, keep it importable from there), `.env.example`
- Test: `tests/unit/test_llm_models.py`

**Interfaces:**
- Produces (`llm/errors.py`): `class AnalysisError(Exception)`; `class ModelRefusal(AnalysisError)`; `class AllProvidersFailed(AnalysisError)`; `class ProviderError(Exception)` with `__init__(self, reason: str)` and `.reason: str`.
- Produces (`llm/models.py`): `Attempt(provider: str, ok: bool, error: str | None = None)`; `LLMInfo(provider: str, fallback_used: bool, fallback_reason: str | None, attempts: list[Attempt])`; `@dataclass LLMResult[T](parsed: T, info: LLMInfo)`.
- Produces (`Settings`): `nvidia_api_key: SecretStr | None = None`, `nvidia_model: str = "meta/llama-3.3-70b-instruct"`, `nvidia_base_url: str = "https://integrate.api.nvidia.com/v1"`.

- [ ] **Step 1: Write failing tests** in `tests/unit/test_llm_models.py`: `test_nvidia_settings_defaults_and_blank_key_is_unset` (blank `NVIDIA_API_KEY` env gives `None`; defaults as above); `test_analysis_error_still_importable_from_ticket_analyzer` (`from rca_agent.agent.ticket_analyzer import AnalysisError` is the same class as `rca_agent.llm.errors.AnalysisError`); `test_refusal_and_all_failed_are_analysis_errors`; `test_llm_info_round_trips_json`.
- [ ] **Step 2:** Run `pytest tests/unit/test_llm_models.py -v`. Expected: FAIL (module missing).
- [ ] **Step 3:** Implement the files from the Interfaces block; add the three NVIDIA lines to `.env.example` as `NVIDIA_API_KEY=` (blank), `NVIDIA_MODEL=meta/llama-3.3-70b-instruct`, `NVIDIA_BASE_URL=https://integrate.api.nvidia.com/v1` under a short "fallback provider" comment.
- [ ] **Step 4:** Run the same command, then the full `pytest`. Expected: PASS, no regressions.

---

### Task 2: Providers

**Files:**
- Create: `src/rca_agent/llm/providers.py`
- Test: `tests/unit/test_llm_providers.py`

**Interfaces:**
- Consumes: `ProviderError`, `ModelRefusal` (Task 1).
- Produces:
  - `class Provider(Protocol)`: `name: str`; `async def parse(self, messages: list[dict[str, str]], schema: type[T]) -> T` where `T` is bound to `BaseModel`. `messages[0]` is the system message.
  - `class OpenAIProvider`: `__init__(self, *, model: str, api_key: str | None = None, client: AsyncOpenAI | None = None, timeout: float = 60.0)`, `name = "openai"`. Calls `client.chat.completions.parse(model=..., messages=..., response_format=schema, temperature=0.2)`. Refusal raises `ModelRefusal`; `parsed is None` raises `ProviderError("no usable output")`; SDK errors raise `ProviderError(reason)` via a shared `_reason(exc)` mapping: `APITimeoutError` "timeout", `APIConnectionError` "connection error", `RateLimitError` "rate limit", `AuthenticationError`/`PermissionDeniedError` "auth error", `InternalServerError` "server error", `BadRequestError` "bad request", other `APIError` "api error".
  - `class NvidiaProvider`: `__init__(self, *, model: str, api_key: str | None = None, base_url: str = <default>, client: AsyncOpenAI | None = None, timeout: float = 60.0)`, `name = "nvidia"`. Appends to the system message an instruction to reply with only a JSON object matching `json.dumps(schema.model_json_schema())`; calls `chat.completions.create(model=..., messages=..., temperature=0.2)`; extracts JSON (strip a ```json fence, else take first `{` to last `}`); validates with `schema.model_validate_json`; on invalid output makes ONE repair call (assistant reply + a user message naming the validation problem, no content echo beyond the schema error summary); empty content raises `ProviderError("no usable output")`; second invalid result raises `ProviderError("invalid JSON")`; SDK errors map through the same `_reason`.

- [ ] **Step 1: Write failing tests** using a fake client (`SimpleNamespace` with `chat.completions.parse/create` coroutines recording kwargs): OpenAI: `test_openai_provider_uses_structured_output` (kwargs `response_format is Schema`, model, `temperature`, messages unchanged); `test_openai_refusal_raises_model_refusal`; `test_openai_parsed_none_is_provider_error`; parametrised `test_openai_sdk_errors_map_to_short_reasons` for timeout, connection, rate limit (constructed with `httpx.Response(429, request=...)`), auth 401, server 500, bad request 400. NVIDIA: `test_nvidia_adds_schema_to_system_message`; `test_nvidia_parses_bare_json`; `test_nvidia_parses_fenced_json`; `test_nvidia_parses_json_inside_prose`; `test_nvidia_repairs_once_then_succeeds` (first reply invalid, second valid, 2 calls); `test_nvidia_invalid_twice_raises_invalid_json` (2 calls, reason `invalid JSON`); `test_nvidia_empty_reply_is_no_usable_output`; `test_nvidia_sdk_error_maps_reason`; `test_nvidia_client_points_at_nvidia_base_url` (provider built with `api_key="x"` and no client: `str(provider._client.base_url)` starts with `https://integrate.api.nvidia.com`).
- [ ] **Step 2:** Run `pytest tests/unit/test_llm_providers.py -v`. Expected: FAIL.
- [ ] **Step 3:** Implement `providers.py` as specified. Both classes build `AsyncOpenAI(api_key=..., timeout=timeout[, base_url=...])` when no client is injected.
- [ ] **Step 4:** Run the tests. Expected: PASS. Run full `pytest`, `ruff`, `mypy`.

---

### Task 3: Provider chain

**Files:**
- Create: `src/rca_agent/llm/chain.py`
- Modify: `src/rca_agent/llm/__init__.py` (export `ProviderChain`, `build_chain`, `configured_provider_names`, `LLMInfo`, `LLMResult`, `AnalysisError`)
- Test: `tests/unit/test_llm_chain.py`

**Interfaces:**
- Consumes: `Provider`, `OpenAIProvider`, `NvidiaProvider` (Task 2); `Attempt`, `LLMInfo`, `LLMResult`; errors; `Settings`.
- Produces:
  - `class ProviderChain`: `__init__(self, providers: Sequence[Provider])`; `names -> list[str]`; `configured -> bool`; `async parse(self, messages: list[dict[str, str]], schema: type[T]) -> LLMResult[T]`.
  - `def build_chain(settings: Settings, *, openai_client: AsyncOpenAI | None = None) -> ProviderChain`: the only place stating the order. OpenAI first (if `settings.openai_api_key` or `openai_client`), then NVIDIA (if `settings.nvidia_api_key`).
  - `def configured_provider_names(settings: Settings) -> list[str]`: names in order, without building clients.

Behaviour of `parse`: try providers in order. On success return `LLMResult(parsed, LLMInfo(provider=<answerer>, fallback_used=<any earlier provider failed>, fallback_reason="<first failed provider> failed (<reason>)" or None, attempts=<all attempts so far>))` and log INFO "answered by <provider>". On `ProviderError` record `Attempt(provider, ok=False, error=reason)` and log WARNING "<provider> failed (<reason>); switching to <next>" (or "no more providers"). `ModelRefusal` propagates immediately. After the last failure raise `AllProvidersFailed("All LLM providers failed: openai: rate limit; nvidia: timeout")`. An empty chain raises `AnalysisError("No LLM provider is configured. Set OPENAI_API_KEY or NVIDIA_API_KEY in .env.")`.

- [ ] **Step 1: Write failing tests** with small fake providers (`name`, `calls`, scripted result or `ProviderError`/`ModelRefusal`):
  - `test_primary_success_does_not_call_fallback`: `fallback_used is False`, `fallback_reason is None`, fallback `calls == 0`, one attempt.
  - `test_primary_failure_uses_fallback_and_says_so`: `provider == "nvidia"`, `fallback_used`, `fallback_reason == "openai failed (rate limit)"`, attempts `[openai not ok, nvidia ok]`.
  - `test_refusal_does_not_fall_back`: `ModelRefusal` propagates, fallback `calls == 0` (Review Focus 1).
  - `test_all_failed_lists_each_attempt_by_reason`: message contains `openai: rate limit; nvidia: timeout` and no other text (Review Focus 4).
  - `test_failures_log_warning_without_content` (`caplog`): WARNING mentions both provider names and the reason; log text contains none of a secret-looking marker passed in the messages.
  - `test_single_provider_chain_works_alone`; `test_empty_chain_raises_analysis_error_naming_both_keys`.
  - `test_build_chain_order_and_names`: both keys give `["openai", "nvidia"]`; only NVIDIA gives `["nvidia"]`; none gives `[]`; `configured_provider_names` agrees.
- [ ] **Step 2:** Run `pytest tests/unit/test_llm_chain.py -v`. Expected: FAIL.
- [ ] **Step 3:** Implement `chain.py` as specified, with a comment block at the top of `build_chain` describing the order.
- [ ] **Step 4:** Run the tests. Expected: PASS. Run full `pytest`, `ruff`, `mypy`.

---

### Task 4: Wire the analyzers to the chain

**Files:**
- Modify: `src/rca_agent/models.py`, `src/rca_agent/agent/ticket_analyzer.py`, `src/rca_agent/agent/evidence.py`
- Test: `tests/unit/test_llm_wiring.py`; existing tests must keep passing unchanged.

**Interfaces:**
- Consumes: `ProviderChain`, `build_chain`, `LLMInfo`, `LLMResult`, `AnalysisError`.
- Produces:
  - `models.py`: `class TicketBriefResponse(TicketBrief)` with `llm: LLMInfo | None = None`; `EvidenceCheck.llm: LLMInfo | None = None`.
  - `TicketAnalyzer.__init__(self, settings: Settings, client: AsyncOpenAI | None = None, chain: ProviderChain | None = None)`; `chain` defaults to `build_chain(settings, openai_client=client)`. New `async brief_with_info(self, ticket: Ticket) -> tuple[TicketBrief, LLMInfo]`; `brief()` returns `(await self.brief_with_info(ticket))[0]`. With an unconfigured chain in dev mode and a canned brief present it returns `LLMInfo(provider="canned", fallback_used=False, fallback_reason=None, attempts=[])`; otherwise it raises `AnalysisError("No LLM provider is configured. Set OPENAI_API_KEY or NVIDIA_API_KEY in .env.")`.
  - `EvidenceChecker.__init__(self, settings, client=None, chain=None)` likewise. The review call goes through `chain.parse`; `EvidenceCheck.llm` is the chain's `LLMInfo` when the review ran, else `None`. Not dev mode with an unconfigured chain still raises `AnalysisError` (message naming both keys). The OpenAI-specific `except APIError` and the private timeout argument move into `OpenAIProvider`.

- [ ] **Step 1: Write failing tests** in `tests/unit/test_llm_wiring.py` using scripted fake providers in a `ProviderChain`:
  - `test_brief_uses_fallback_when_openai_fails`: `brief_with_info` returns the NVIDIA answer, `info.fallback_used`, reason `openai failed (rate limit)`.
  - `test_only_nvidia_key_works_alone`: settings with only `nvidia_api_key` (no client injected) builds a chain named `["nvidia"]` (inspect `analyzer._chain.names`).
  - `test_no_keys_dev_mode_returns_canned_info` and `test_no_keys_not_dev_mode_raises_naming_both_keys` (Review Focus 3).
  - `test_evidence_check_reports_fallback_in_llm_field`: evidence review answered by the fallback gives `result.llm.provider == "nvidia"` and `fallback_used`; rules-only run gives `result.llm is None`.
  - `test_all_providers_failing_raises_analysis_error` for both analyzers.
- [ ] **Step 2:** Run the new file. Expected: FAIL.
- [ ] **Step 3:** Implement as specified. Keep prompts, rule checks, redaction, trimming and merge logic untouched.
- [ ] **Step 4:** Run the new file, then full `pytest` (all 124 earlier tests must still pass), `ruff`, `mypy`.

---

### Task 5: API visibility

**Files:**
- Modify: `src/rca_agent/api/main.py`, `README.md` (API and config tables, new "LLM fallback" section)
- Test: `tests/integration/test_llm_api.py`

**Interfaces:**
- Consumes: `configured_provider_names`, `TicketBriefResponse`, `TicketAnalyzer.brief_with_info`.
- Produces: `GET /health` adds `providers: list[str]` (in order) and `fallback_configured: bool`, keeping `openai_configured`. `POST /tickets/{key}/brief` returns `TicketBriefResponse` (all `TicketBrief` fields plus `llm`). `POST .../evidence/check` already returns `EvidenceCheck` with `llm`.

- [ ] **Step 1: Write failing tests** (dependency overrides as in `tests/integration/test_evidence_api.py`): `test_health_lists_providers_in_order` (settings override with both keys gives `["openai","nvidia"]`, `fallback_configured` true; one key gives a single name, false); `test_brief_response_includes_llm_info` (canned dev brief gives `llm.provider == "canned"` and all original fields present); `test_brief_reports_fallback` (analyzer with a failing-primary chain gives `llm.fallback_used` true and the reason string); `test_evidence_check_reports_fallback`; `test_all_providers_failed_returns_503_listing_attempts` (response text contains `openai: rate limit; nvidia: timeout`).
- [ ] **Step 2:** Run `pytest tests/integration/test_llm_api.py -v`. Expected: FAIL.
- [ ] **Step 3:** Implement the changes; `/health` uses `configured_provider_names(settings)`.
- [ ] **Step 4:** Run the tests, then the full suite.

---

### Task 6: UI visibility

**Files:**
- Modify: `src/rca_agent/ui/helpers.py`, `src/rca_agent/ui/app.py`, `README.md` (status, layout, limitations)
- Test: `tests/unit/test_ui_helpers.py` (append), `tests/unit/test_ui_evidence.py` (append)

**Interfaces:**
- Produces in `helpers.py`: `llm_caption(info: dict[str, Any] | None) -> tuple[str, str] | None` returning `("info", "Answered by OpenAI")`, `("info", "Answered by NVIDIA")`, `("info", "Using a canned sample answer (no AI key set)")`, or for a fallback `("warning", "OpenAI failed (rate limit): answered by the NVIDIA fallback")`; `None` for no info. Provider display names: `openai` "OpenAI", `nvidia` "NVIDIA".
- UI: show `llm_caption(brief.get("llm"))` under the brief and `llm_caption(result.get("llm"))` under the evidence result (`st.info` / `st.warning`); sidebar shows "AI providers: OpenAI, then NVIDIA fallback" from `health["providers"]` and the no-key warning only when that list is empty.

- [ ] **Step 1: Write failing tests:** `test_llm_caption_variants` (OpenAI, NVIDIA, canned, fallback with reason, `None`); `test_ui_shows_fallback_warning_under_brief` (AppTest with canned `/health` including `providers: ["openai","nvidia"]` and a brief response whose `llm` shows a fallback: a warning containing "NVIDIA fallback" appears); `test_ui_no_provider_warning_only_when_none_configured`.
- [ ] **Step 2:** Run both files. Expected: FAIL.
- [ ] **Step 3:** Implement. Existing UI tests' canned `/health` lacks `providers`, so read it with `.get("providers", [])` and fall back to `openai_configured` for the warning to stay backwards compatible.
- [ ] **Step 4:** Run the tests, the full suite, `ruff`, `mypy`.
- [ ] **Step 5: Verification note.** Make no real provider calls (no real keys are used by tests or smoke checks). Report that the NVIDIA path is unverified against the real service until the user adds their key to `.env`.

---

## Self-review

- **Spec coverage:** provider package and single order point (Tasks 2, 3), triggers and refusal rule (2, 3), NVIDIA JSON schema path with repair (2), settings and `.env.example` (1), logging (3), API `llm` fields and `/health` (5), UI captions and sidebar (6), dev-mode canned path (4), tests (every task). No gaps.
- **Type consistency:** `Provider.parse`, `ProviderChain.parse`, `LLMResult`, `LLMInfo`, `build_chain`, `configured_provider_names`, `TicketAnalyzer.brief_with_info`, `EvidenceCheck.llm` are named identically wherever used.
- **Proportion:** signatures, behaviours and test names only; bodies left to the executor.
