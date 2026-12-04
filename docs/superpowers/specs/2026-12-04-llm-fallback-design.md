# LLM provider fallback: OpenAI first, NVIDIA second (design)

Status: awaiting approval. Date: 2026-12-04. Size: small change (short design).

## Intent and why
The user now has an NVIDIA API key (OpenAI-compatible endpoint) and wants it used, through the
OpenAI SDK, as a fallback when OpenAI cannot answer. Above all it must be **easy to see that a
fallback exists and when it happened**: in the code structure, in the logs and in the UI.

## Goals
- Ordered provider chain: primary OpenAI, fallback NVIDIA. The order is written in ONE place.
- Used by both the ticket brief (Phase 1) and the evidence review (Phase 2), with no duplicated
  retry logic in either.
- Every answer says which provider produced it, and why a fallback happened.
- If only one key is set, that provider is used alone.

## Non-goals
- More than two providers, load balancing, cost tracking, streaming, caching.
- Changing prompts or the Phase 1/2 behaviour.

## Anti-goals
- A silent fallback (the user must be able to tell).
- Sending data to NVIDIA when no NVIDIA key is configured, or when OpenAI succeeded.
- Falling back on a model refusal (a refusal is an answer, not a failure).

## Constraints
- OpenAI SDK only (`AsyncOpenAI`, `base_url` for NVIDIA). Secrets only in `.env`.
- Secret masking and trimming stay in the callers, so they apply to every provider.
- The NVIDIA path cannot be tested against the real service without the user's key.

## Structure (the point of this change)
```
src/rca_agent/llm/
  providers.py   OpenAIProvider, NvidiaProvider: one class each, same method
                 `async parse(messages, schema) -> T`; raises ProviderError on any failure
  chain.py       ProviderChain: tries providers in order, records each attempt, returns
                 LLMResult(parsed, info); raises AllProvidersFailed. build_chain(settings) is the
                 only place that says "OpenAI first, NVIDIA second".
  models.py      LLMInfo(provider, fallback_used, fallback_reason, attempts), Attempt
```
Callers read as: `result = await self._chain.parse(messages, TicketBrief)`.

## Behaviour
- **Fallback triggers:** connection error, timeout, rate limit, 5xx, auth error, or no usable
  output (parsed None) from the earlier provider. Not triggered by a refusal.
- **OpenAI** keeps strict schema mode (`chat.completions.parse`). **NVIDIA** gets the JSON schema in
  the system prompt, the reply is parsed and validated with the same Pydantic model, with one
  repair retry if invalid (works on any chat model; schema mode support varies by NVIDIA model).
- All providers failed -> `AnalysisError` listing each attempt (API maps to 503, as today).
- **Settings:** `NVIDIA_API_KEY`, `NVIDIA_MODEL` (default `meta/llama-3.3-70b-instruct`),
  `NVIDIA_BASE_URL` (default `https://integrate.api.nvidia.com/v1`). Existing `OPENAI_*` unchanged.
- **Logging:** a WARNING line per failed attempt ("OpenAI failed (RateLimitError): switching to
  NVIDIA") and an INFO line naming the provider that answered. No secrets or ticket text logged.
- **API visibility:** `TicketBriefResponse(TicketBrief)` adds `llm: LLMInfo` (backwards compatible:
  existing fields unchanged); `EvidenceCheck` gains `llm: LLMInfo`. `/health` adds
  `providers: ["openai", "nvidia"]` in order.
- **UI visibility:** a caption under each answer: "Answered by OpenAI", or a warning "OpenAI failed
  (rate limit) - answered by the NVIDIA fallback". Sidebar lists configured providers in order and
  the no-key warning only shows when NO provider is configured.
- **Dev mode:** canned brief only when no provider is configured (unchanged).

## Approaches considered
- **A. Provider chain in its own package (chosen).** Fallback logic lives in one small, tested
  place; callers stay simple. More files than B.
- B. Try/except inside each analyzer. Less code now, but the fallback is hidden and duplicated in
  two places: the opposite of what was asked.
- C. A third-party router (LiteLLM). More features than needed and a new dependency.

## Tests
Fake providers: primary fails -> fallback answers; both fail -> `AnalysisError` with attempts;
refusal does not fall back; only-NVIDIA key works alone; NVIDIA invalid JSON -> one repair retry,
then failure; `LLMInfo` surfaced by both endpoints and `/health`; UI shows the fallback warning;
Phase 1 and Phase 2 tests keep passing. ruff and `mypy --strict` clean; README updated.

## Left to the builder
Exact exception mapping per SDK error type, wording of messages, and how the JSON is pulled out of
a model reply (fenced block or bare).
