# Ticket RCA Agent

Pick a Jira "To Do" ticket in a web UI. The agent reads the title, description and comments, then
tells you:

1. **The problem**, in very simple words
2. **The expected solution**
3. **Exactly which logs, traces and info are needed for root-cause analysis (RCA)**, with
   step-by-step instructions for collecting each one

Once you provide the evidence, a later phase will find the root cause using read-only access to
Bitbucket.

> **Safety:** Jira and Bitbucket access is read-only. No write scopes, no production access.
> Secrets live only in `.env` (git-ignored).

---

## Current status

| Phase | What it does | Status |
|---|---|---|
| **1. Ticket understanding** | List To Do tickets, read a ticket, produce a simple brief and an evidence checklist | **Built and tested** |
| **2. Evidence collection** | Paste/upload logs and traces per checklist item, check they are complete, ask follow-ups | **Built and tested** |
| 3. RCA | Map stack traces to files/commits in Bitbucket, correlate with logs, output root cause, confidence and fix | Not started |

### What works today (Phase 1)

- Lists To Do tickets from Jira Cloud, with optional filters: project, issue type (for example
  `Bug`), only tickets assigned to you, and a specific board.
- Loads a ticket's title, description and comments. Jira's rich-text format (ADF) is converted to
  plain text.
- Returns a structured **TicketBrief**: problem, expected solution, known facts, unknowns, and an
  evidence checklist where each item has a reason and numbered steps.
- Never invents facts: anything not in the ticket is listed under "unknowns".
- Long descriptions and comments are trimmed (head and tail kept) before going to the model, because
  `gpt-4o-mini` has a limited context window.
- **Dev mode** needs no tokens: it reads `data/sample_tickets/` and, without an OpenAI key, returns
  a canned brief for the sample ticket `PAY-101`.
- Backend (FastAPI) and UI (Streamlit).

### AI providers and fallback

- **OpenAI** is the primary model. **NVIDIA** (through the same OpenAI SDK) is an automatic
  fallback when OpenAI fails. Either key works alone. See "LLM fallback" below.
- Every brief and evidence review says which provider answered. A fallback shows as a warning in
  the UI and in the `llm` field of the API response.

### What works today (Phase 2)

- Under the checklist, paste text and/or upload **several files** for each item (`.log`, `.txt`,
  `.json`, `.csv`, up to 1 MB of text per item) and **screenshots** (`.png`, `.jpg`, `.jpeg`, up to
  5 MB each, 5 per check), or mark an item "I can't get this". Optionally give the incident time
  window (UTC) and an example failing request/trace id.
- Each file is rule-checked on its own and named in the result (for example `trace-2.json: ...`);
  the item is only OK if every file is. The example id only has to appear in one of them. A short
  pasted remark such as "see attached" next to uploaded files counts as a note, not as evidence.
- **Screenshots** are first read into text by a vision model (OpenAI, or the NVIDIA fallback if
  `NVIDIA_VISION_MODEL` is set), then that text is masked and reviewed like any other evidence. The
  time-window and example-id rules do not apply to images, the result says the text may be
  imperfect, and an unreadable image is never "OK". An image itself cannot be masked: crop out
  secrets and personal data first.
- Rule checks recognise CloudWatch Logs Insights exports (JSON, CSV), Langfuse trace JSON and plain
  timestamped logs, and check: not empty, timestamps present and inside the window, the example id
  appears, an error line or `ERROR` observation exists, the JSON is not cut off.
- One AI call (OpenAI, or the NVIDIA fallback) judges relevance and gaps and writes follow-up questions. It can only make a
  verdict stricter than the rules, never more lenient.
- Result per item: ok / needs more / missing / skipped, plus follow-up questions and a
  `ready_for_rca` flag. Secrets (keys, tokens, passwords, emails) are masked before anything is
  sent to OpenAI. Evidence lives only in the browser session; nothing is saved.
- Without an OpenAI key in dev mode, only the rule checks run and the UI says so.
- **One good item is enough.** `ready_for_rca` is true when at least one item is OK. Items that are
  missing, incomplete or skipped are listed in `proceed_warnings` so you know what you go on without.

### What works today (Phase 2, trace mode)

Open the **Langfuse traces + context** tab next to **Checklist evidence** (no ticket brief needed;
what you typed in one tab stays when you use the other).

- Upload up to 5 Langfuse trace exports (`.json`, one is enough) and describe the problem in the
  context box.
- Rules turn each trace into a compact timeline: the question, the outcome, the decisions the
  pipeline recorded in `trace.metadata`, the slowest steps, repeated or non-default-level steps, and
  the step tree. Stage names come from the trace itself; none are hard-coded.
- The AI names up to 3 **suspect stages**, ranked, each with the step ids it relies on, quoted
  evidence, and what to open in Langfuse next. It cannot cite a step that is not in the traces
  (invented ids are dropped), a suspect with no backing is capped at low confidence, and "ready for
  Phase 3" needs at least one backed medium or high suspect.
- A trace that ends in an interrupt is treated as a normal pause, not a failure.
- **Confirm the culprit:** a chat lets you correct the AI or add what you saw in Langfuse; suspects
  update after each answer. **Confirm culprit** stores the chosen stage, step ids, session ids and
  your own messages as the starting point for Phase 3 (kept in the browser session only).
- Secrets in the traces, your context and the chat are masked before anything goes to an AI.
- Phase 3 (not built) will compare the repository code with the ticket and the confirmed stage.

### Verified

- 289 automated tests pass (Jira calls mocked with `respx`, the AI providers replaced by fakes).
- The NVIDIA fallback is tested with fakes only. It has not been run against the real NVIDIA
  service yet: add `NVIDIA_API_KEY` to `.env` to try it.
- `ruff` and `mypy --strict` are clean.
- The API and the Streamlit app were run locally in dev mode, and the Analyze flow was exercised
  with Streamlit's `AppTest`.

### Not verified yet

- **Real Jira:** the ticket list (project, status, board and `currentUser()` filters) was checked
  against the AI project; fetching a ticket's comments is only tested with mocks.
- **Real OpenAI:** brief quality and evidence review quality on real data with `gpt-4o-mini` have
  not been checked.
- **Real exports:** the CloudWatch and Langfuse parsers are tested on hand-written samples in the
  expected formats, not on your real exports. Real files may need parser tweaks.
- **Trace mode with a real model:** the timeline builder was checked on one real Langfuse export
  (structure and rule facts), but the AI analysis and chat were only tested with fake models. The
  prompts may need tuning after the first real run.
- The UI has not been checked visually in a browser.

### Known limitations

- Jira Cloud only (REST API v3). Jira Server / Data Center is not supported.
- The ticket list shows up to 50 tickets (no pagination); a ticket shows up to 100 comments.
- Every click on **Analyze ticket** calls OpenAI again (no caching).
- The API has no authentication. Run it locally only.
- Evidence is kept in the browser session only; reloading the page clears it.
- Time windows are UTC. Evidence is limited to 10 items; text is 1 MB per item and images are 5 MB
  each (5 per check).
- Unverified: NVIDIA's hosted vision endpoints may reject large inline images (reportedly about
  180 KB). If screenshots fail on the NVIDIA fallback, try a smaller screenshot.
- NVIDIA's default model is text-only: with only an NVIDIA key, screenshots are reported as
  "could not be read" unless `NVIDIA_VISION_MODEL` is set.
- Trace mode: the exports seen so far have no per-step input or output, so the analysis can say
  which step to open in Langfuse but not what it received. The chat keeps the last 20 turns. An
  analysis cites a step only if its id is in the digest, but the chat endpoint trusts the digest the
  caller sends back (the API has no authentication; run it locally).
- Bitbucket settings are read from `.env` but not used until Phase 3.

---

## Quick start (dev mode, no tokens)

Requires Python 3.11+.

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pip install -e .
copy .env.example .env
```

The app reads `.env`, not `.env.example`. For dev mode set `DEV_MODE=true` in `.env`.

Start the API and the UI in two terminals:

```powershell
.\.venv\Scripts\python.exe -m uvicorn rca_agent.api.main:app --reload
```

```powershell
.\.venv\Scripts\python.exe -m streamlit run src/rca_agent/ui/app.py
```

Open http://localhost:8501, pick `PAY-101`, and click **Analyze ticket**. With an empty
`OPENAI_API_KEY` you get the canned brief; add a key to get real briefs from the model.

## Using real Jira

In `.env` set `DEV_MODE=false` and fill in `JIRA_BASE_URL`, `JIRA_EMAIL`, `JIRA_API_TOKEN` and
`JIRA_PROJECTS`. Use the email of the account that owns the API token. Give tokens an expiry date.
Without `OPENAI_API_KEY`, only the ticket list and ticket details work; the brief returns a 503
asking for the key.

## Configuration

All settings come from `.env` (or environment variables). Blank values count as unset.

| Variable | Default | Purpose |
|---|---|---|
| `DEV_MODE` | `true` | `true`: sample tickets, no Jira. `false`: Jira Cloud |
| `OPENAI_API_KEY` | unset | Required for real briefs |
| `OPENAI_MODEL` | `gpt-4o-mini` | Model for briefs (and later, RCA) |
| `NVIDIA_API_KEY` | unset | Optional. Enables the NVIDIA fallback (see "LLM fallback") |
| `NVIDIA_MODEL` | `meta/llama-3.3-70b-instruct` | Model used when NVIDIA answers |
| `NVIDIA_VISION_MODEL` | unset | Optional vision model so NVIDIA can read screenshots (text-only otherwise) |
| `NVIDIA_BASE_URL` | `https://integrate.api.nvidia.com/v1` | NVIDIA's OpenAI-compatible endpoint |
| `JIRA_BASE_URL` | | e.g. `https://yourcompany.atlassian.net` |
| `JIRA_EMAIL` / `JIRA_API_TOKEN` | | Atlassian account email and API token |
| `JIRA_PROJECTS` | | Comma-separated project keys, e.g. `AI` |
| `JIRA_TODO_STATUSES` | `To Do` | Comma-separated statuses to list |
| `JIRA_ISSUE_TYPES` | any | e.g. `Bug` adds `issuetype in ("Bug")` |
| `JIRA_ONLY_MY_TICKETS` | `false` | `true` adds `assignee = currentUser()` (the token owner) |
| `JIRA_BOARD_ID` | unset | List issues through this board (`/rest/agile/1.0/board/<id>/issue`) |
| `BITBUCKET_WORKSPACE` | | Workspace ID, e.g. `aggdata` (Phase 3) |
| `BITBUCKET_EMAIL` / `BITBUCKET_API_TOKEN` | | Atlassian email + scoped token (Phase 3) |
| `PROJECT_REPO_MAP` | `{}` | JSON: Jira project to repo slugs, e.g. `{"AI": ["ai-supervisor"]}` (Phase 3) |
| `MAX_DESCRIPTION_CHARS`, `MAX_COMMENT_CHARS`, `MAX_COMMENTS` | 6000 / 1500 / 20 | Limits on what is sent to the model |
| `MAX_EVIDENCE_CHARS`, `MAX_EVIDENCE_TOTAL_CHARS` | 8000 / 24000 | Per-item and total evidence sent to the model (Phase 2) |
| `MAX_TRACE_CHARS`, `MAX_TRACE_STEPS` | 30000 / 150 | Size of the trace digest sent to the model, and the most steps shown per trace (trace mode) |

`RCA_API_URL` (default `http://localhost:8000`) is read by the Streamlit UI from the process
environment, not from `.env`.

Bitbucket token scopes (Phase 3): `read:user`, `read:workspace`, `read:repository`,
`read:pullrequest`. Bitbucket REST uses the Atlassian email plus a scoped API token; `git clone`
uses a Bitbucket username plus token.

## API

| Method and path | Description |
|---|---|
| `GET /health` | Mode, `providers` (the AI providers in the order they are tried), `fallback_configured`, and `openai_configured` |
| `GET /tickets` | To Do tickets (key, title, status, project) |
| `GET /tickets/{key}` | One ticket with description and comments |
| `POST /tickets/{key}/brief` | The TicketBrief (problem, expected solution, facts, unknowns, evidence checklist) plus `llm` (who answered) |
| `POST /tickets/{key}/evidence/check` | Checks pasted evidence per checklist item: verdicts, follow-up questions, `ready_for_rca` (true when at least one item is OK), `proceed_warnings`, and `llm` (who reviewed it; `null` if only the rules ran) |
| `POST /tickets/{key}/trace-analysis` | Trace mode: reads uploaded Langfuse traces plus context and returns ranked suspect stages, what to check next, `ready_for_phase3`, a masked `digest`, and `llm` |
| `POST /tickets/{key}/trace-chat` | One turn of the confirm-the-culprit chat. The caller sends back the `digest`, suspects and history (nothing is stored on the server) and gets a reply, updated suspects and open questions |

Interactive docs are at http://localhost:8000/docs.

## LLM fallback

Every AI call goes through one chain, `src/rca_agent/llm/`. The order is written in one place, the
function `build_chain` in `llm/chain.py`:

1. **OpenAI** (`OPENAI_API_KEY`): primary, uses strict Structured Outputs.
2. **NVIDIA** (`NVIDIA_API_KEY`): fallback, through the same OpenAI SDK pointed at NVIDIA's
   endpoint. NVIDIA gets the JSON schema in the prompt and its reply is validated; one invalid
   reply gets one repair retry.

A provider that is not configured is skipped, so either key works on its own. The fallback happens
when OpenAI fails (timeout, connection error, rate limit, auth or server error, no usable output).
It does **not** happen when the model refuses: a refusal is an answer, so it is shown as is.

You can always see what happened. `/brief` and `/evidence/check` return `llm`:
`{provider, fallback_used, fallback_reason, attempts}`. The UI shows "Answered by OpenAI" or a
warning such as "OpenAI failed (rate limit): answered by the NVIDIA fallback". The server log has
one WARNING line per failed attempt (the reason only, never ticket or evidence content). If every
provider fails, the API returns 503 listing each attempt, for example
`openai: rate limit; nvidia: timeout`.

Note: with a fallback configured, ticket and evidence text can be sent to NVIDIA when OpenAI
fails. Evidence is scanned and secrets in it are masked before either call; the ticket's own
description and comments are trimmed but **not** redacted, so do not put secrets in Jira text.
Each call waits at most 30 s with no automatic retries, so a slow OpenAI switches to NVIDIA
quickly. NVIDIA refusals are not detected as refusals: a reply that is not valid JSON counts as a
failed attempt.

## Development

```powershell
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe -m ruff check src tests
.\.venv\Scripts\python.exe -m mypy src
```

Prompts live in one file, `src/rca_agent/agent/prompts.py`, and are covered by tests with mocked
model responses.

## Project layout

```
.env.example                 template for .env (no secrets)
pyproject.toml               tooling config (pytest, ruff, mypy)
requirements.txt / requirements-dev.txt
data/sample_tickets/         PAY-101.json and its canned brief (PAY-101.brief.json)
src/rca_agent/
  config.py                  settings (pydantic-settings + .env)
  models.py                  Ticket, TicketBrief, evidence request/result models, RCAResult
  textutil.py                trim long text to fit the context window
  integrations/jira.py       read-only Jira client, ADF to text, dev-mode sample source
  agent/prompts.py           all prompts
  llm/chain.py               the provider order (OpenAI, then NVIDIA) and the fallback logic
  llm/providers.py           OpenAIProvider and NvidiaProvider (both via the OpenAI SDK)
  llm/models.py, errors.py   LLMInfo (who answered) and the error types
  agent/ticket_analyzer.py   Phase 1: ticket to TicketBrief through the chain
  agent/evidence.py          Phase 2: rules + model review (through the chain) of the evidence
  agent/evidence_parsing.py  recognise CloudWatch / Langfuse / plain logs, extract facts
  agent/evidence_rules.py    rule checks per evidence item
  agent/trace_timeline.py    Langfuse trace export to a compact timeline and rule facts
  agent/trace_analysis.py    trace mode: suspect stages and the confirmation chat (through the chain)
  agent/redaction.py         mask secrets before sending to the model
  api/main.py                FastAPI app
  ui/app.py                  Streamlit app
  ui/helpers.py              upload decoding (text and images), time-window parsing, "who answered" caption
tests/unit, tests/integration, tests/fixtures (sample evidence)
.claude/launch.json          dev-server configs (api, ui) for the Claude desktop app
```

`RCAResult` is already defined in `models.py` so the API surface stays stable. The Phase 3 modules
(`rca.py`, `integrations/bitbucket.py`) do not exist yet.

## Roadmap

1. **Phase 2 (done):** per-item evidence input (paste/upload), completeness checks, follow-ups.
   Possible later addition: a "Fetch for me" button that pulls logs from CloudWatch and traces from
   Langfuse (read-only) into the same boxes.
2. **Phase 3:** Bitbucket read-only client, map stack traces to files and commits (branch and PR
   names often contain the Jira key, for example `fix/AI-2745-...`), produce root cause,
   confidence and a suggested fix. If quality is weak on `gpt-4o-mini`, use a stronger model for
   this step only via `OPENAI_MODEL`.

Logs live in CloudWatch and traces in Langfuse. Open question: whether to use one shared token or
a dedicated service account.

## Troubleshooting

- **`.env` changes do nothing:** the app reads `.env`, not `.env.example`.
- **Ticket list is empty or the wrong tickets:** check `JIRA_PROJECTS`, `JIRA_TODO_STATUSES`,
  `JIRA_ISSUE_TYPES` and `JIRA_ONLY_MY_TICKETS`. The assignee filter uses the owner of the API token.
- **Brief returns 503:** no AI key is set (`OPENAI_API_KEY` or `NVIDIA_API_KEY`), or every
  provider failed (the message lists each reason). The `PAY-101` dev-mode sample works without keys.
- **Not sure whether the fallback is used:** `GET /health` shows `providers`; each answer's `llm`
  field says who answered.
- **Python files or `python.exe` disappear from the project folder:** this happened once during
  development and is likely endpoint-security software removing them. Ask IT to allow the folder.
