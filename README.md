# Ticket RCA Agent

Pick a Jira "To Do" ticket in a web UI. The agent reads the title, description and comments, then
tells you:

1. **The problem**, in very simple words
2. **The expected solution**
3. **Exactly which logs, traces and info are needed for root-cause analysis (RCA)**, with
   step-by-step instructions for collecting each one

Once you provide the evidence (Langfuse traces), the agent reads the mapped Bitbucket
repositories, read-only, and writes a root cause analysis (RCA) with the code it relies on.

> **Safety:** Jira and Bitbucket access is read-only. No write scopes, no production access.
> Secrets live only in `.env` (git-ignored).

---

## Current status

| Phase | What it does | Status |
|---|---|---|
| **1. Ticket understanding** | List To Do tickets, read a ticket, produce a simple brief and an evidence checklist | **Built and tested** |
| **2. Evidence collection** | Paste/upload logs and traces per checklist item, check they are complete, ask follow-ups | **Built and tested** |
| **3. RCA from the code** | After the culprit is confirmed in trace mode, read the mapped repositories (read-only), cite code and commits, output root cause, confidence and a suggested fix | **Built and tested** (fakes only, see "Not verified yet") |

### What works today (Phase 1)

- Lists To Do tickets from Jira Cloud, with optional filters: project, issue type (for example
  `Bug`), only tickets assigned to you, and a specific board.
- A second list, **In Progress, mine**, shows the tickets assigned to you (the token owner) in
  the statuses of `JIRA_IN_PROGRESS_STATUSES`. Pick from either list; both go through the same
  brief, evidence and RCA steps. In dev mode `AI-102` is the sample In Progress ticket.
- The page shows where you are (pick ticket, add evidence, confirm culprit, generate RCA) with a
  hint for the next step, a search box for the ticket lists, status badges, a summary row on the
  report, and short pop-up messages when a step finishes.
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

### What works today (Phase 3: RCA from the code)

The same steps work from both tabs. In **Checklist evidence**, after **Check evidence**, step 6
(**Find culprit from evidence**) has the AI read the text of your evidence (pasted text and text
files; screenshots are not used) and name suspect stages, then the same chat and **Confirm
culprit** as in trace mode. In either tab, after **Confirm culprit** the page shows the repositories that will be read, a hints
box (optional: a file or function name), a consent tick-box and **Generate RCA**.

- **Consent first.** The tick-box names the repositories and every AI provider that may receive code
  excerpts (OpenAI, and NVIDIA if OpenAI fails). Without it the API answers 400 and no code is
  fetched or sent.
- **Where the code comes from:** Bitbucket Cloud (read-only, GET requests only) when
  `BITBUCKET_WORKSPACE` and `BITBUCKET_API_TOKEN` are set; otherwise, in dev mode only, the sample
  repository in `data/sample_repos/` (ticket `AI-101`). The repositories come from `PROJECT_REPO_MAP`.
  No clone, no writes to Bitbucket or Jira, no patches.
- **How it works:** rules pick candidate files from the culprit stage, the cited step names, the
  trace facts and your hints. The AI may then ask for up to 2 rounds of more files, commit history
  or file names, and writes the final answer. At most 3 calls to the AI chain in all (each call may
  try OpenAI first and NVIDIA after it). A repository that cannot be read is skipped with a warning
  as long as another one can.
- **Nothing is taken on trust.** A code citation is kept only if the file was really read, the lines
  are inside what the AI was shown, and the quote is in those lines. Commit ids must be among the
  commits read. Trace evidence must be quoted from the trace, ticket or context. Confidence is capped:
  no valid code citation means low; code but no grounded trace fact means at most medium. Anything
  dropped or lowered is listed in the report's warnings, and if no code citation survives the root
  cause is labelled "Not proven". Facts from the trace must be quoted from the trace, ticket,
  your context or hints (not from the AI's own earlier summary).
- **Output:** summary, root cause with confidence, up to 3 hypotheses (each with trace evidence,
  code lines and commits), suggested fix, what is not proven, what to check next, the files and
  versions read, related pull requests, and a Markdown copy to paste into Jira. If no code can be
  tied to the culprit, the report says "Not determined" and asks for hints instead of guessing.
- Secrets in code, trace, ticket and hints are masked before anything goes to an AI (private keys
  in code are masked line by line). Files named like secrets (`.env*`, key files, and config files
  whose name contains secret, credential, password, token or service-account) are never requested.
  Masking is pattern-based, so do not rely on it for secrets without a recognisable shape. Very
  long lines (minified code) are cut when shown. AI text is shown with images and HTML disabled.

### Code-grounded brief and the working branch

By default "Analyze ticket" writes the brief from the Jira text alone, so the problem, expected
solution and evidence checklist are the AI's reading of the ticket. With **Use the code to write the
brief** ticked (sidebar, shown when a code source is configured) the brief is written from the real
code of your working branch instead.

- **Pick the branch in the sidebar.** The list shows the branches of the ticket's repositories
  (newest first). Type to filter, or type a full branch name such as
  `backup/prod/from-2026-11-18`. It starts on `CODE_BRANCH` from `.env`. For the chosen branch the
  sidebar shows which repository has it (and its commit) and which does not.
- **No silent fallback.** A repository without that branch is skipped with a warning. If none has
  it, the brief stops with an error. Blank means each repository's default branch (the behaviour
  before branches existed). `REPO_BRANCH_MAP` sets a different branch for one repository.
- **Pinned to a commit.** The branch is resolved to its latest commit once, and every file list and
  file read uses that commit, so a push while the brief is being written cannot change what the AI
  saw. The banner shows `repo@branch@commit` and the files read.
- **Same consent as the RCA.** Code excerpts go to an AI provider only after you tick the box for
  that ticket. Secrets are masked first. Hints (a file, function or log message) are optional.
- **How it works.** Rules pick candidate files from the ticket's own words (identifiers, file
  names, backticked names, title, error text) and your hints. The AI may ask for up to
  `RCA_MAX_ROUNDS` rounds of more files, then writes the brief: the problem and expected solution
  explained by what the code does, "What the code does" statements with citations, and an evidence
  checklist whose items carry the exact log message, step name or id to search for, taken from the
  code, with where the code produces it.
- **Nothing is taken on trust.** A statement about the code is kept only if its citation passes the
  RCA's checks (the file was read, the lines were shown to the AI, the quote is in those lines). A
  search term must appear in the code that was read. If no statement about the code survives, the
  problem and expected solution are prefixed "Not checked against the code". If no code matches the
  ticket the API answers 422 and asks for hints instead of guessing.
- **Cached.** A finished code brief is remembered per ticket text, hints and branch commit, so
  clicking again costs nothing; **Refresh from Jira** forgets it. A ticket-only brief (box
  unticked) still works and shows a "Not checked against the code" banner.
- The RCA reads the same branch (the sidebar choice is sent with the RCA request too).

### Term check (a separate page)

A feature of its own, apart from the ticket flow: the **Term check** page (in the Streamlit
sidebar, below "app") tells you whether a word or phrase appears in a report file of an
OpenSearch index (`finance_reports_lucene_v3` by default). Type a file name (`70241.pdf`, or the
first part, `70241`) and one term per line. For each term it shows found or not found, the chunk
numbers and short snippets with the matched words in bold.

- **It reads only.** A read-only OpenSearch user, basic auth, one `_search` request type with fixed
  query templates. The file name and terms are JSON values, never query syntax.
- **No AI and no tickets.** Plain code. It ignores `DEV_MODE` and caches nothing. Without the
  OPENSEARCH settings the page says it is off.
- **How a term is searched:** the exact phrase first (the same query as the Dev Tools one: a `term`
  on `file_name.keyword`, a `match_phrase` on `content`, highlights, sorted by chunk number); then
  other spellings (case, plural, hyphen or space); then the whole file's chunks joined in order,
  which also finds a phrase split across two chunks. "File not in the index" and "term not found"
  are different answers. If a prefix matches several files you are asked for the exact name. A file
  longer than `OPENSEARCH_MAX_CHUNKS` says so instead of claiming "not found".
- **Check the connection:** `python scripts/check_opensearch.py` tests the address, login and
  mapping. `python scripts/check_opensearch.py 70241.pdf "senior notes"` also runs a real check.

### Verified

- 689 automated tests pass (Jira and Bitbucket calls mocked with `respx`, the AI providers
  replaced by fakes).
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
- **Phase 3 against real services:** nothing has run against a real Bitbucket workspace or a real
  model yet. Bitbucket pagination, path handling and permission errors are tested with mocked
  responses only. The RCA prompts are untuned on real data, and the NVIDIA path is tested with fakes.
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
- RCA: it reads the repository's default branch, which may differ from the version that ran when
  the trace was recorded (the report says which version it read). Only text source files are read
  (up to 200 KB each); very large repositories are listed up to 3000 files, and the report warns
  when the list was cut. From checklist evidence the culprit is named from log text, so it has no step ids and rests on
quoted evidence only. The sample repository is the only
  code available in dev mode.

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
| `JIRA_IN_PROGRESS_STATUSES` | `In Progress` | Statuses for the "In Progress, mine" list (always `assignee = currentUser()`; project, issue type and board filters still apply) |
| `OPENSEARCH_URL` | | Term check: OpenSearch address, e.g. `https://host:9200` |
| `OPENSEARCH_USER`, `OPENSEARCH_PASSWORD` | | A read-only user that may only search the index |
| `OPENSEARCH_INDEX` | `finance_reports_lucene_v3` | The index to search |
| `OPENSEARCH_VERIFY_CERTS` / `OPENSEARCH_CA_CERTS` | `true` / | Keep certificate checking on; set the CA file for a private certificate |
| `OPENSEARCH_TIMEOUT_SECONDS` | `15` | Per request |
| `OPENSEARCH_CHUNK_FIELD` | `chunk_index` | The sortable chunk number field |
| `OPENSEARCH_MAX_SNIPPETS` | `5` | Snippets shown per term |
| `OPENSEARCH_MAX_CHUNKS` | `5000` | Chunks read when a file is joined together |
| `TICKET_CACHE_SECONDS` | `300` | How long Jira answers (ticket lists, a ticket with its comments) are remembered by the API, so one click is not many Jira calls. `0` turns it off. Dev mode reads local files and never caches. The sidebar button **Refresh from Jira** clears it |
| `JIRA_ISSUE_TYPES` | any | e.g. `Bug` adds `issuetype in ("Bug")` |
| `JIRA_ONLY_MY_TICKETS` | `false` | `true` adds `assignee = currentUser()` (the token owner) |
| `JIRA_BOARD_ID` | unset | List issues through this board (`/rest/agile/1.0/board/<id>/issue`) |
| `BITBUCKET_WORKSPACE` | | Workspace ID, e.g. `aggdata` (RCA) |
| `BITBUCKET_EMAIL` / `BITBUCKET_API_TOKEN` | | Atlassian email + scoped token (RCA) |
| `PROJECT_REPO_MAP` | `{}` | JSON: Jira project to repo slugs, e.g. `{"AI": ["ai-supervisor"]}` (RCA) |
| `CODE_BRANCH` | blank | The working branch (or commit) the brief and RCA read, e.g. `backup/prod/from-2026-11-18`. Blank = each repository's default branch. The sidebar picker can change it |
| `REPO_BRANCH_MAP` | `{}` | JSON: repo slug to branch, for a repository whose branch differs from `CODE_BRANCH` |
| `MAX_CODE_CHARS`, `MAX_CODE_TOTAL_CHARS` | 24000 / 40000 | Code sent in the first AI call, and in total over all rounds (RCA) |
| `MAX_CODE_FILE_BYTES`, `MAX_CODE_LISTING` | 200000 / 3000 | Largest file read, and most files listed per repository (RCA) |
| `RCA_MAX_ROUNDS` | 2 | Rounds in which the AI may ask for more code, before the final answer (RCA) |
| `BITBUCKET_TIMEOUT_SECONDS` | 15 | Per-request timeout for Bitbucket (RCA) |
| `MAX_DESCRIPTION_CHARS`, `MAX_COMMENT_CHARS`, `MAX_COMMENTS` | 6000 / 1500 / 20 | Limits on what is sent to the model |
| `MAX_EVIDENCE_CHARS`, `MAX_EVIDENCE_TOTAL_CHARS` | 8000 / 24000 | Per-item and total evidence sent to the model (Phase 2) |
| `MAX_TRACE_CHARS`, `MAX_TRACE_STEPS` | 30000 / 150 | Size of the trace digest sent to the model, and the most steps shown per trace (trace mode) |

`RCA_API_URL` (default `http://localhost:8000`) is read by the Streamlit UI from the process
environment, not from `.env`.

Bitbucket token scopes (RCA): `read:user`, `read:workspace`, `read:repository`,
`read:pullrequest`. Bitbucket REST uses the Atlassian email plus a scoped API token; `git clone`
uses a Bitbucket username plus token.

## API

| Method and path | Description |
|---|---|
| `GET /health` | Mode, `providers` (the AI providers in the order they are tried), `fallback_configured`, `openai_configured`, and `code_source` (`bitbucket`, `sample` or `null`) |
| `GET /tickets` | To Do tickets (key, title, status, project) |
| `GET /tickets/in-progress` | The caller's In Progress tickets, same shape |
| `GET /term-check/status` | Whether the term check is configured, and the index name |
| `POST /term-check` | Body `{file_name, terms}`. Per term: found, chunk numbers, snippets, how it was found. 503 when not configured, 502 for a rejected login, unreachable host, timeout or server error |
| `POST /cache/clear` | Forget remembered Jira answers and code briefs (`{"cleared": true}`; `false` when no Jira answers are cached, as in dev mode) |
| `GET /tickets/{key}` | One ticket with description and comments |
| `POST /tickets/{key}/brief` | The TicketBrief (problem, expected solution, facts, unknowns, evidence checklist) plus `llm` (who answered) and `mode` (`ticket_only`). With a body `{use_code, allow_code_to_ai, branch, hints}` and `use_code` true it is written from the branch's code and also returns `refs`, `files_read`, `code_facts`, `evidence_refs` and `warnings`. 400 without consent, 422 when no repository is mapped or no code matches, 502 when Bitbucket refuses or the branch is missing, 503 when no AI provider answers |
| `GET /tickets/{key}/code-branches` | The branch picker: branches per mapped repository (`?q=` filters, newest first, 50 per repository), `default_branch` from `CODE_BRANCH`, and with `?branch=` which repositories have it and at which commit |
| `POST /tickets/{key}/evidence/check` | Checks pasted evidence per checklist item: verdicts, follow-up questions, `ready_for_rca` (true when at least one item is OK), `proceed_warnings`, and `llm` (who reviewed it; `null` if only the rules ran) |
| `POST /tickets/{key}/trace-analysis` | Trace mode: reads uploaded Langfuse traces plus context and returns ranked suspect stages, what to check next, `ready_for_phase3`, a masked `digest`, and `llm` |
| `POST /tickets/{key}/evidence/culprit` | Checklist mode: reads the evidence text (not screenshots) plus context and returns ranked suspect stages in the same shape as `trace-analysis` (`digest`, `suspects`, `ready_for_phase3`, `llm`) |
| `POST /tickets/{key}/trace-chat` | One turn of the confirm-the-culprit chat (`source` is `traces` or `evidence`). The caller sends back the `digest`, suspects and history (nothing is stored on the server) and gets a reply, updated suspects and open questions |

| `GET /tickets/{key}/code-repos` | RCA: the code source, the repositories mapped to the ticket's project, and the AI providers that may receive code |
| `POST /tickets/{key}/rca` | RCA: takes the confirmed culprit, the trace `digest`, summary, context, optional `hints` and `allow_code_to_ai`; returns the RCAReport (JSON and Markdown). 400 without consent, 422 when no repository is mapped, 502 when Bitbucket refuses, 503 when no AI provider answers |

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

RCA sends code excerpts (masked) to the same chain, and only after the engineer ticks the consent
box, which names OpenAI and NVIDIA. To keep code away from NVIDIA, leave `NVIDIA_API_KEY` unset.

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
data/sample_tickets/         PAY-101.json and its canned brief (PAY-101.brief.json), AI-101.json
data/sample_repos/           repos.json and the sample repository ai-supervisor (dev-mode RCA)
src/rca_agent/
  config.py                  settings (pydantic-settings + .env)
  models.py                  Ticket, TicketBrief, evidence, trace and RCA request/report models
  textutil.py                trim long text to fit the context window
  integrations/jira.py       read-only Jira client, ADF to text, dev-mode sample source
  integrations/code_source.py   the code-source interface, the local sample source, build_code_source
  integrations/bitbucket.py  read-only Bitbucket Cloud client (GET only)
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
  agent/rca.py               Phase 3: the RCA engine (consent, gather code, explore rounds, final answer)
  agent/brief_engine.py      the code-grounded brief: ticket keywords, branch, explore rounds, final brief, cache
  agent/brief_checks.py      checks the brief's code claims and search terms against the code read
  agent/code_context.py      what the AI is shown from the code (shared by the brief and the RCA)
  agent/rca_retrieval.py     keywords, file scoring and excerpts from the culprit, trace and hints
  agent/rca_checks.py        validates citations, commits and trace evidence; caps confidence
  agent/rca_markdown.py      the report as Markdown for Jira
  agent/grounding.py         "is this quote really in that text" check shared by trace mode and RCA
  agent/redaction.py         mask secrets before sending to the model
  api/main.py                FastAPI app
  api/term_check.py          the /term-check router (included by main.py)
  term_check/                the isolated term check: models, read-only OpenSearch client, search logic
  ui/app.py                  Streamlit app (tickets)
  ui/pages/1_Term_check.py   the Term check page; ui/term_check_helpers.py its helpers
  ui/helpers.py              upload decoding (text and images), time-window parsing, "who answered" caption
scripts/check_opensearch.py   checks the OpenSearch connection for the term check
tests/unit, tests/integration, tests/fixtures (sample evidence)
.claude/launch.json          dev-server configs (api, ui) for the Claude desktop app
```


## Roadmap

1. **Phase 2 (done):** per-item evidence input (paste/upload), completeness checks, follow-ups.
   Possible later addition: a "Fetch for me" button that pulls logs from CloudWatch and traces from
   Langfuse (read-only) into the same boxes.
2. **Phase 3 (done, fakes only):** read-only Bitbucket client, RCA with checked citations,
   confidence and a suggested fix. Next: try it on a real repository and a real model, tune the
   prompts, and if quality is weak on `gpt-4o-mini`, use a stronger model via `OPENAI_MODEL`.
   Possible later additions: following branch and PR names that contain the Jira key (for example
   `fix/AI-2745-...`), and RCA from checklist-mode evidence.

Logs live in CloudWatch and traces in Langfuse. Open question: whether to use one shared token or
a dedicated service account.

## Troubleshooting

- **`.env` changes do nothing:** the app reads `.env`, not `.env.example`.
- **Ticket list is empty or the wrong tickets:** check `JIRA_PROJECTS`, `JIRA_TODO_STATUSES`,
  `JIRA_ISSUE_TYPES` and `JIRA_ONLY_MY_TICKETS`. The assignee filter uses the owner of the API token.
- **Brief returns 503:** no AI key is set (`OPENAI_API_KEY` or `NVIDIA_API_KEY`), or every
  provider failed (the message lists each reason). The `PAY-101` dev-mode sample works without keys.
- **Generate RCA says "No repositories are mapped" (422):** set `PROJECT_REPO_MAP` in `.env`,
  for example `{"AI": ["ai-supervisor"]}`, and restart the API.
- **Generate RCA returns 502:** Bitbucket refused or could not be reached. The message names the
  cause: the token (`BITBUCKET_API_TOKEN`, with `BITBUCKET_EMAIL`), its scopes (`read:repository`,
  `read:pullrequest`), or a repository slug that is not in the workspace.
- **Not sure whether the fallback is used:** `GET /health` shows `providers`; each answer's `llm`
  field says who answered.
- **Python files or `python.exe` disappear from the project folder:** this happened once during
  development and is likely endpoint-security software removing them. Ask IT to allow the folder.
