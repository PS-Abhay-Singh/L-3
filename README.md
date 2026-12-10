# 🔎 Ticket RCA Agent

**From a Jira ticket to a root cause, grounded in your real code.**

Pick a ticket in a web UI. The agent explains the problem in simple words, tells you exactly which
logs and traces to collect, helps you find the culprit stage, and then writes a root-cause analysis
(RCA) that cites the code of your working branch, line by line.

> 🔒 **Safety first.** Jira and Bitbucket access is **read-only** (no write scopes, no production
> access). Secrets live only in `.env` (git-ignored) and are masked before anything reaches an AI.
> Code is sent to an AI provider only after you tick a consent box.

![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![Tests](https://img.shields.io/badge/tests-689%20passing-brightgreen)
![Typing](https://img.shields.io/badge/mypy-strict-blue)
![Access](https://img.shields.io/badge/Jira%20%26%20Bitbucket-read--only-success)

---

## 📑 Contents

[At a glance](#-at-a-glance) · [How it works](#-how-it-works) · [Status](#-status) ·
[Features](#-features) · [Quick start](#-quick-start) · [Configuration](#-configuration) ·
[API](#-api) · [AI providers](#-ai-providers-and-fallback) · [Safety](#-safety-and-privacy) ·
[Development](#-development) · [Limitations](#-known-limitations) · [Roadmap](#-roadmap) ·
[Troubleshooting](#-troubleshooting)

---

## ✨ At a glance

| Step | You do | The agent does |
|---|---|---|
| **1. Understand** | Pick a To Do or In Progress ticket, choose the working branch, click **Analyze ticket** | Reads the ticket **and the branch's code**, then writes the problem, the expected solution and an evidence checklist whose items name the real log messages and step names to search for |
| **2. Collect evidence** | Paste or upload logs, Langfuse traces and screenshots for each checklist item | Rule-checks every file, then an AI judges relevance and gaps and asks follow-up questions |
| **3. Find the culprit** | Chat with the agent to correct it, then **Confirm culprit** | Names up to 3 ranked suspect stages, each backed by quoted evidence |
| **4. Root cause** | Tick consent, click **Generate RCA** | Reads the same branch, cites code and commits, and drops anything it cannot verify |
| **Bonus** | Open the **Term check** page | Tells you whether a word or phrase is in a report file of an OpenSearch index. No AI, fully isolated |

**What makes the answers trustworthy:** every claim about the code needs a citation that is checked
against what was really read. An unverified brief or RCA says so ("Not checked against the code",
"Not proven") instead of sounding confident.

---

## 🧭 How it works

```mermaid
flowchart LR
    T[("Jira ticket")] --> B["① Brief<br/>problem · expected solution<br/>evidence checklist"]
    B --> E["② Evidence<br/>logs · traces · screenshots"]
    E --> C["③ Culprit stage<br/>suspects + confirm chat"]
    C --> R["④ RCA<br/>root cause · confidence<br/>suggested fix"]
    G[("Bitbucket<br/>branch @ commit<br/>read-only")] -.-> B
    G -.-> R
    classDef code fill:#eef6ff,stroke:#4a90d9;
    class G code;
```

The same code is read in step ① and step ④: the branch you pick is resolved to its latest commit
once, and every file read uses that commit, so the brief and the RCA agree and a push in the
middle cannot change what the AI saw.

---

## 📊 Status

| Area | What it does | State |
|---|---|---|
| **Ticket understanding** | Lists tickets, writes the brief (from the ticket text, or from the branch's code) | ✅ Built and tested |
| **Branch picker and code-grounded brief** | Choose the working branch in the UI; the brief is written from that code with checked citations | ✅ Built and tested · ⚠️ not yet run on real Bitbucket |
| **Evidence collection** | Paste/upload per checklist item, rule checks, AI review, follow-ups | ✅ Built and tested |
| **Culprit finding** | From Langfuse traces or from checklist evidence, with a confirm chat | ✅ Built and tested |
| **RCA from the code** | Read-only Bitbucket, cited code and commits, confidence, suggested fix | ✅ Built and tested · ⚠️ fakes only |
| **Term check page** | Is a term in a report file of an OpenSearch index | ✅ Built and tested · ⚠️ not yet run on the real index |
| **Jira caching** | Ticket lists and tickets are remembered for a few minutes | ✅ Built and tested |

### ✅ Verified

- **689 automated tests** pass (Jira and Bitbucket mocked with `respx`, the AI providers replaced by
  fakes, the UI driven with Streamlit's `AppTest`).
- `ruff` and `mypy --strict` are clean.
- The API and the UI were run locally in dev mode and checked in a browser, including the branch
  picker, the consent check and the code-brief request.

### ⚠️ Not verified yet

- **Real Bitbucket and a real model.** Nothing has run against a real workspace and a real AI for the
  brief or the RCA. Pagination, path handling and permission errors are tested with mocked
  responses only, and the prompts are untuned on real data. Expect to tune them after the first real
  run. If `gpt-4o-mini` is too weak, use a stronger model through `OPENAI_MODEL`.
- **Real OpenSearch** (Term check): it needs your VPN. Run `scripts/check_opensearch.py` first.
- **Real exports.** The CloudWatch and Langfuse parsers are tested on hand-written samples in the
  expected formats, plus one real Langfuse export for the timeline. Real files may need tweaks.
- **The NVIDIA fallback** is tested with fakes only.
- **Real Jira:** the ticket list was checked against the AI project; fetching comments is only
  tested with mocks.

---

## 🧩 Features

<details open>
<summary><b>1. Ticket understanding and the code-grounded brief</b></summary>

- Lists **To Do** tickets from Jira Cloud (optional filters: project, issue type such as `Bug`,
  only your tickets, a board) and a second list, **In Progress, mine**. Both lists go through the
  same steps. In dev mode `PAY-101` and `AI-101` are To Do samples and `AI-102` is In Progress.
- The page shows where you are (pick ticket, add evidence, confirm culprit, generate RCA), a hint
  for the next step, a ticket search box and status badges. Jira's rich text (ADF) becomes plain
  text, and very long descriptions are trimmed (head and tail kept).
- **Two ways to write the brief:**
  - **From the ticket text alone** (untick *Use the code*): the AI's reading of the ticket. It shows
    a **"Not checked against the code"** banner.
  - **From the code** (default when a code source is configured): the problem and the expected
    solution are explained by what the code does.

**Pick the working branch in the sidebar.**

- A dropdown lists the branches of the ticket's repositories, newest first. Type to filter, or type
  a full name such as `backup/prod/from-2026-11-18`. It starts on `CODE_BRANCH` from `.env`.
- For the chosen branch the sidebar shows, per repository, the commit it points to or that the
  repository does not have it.
- **No silent fallback:** a repository without the branch is skipped with a warning; if none has
  it, the brief stops with an error. A blank branch means each repository's default branch.
  `REPO_BRANCH_MAP` sets a different branch for one repository.
- **Pinned to a commit:** the branch is resolved once and every read uses that commit. The banner
  shows `repo@branch@commit` and the files read.

**How the code-grounded brief is made.**

1. Rules pick candidate files from the ticket's own words (identifiers, file names, backticked
   names, title, error text) and your optional hints.
2. The AI may ask for up to `RCA_MAX_ROUNDS` rounds of more files, then writes the brief.
3. The brief has *What the code does* statements with citations, and an evidence checklist where
   each item gives the **exact log message, step name or id to search for**, taken from the code,
   and where the code produces it.
4. Rules check it: a statement about the code survives only if its citation passes the same checks
   as the RCA (file read, lines shown to the AI, quote present). A search term must appear in the
   code that was read. If nothing survives, the brief is prefixed "Not checked against the code".
   If no code matches the ticket, the API answers 422 and asks for hints instead of guessing.
5. A finished brief is **cached** per ticket text, hints and branch commit, so clicking again costs
   nothing. **Refresh from Jira** forgets it.

</details>

<details>
<summary><b>2. Evidence collection (checklist tab)</b></summary>

- For each checklist item paste text and/or upload **several files** (`.log`, `.txt`, `.json`,
  `.csv`, up to 1 MB of text per item) and **screenshots** (`.png`, `.jpg`, `.jpeg`, up to 5 MB each,
  5 per check), or mark the item "I can't get this". Optionally give the incident window (UTC) and
  an example failing request or trace id.
- Each file is rule-checked on its own and named in the result; an item is OK only if every file
  is. Rules recognise CloudWatch Logs Insights exports (JSON, CSV), Langfuse trace JSON and plain
  timestamped logs, and check: not empty, timestamps present and in the window, the example id
  appears, an error line exists, the JSON is not cut off.
- **Screenshots** are read into text by a vision model (OpenAI, or NVIDIA if `NVIDIA_VISION_MODEL`
  is set), then masked and reviewed like any other evidence. An image itself cannot be masked: crop
  out secrets and personal data first.
- One AI call judges relevance and gaps and writes follow-up questions. It can only make a verdict
  **stricter** than the rules, never more lenient.
- Result per item: ok / needs more / missing / skipped, plus follow-ups. **One good item is
  enough** to go on; the rest are listed as `proceed_warnings`. Evidence lives only in the browser
  session; nothing is saved.

</details>

<details>
<summary><b>3. Finding and confirming the culprit</b></summary>

Both tabs lead to the same chat and **Confirm culprit** step.

**Langfuse traces + context tab**

- Upload up to 5 Langfuse trace exports and describe the problem. Rules turn each trace into a
  compact timeline: the question, the outcome, the decisions the pipeline recorded, the slowest
  steps, repeated or non-default-level steps, and the step tree. Stage names come from the trace;
  none are hard-coded. A trace that ends in an interrupt is a normal pause, not a failure.
- The AI names up to 3 ranked **suspect stages** with step ids, quoted evidence and what to open in
  Langfuse next. Invented step ids are dropped, an unbacked suspect is capped at low confidence, and
  "ready for the RCA" needs at least one backed medium or high suspect.

**Checklist evidence tab**

- After **Check evidence**, **Find culprit from evidence** has the AI read the text of your
  evidence (not screenshots) and name suspect stages. These have no step ids and rest on quoted
  evidence only.

**Confirm.** A chat lets you correct the AI or add what you saw. **Confirm culprit** keeps the
stage, step ids, session ids and your own messages as the RCA's starting point (browser session
only).

</details>

<details>
<summary><b>4. RCA from the code</b></summary>

- After **Confirm culprit** the page shows the repositories to be read, a hints box, a **consent
  tick-box** naming every AI provider that may receive code, and **Generate RCA**. Without consent
  the API answers 400 and no code is fetched or sent.
- **Where the code comes from:** Bitbucket Cloud (read-only, GET requests only) when
  `BITBUCKET_WORKSPACE` and `BITBUCKET_API_TOKEN` are set; in dev mode only, the sample repository
  in `data/sample_repos/`. Repositories come from `PROJECT_REPO_MAP`; the branch is the one you
  picked in the sidebar. No clone, no writes, no patches.
- **How it works:** rules pick files from the culprit stage, the cited step names, the trace facts
  and your hints; the AI may ask for up to 2 rounds of more files, commit history or file names, and
  writes the answer. At most 3 calls to the AI chain. A repository that cannot be read is skipped
  with a warning as long as another one can.
- **Nothing is taken on trust.** A code citation is kept only if the file was read, the lines were
  shown to the AI and the quote is in them. Commit ids must be among the commits read. Trace
  evidence must be quoted from the trace, ticket, your context or hints. Confidence is capped: no
  valid code citation means *low*; code without a grounded trace fact means at most *medium*. If no
  citation survives, the root cause is labelled **"Not proven"**.
- **Output:** summary, root cause with confidence, up to 3 hypotheses (trace evidence, code lines,
  commits), suggested fix, what is not proven, what to check next, files and versions read, related
  pull requests, and a Markdown copy to paste into Jira. If no code ties to the culprit the report
  says "Not determined" and asks for hints.

</details>

<details>
<summary><b>5. Term check (a separate page)</b></summary>

An isolated feature, apart from the ticket flow: the **Term check** page (Streamlit sidebar, below
"app") tells you whether a word or phrase appears in a report file of an OpenSearch index
(`finance_reports_lucene_v3` by default). Type a file name (`70241.pdf`, or the start, `70241`) and
one term per line. For each term it shows found or not found, the chunk numbers and short snippets
with the matched words in bold.

- **Read only.** A read-only OpenSearch user, basic auth, one `_search` request type with fixed query
  templates. The file name and terms are JSON values, never query syntax.
- **No AI, no tickets.** Plain code. It ignores `DEV_MODE` and caches nothing. Without the
  `OPENSEARCH_*` settings the page says it is off.
- **How a term is searched:** the exact phrase first (like the Dev Tools query: a `term` on
  `file_name.keyword`, a `match_phrase` on `content`, highlights, sorted by chunk number); then other
  spellings (case, plural, hyphen or space); then the whole file's chunks joined in order, which also
  finds a phrase split across two chunks. "File not in the index" and "term not found" are different
  answers. A prefix that matches several files asks for the exact name. A file longer than
  `OPENSEARCH_MAX_CHUNKS` says so instead of claiming "not found".
- **Check the connection:** `python scripts/check_opensearch.py` tests the address, login and
  mapping; adding a file name and a term (`... 70241.pdf "senior notes"`) also runs a real check.
  OpenSearch behind a VPN needs the VPN on while the API runs.

</details>

---

## 🚀 Quick start

Requires Python 3.11+. Dev mode needs **no tokens**.

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pip install -e .
copy .env.example .env
```

The app reads `.env`, not `.env.example`. For dev mode set `DEV_MODE=true`. Start the API and the UI
in two terminals:

```powershell
.\.venv\Scripts\python.exe -m uvicorn rca_agent.api.main:app --reload
```

```powershell
.\.venv\Scripts\python.exe -m streamlit run src/rca_agent/ui/app.py
```

Open http://localhost:8501, pick `PAY-101` and click **Analyze ticket**. With no AI key you get a
canned brief; add a key to get real briefs.

**Using real Jira.** In `.env` set `DEV_MODE=false` and fill in `JIRA_BASE_URL`, `JIRA_EMAIL`,
`JIRA_API_TOKEN` and `JIRA_PROJECTS` (the email of the account that owns the token; give tokens an
expiry date). Without an AI key only the ticket list and ticket details work; the brief returns 503.

**Using real code.** Set `BITBUCKET_WORKSPACE`, `BITBUCKET_EMAIL`, `BITBUCKET_API_TOKEN`,
`PROJECT_REPO_MAP` and, for your working branch, `CODE_BRANCH`. Token scopes: `read:user`,
`read:workspace`, `read:repository`, `read:pullrequest` (Bitbucket REST uses the Atlassian email plus
a scoped API token).

---

## ⚙️ Configuration

All settings come from `.env` (or environment variables). Blank values count as unset.

<details open>
<summary><b>AI providers</b></summary>

| Variable | Default | Purpose |
|---|---|---|
| `OPENAI_API_KEY` | unset | Primary provider. Required for real briefs unless NVIDIA is set |
| `OPENAI_MODEL` | `gpt-4o-mini` | Model for briefs, evidence review and the RCA |
| `NVIDIA_API_KEY` | unset | Optional. Enables the NVIDIA fallback |
| `NVIDIA_MODEL` | `meta/llama-3.3-70b-instruct` | Model used when NVIDIA answers |
| `NVIDIA_VISION_MODEL` | unset | Optional vision model so NVIDIA can read screenshots |
| `NVIDIA_BASE_URL` | `https://integrate.api.nvidia.com/v1` | NVIDIA's OpenAI-compatible endpoint |

</details>

<details open>
<summary><b>Jira</b></summary>

| Variable | Default | Purpose |
|---|---|---|
| `DEV_MODE` | `true` | `true`: sample tickets and repos, no Jira. `false`: Jira Cloud |
| `JIRA_BASE_URL` | | e.g. `https://yourcompany.atlassian.net` |
| `JIRA_EMAIL` / `JIRA_API_TOKEN` | | Atlassian account email and API token |
| `JIRA_PROJECTS` | | Comma-separated project keys, e.g. `AI` |
| `JIRA_TODO_STATUSES` | `To Do` | Statuses listed as To Do |
| `JIRA_IN_PROGRESS_STATUSES` | `In Progress` | Statuses for "In Progress, mine" (always `assignee = currentUser()`) |
| `JIRA_ISSUE_TYPES` | any | e.g. `Bug` adds `issuetype in ("Bug")` |
| `JIRA_ONLY_MY_TICKETS` | `false` | `true` adds `assignee = currentUser()` to the To Do list |
| `JIRA_BOARD_ID` | unset | List issues through this board |
| `TICKET_CACHE_SECONDS` | `300` | How long Jira answers are remembered, so one click is not many Jira calls. `0` turns it off; dev mode never caches. **Refresh from Jira** clears it |

</details>

<details open>
<summary><b>Code (Bitbucket) and branches</b></summary>

| Variable | Default | Purpose |
|---|---|---|
| `BITBUCKET_WORKSPACE` | | Workspace ID, e.g. `aggdata` |
| `BITBUCKET_EMAIL` / `BITBUCKET_API_TOKEN` | | Atlassian email and scoped token |
| `PROJECT_REPO_MAP` | `{}` | JSON: Jira project to repo slugs, e.g. `{"AI": ["ai-supervisor"]}` |
| `CODE_BRANCH` | blank | The working branch (or commit) the brief and RCA read, e.g. `backup/prod/from-2026-11-18`. Blank = each repository's default branch. The sidebar picker can change it |
| `REPO_BRANCH_MAP` | `{}` | JSON: repo slug to branch, for a repository whose branch differs from `CODE_BRANCH` |
| `MAX_CODE_CHARS` / `MAX_CODE_TOTAL_CHARS` | 24000 / 40000 | Code sent in the first AI call, and in total over all rounds |
| `MAX_CODE_FILE_BYTES` / `MAX_CODE_LISTING` | 200000 / 3000 | Largest file read, and most files listed per repository |
| `RCA_MAX_ROUNDS` | 2 | Rounds in which the AI may ask for more code (brief and RCA) |
| `BITBUCKET_TIMEOUT_SECONDS` | 15 | Per-request timeout |

</details>

<details>
<summary><b>Size limits and Term check (OpenSearch)</b></summary>

| Variable | Default | Purpose |
|---|---|---|
| `MAX_DESCRIPTION_CHARS`, `MAX_COMMENT_CHARS`, `MAX_COMMENTS` | 6000 / 1500 / 20 | What is sent to the model from a ticket |
| `MAX_EVIDENCE_CHARS`, `MAX_EVIDENCE_TOTAL_CHARS` | 8000 / 24000 | Per-item and total evidence sent to the model |
| `MAX_TRACE_CHARS`, `MAX_TRACE_STEPS` | 30000 / 150 | Trace digest size, and most steps shown per trace |
| `OPENSEARCH_URL` | | OpenSearch address, `https://host:9200` (scheme and host only) |
| `OPENSEARCH_USER`, `OPENSEARCH_PASSWORD` | | A read-only user that may only search the index |
| `OPENSEARCH_INDEX` | `finance_reports_lucene_v3` | The index to search |
| `OPENSEARCH_VERIFY_CERTS` / `OPENSEARCH_CA_CERTS` | `true` / | Keep certificate checking on; set the CA file for a private certificate |
| `OPENSEARCH_TIMEOUT_SECONDS` | `15` | Per request |
| `OPENSEARCH_CHUNK_FIELD` | `chunk_index` | The sortable chunk number field |
| `OPENSEARCH_MAX_SNIPPETS` / `OPENSEARCH_MAX_CHUNKS` | `5` / `5000` | Snippets per term, and chunks read when a file is joined |

</details>

`RCA_API_URL` (default `http://localhost:8000`) is read by the Streamlit UI from the process
environment, not from `.env`.

---

## 🔌 API

Interactive docs: http://localhost:8000/docs. The API has no authentication: **run it locally only**.

| Method and path | Description |
|---|---|
| `GET /health` | Mode, `providers` (in the order they are tried), `fallback_configured`, `openai_configured`, `code_source` (`bitbucket`, `sample` or `null`) |
| `GET /tickets` · `GET /tickets/in-progress` | To Do tickets, and the caller's In Progress tickets |
| `GET /tickets/{key}` | One ticket with description and comments |
| `POST /cache/clear` | Forget remembered Jira answers and code briefs |
| `POST /tickets/{key}/brief` | The brief. No body = from the ticket text (`mode: ticket_only`). With `{use_code, allow_code_to_ai, branch, hints}` and `use_code` true it is written from the branch's code and also returns `refs`, `files_read`, `code_facts`, `evidence_refs`, `warnings`. 400 no consent · 422 no repository mapped or no code matches · 502 Bitbucket refused or branch missing · 503 no AI answered |
| `GET /tickets/{key}/code-branches` | Branch picker: branches per mapped repository (`?q=` filters, newest first, 50 each), `default_branch`, and with `?branch=` which repositories have it and at which commit |
| `GET /tickets/{key}/code-repos` | The code source, the repositories mapped to the project, and the AI providers that may receive code |
| `POST /tickets/{key}/evidence/check` | Verdicts and follow-ups per checklist item, `ready_for_rca`, `proceed_warnings`, `llm` |
| `POST /tickets/{key}/trace-analysis` | Langfuse traces plus context: ranked suspects, `ready_for_phase3`, a masked `digest`, `llm` |
| `POST /tickets/{key}/evidence/culprit` | Checklist evidence text plus context: suspects in the same shape |
| `POST /tickets/{key}/trace-chat` | One turn of the confirm-the-culprit chat. The caller sends back the digest, suspects and history; nothing is stored server-side |
| `POST /tickets/{key}/rca` | Takes the confirmed culprit, digest, summary, context, optional `hints`, `branch` and `allow_code_to_ai`; returns the RCA report (JSON and Markdown). 400 · 422 · 502 · 503 as above |
| `GET /term-check/status` · `POST /term-check` | Term check: is it configured, and the per-term search. 503 not configured · 502 rejected login, unreachable host, timeout or server error |

---

## 🤖 AI providers and fallback

Every AI call goes through one chain, `src/rca_agent/llm/` (the order is written once, in
`build_chain` in `llm/chain.py`):

1. **OpenAI** (`OPENAI_API_KEY`): primary, strict Structured Outputs.
2. **NVIDIA** (`NVIDIA_API_KEY`): fallback through the same OpenAI SDK. It gets the JSON schema in
   the prompt, its reply is validated, and one invalid reply gets one repair retry.

A provider that is not configured is skipped, so either key works alone. The fallback happens when
OpenAI fails (timeout, connection error, rate limit, auth or server error, no usable output), **not**
when the model refuses: a refusal is an answer.

You can always see what happened: every brief and evidence review returns
`llm: {provider, fallback_used, fallback_reason, attempts}`, and the UI shows "Answered by OpenAI"
or a warning such as "OpenAI failed (rate limit): answered by the NVIDIA fallback". The server log
has one WARNING line per failed attempt (the reason only, never ticket or evidence content). If every
provider fails the API returns 503 listing each attempt. Each call waits at most 30 s with no
automatic retries.

> ℹ️ With a fallback configured, ticket and evidence text can reach NVIDIA when OpenAI fails.
> Evidence is scanned and masked first, but the ticket's own description and comments are trimmed
> and **not** redacted, so do not put secrets in Jira text. To keep code away from NVIDIA, leave
> `NVIDIA_API_KEY` unset.

---

## 🛡️ Safety and privacy

- **Read-only access:** Bitbucket GET requests only; Jira reads only. No clone, no patches, no
  writes.
- **Consent before code leaves your machine:** brief-from-code and RCA each need the tick-box for
  that ticket. It names the repositories and every AI provider that may receive excerpts.
- **Masking:** secrets in code, traces, tickets, hints and evidence are masked before any AI call
  (private keys in code line by line). Files named like secrets (`.env*`, key files, configs whose
  name contains secret, credential, password, token or service-account) are never requested.
  Masking is pattern-based, so do not rely on it for secrets without a recognisable shape. Very long
  lines (minified code) are cut. Screenshots cannot be masked: crop them first.
- **Prompt-injection guard:** text from tickets, logs, code and hints is treated as data, never
  instructions, and AI text is shown with images and HTML disabled.
- **Nothing stored:** evidence, chat and results live in the browser session only.

---

## 🧪 Development

```powershell
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe -m ruff check src tests
.\.venv\Scripts\python.exe -m mypy src
```

Prompts live in one file, `src/rca_agent/agent/prompts.py`, and are covered by tests with mocked
model responses. Design notes and implementation plans are in `docs/superpowers/`.

<details>
<summary><b>Project layout</b></summary>

```
.env.example                    template for .env (no secrets)
pyproject.toml                  tooling config (pytest, ruff, mypy)
data/sample_tickets/            PAY-101, AI-101, AI-102 and their canned briefs
data/sample_repos/              repos.json and the sample repository ai-supervisor (dev mode)
docs/superpowers/               design specs and implementation plans
scripts/check_opensearch.py     checks the OpenSearch connection for the Term check
tests/unit, integration, fixtures

src/rca_agent/
  config.py                     settings (pydantic-settings + .env)
  models.py                     tickets, briefs, evidence, traces, RCA, branches
  textutil.py                   trim long text to fit the context window
  integrations/
    jira.py                     read-only Jira client, ADF to text, ticket cache, sample source
    code_source.py              code-source interface, branches, local sample source
    bitbucket.py                read-only Bitbucket Cloud client (GET only)
  llm/
    chain.py                    provider order (OpenAI, then NVIDIA) and the fallback logic
    providers.py, models.py, errors.py
  agent/
    prompts.py                  all prompts
    ticket_analyzer.py          ticket-only brief
    brief_engine.py             code-grounded brief: keywords, branch, rounds, final brief, cache
    brief_checks.py             checks the brief's code claims and search terms
    code_context.py             what the AI is shown from code (shared by brief and RCA)
    rca.py, rca_retrieval.py    the RCA engine; file scoring and excerpts
    rca_checks.py               validates citations, commits, trace evidence; caps confidence
    rca_markdown.py             the report as Markdown for Jira
    evidence.py, evidence_parsing.py, evidence_rules.py     evidence review
    trace_timeline.py, trace_analysis.py                    Langfuse traces and the confirm chat
    grounding.py, redaction.py  "is this quote in that text" check; secret masking
  api/main.py, api/term_check.py   FastAPI app and the Term check router
  term_check/                   isolated Term check: models, read-only OpenSearch client, search logic
  ui/app.py                     Streamlit app (tickets, branch picker, brief, evidence, RCA)
  ui/pages/1_Term_check.py      the Term check page
  ui/helpers.py, term_check_helpers.py
```

</details>

---

## 🚧 Known limitations

- Jira Cloud only (REST v3); Jira Server / Data Center is not supported. The ticket list shows up
  to 50 tickets and a ticket up to 100 comments.
- A ticket-only brief is not cached (each click calls the AI); Jira answers and code briefs are.
- Evidence is limited to 10 items (1 MB of text each; images 5 MB, 5 per check) and lives only in
  the browser session. Time windows are UTC.
- NVIDIA's default model is text-only (set `NVIDIA_VISION_MODEL` for screenshots), and its hosted
  vision endpoints may reject large inline images (reportedly about 180 KB).
- **Trace mode:** the exports seen so far have no per-step input or output, so the analysis can say
  which step to open in Langfuse but not what it received. The chat keeps the last 20 turns and
  trusts the digest the caller sends back.
- **Code:** only text source files are read (up to 200 KB each) and large repositories are listed
  up to 3000 files (the report warns when cut). File selection uses file names and line text, not
  a content search, so a relevant file with unrelated words can be missed; hints help.
- **Branch and RCA:** the RCA reads the picked branch's latest commit when you click **Generate
  RCA**, so a push between the brief and the RCA changes what it sees. The branch is the code that
  is *meant* to be running, not proof of what ran at the incident.

---

## 🗺️ Roadmap

- **Next: a real run.** Try the brief and the RCA on a real repository and branch with a real model,
  tune the prompts, and compare a stronger `OPENAI_MODEL` if quality is weak.
- **Measure accuracy.** Collect resolved tickets with their known root cause and score culprit-stage
  hits, correct files and invented claims, so every change can be judged.
- **Better retrieval.** Search file contents (not only names), follow imports and callers, include
  prompt and template files, and raise the file budgets for large repositories.
- **Code at incident time.** Use the deployed commit, and list what changed in the days before the
  incident.
- **Better culprit evidence.** Per-step input and output from Langfuse, ideally through its API
  (needs an API key pair from a project admin), and screenshots in the culprit step.
- **Later ideas:** a "Fetch for me" button for CloudWatch and Langfuse, following branch and PR
  names that contain the Jira key, and similar past tickets and their fixes.

---

## 🩺 Troubleshooting

| Symptom | What to check |
|---|---|
| `.env` changes do nothing | The app reads `.env`, not `.env.example`. Restart the API |
| Ticket list empty or wrong | `JIRA_PROJECTS`, `JIRA_TODO_STATUSES`, `JIRA_ISSUE_TYPES`, `JIRA_ONLY_MY_TICKETS`. The assignee filter uses the owner of the API token |
| Brief returns 503 | No AI key is set, or every provider failed (the message lists each reason). The `PAY-101` dev-mode sample works without keys |
| "Tick the box to allow code excerpts..." | Tick the consent box in the sidebar, or untick *Use the code* for a ticket-only brief |
| "No repositories are mapped" (422) | Set `PROJECT_REPO_MAP`, for example `{"AI": ["ai-supervisor"]}`, and restart the API |
| "Branch ... was not found" (502) | The name is wrong or the repository lacks it. Pick from the list, or press **Reload branches** |
| "No code ... matched this ticket" (422) | Add a hint: a file, function or log message from the ticket |
| Bitbucket 502 | The message names the cause: the token (with `BITBUCKET_EMAIL`), its scopes, or a repository slug not in the workspace |
| Term check 502 "Cannot reach OpenSearch" | `OPENSEARCH_URL` must be `https://host` (scheme and host only); check the VPN and `OPENSEARCH_CA_CERTS` |
| Not sure the fallback is used | `GET /health` shows `providers`; each answer's `llm` field says who answered |
| Python files or `python.exe` disappear from the project folder | Likely endpoint-security software; ask IT to allow the folder |
