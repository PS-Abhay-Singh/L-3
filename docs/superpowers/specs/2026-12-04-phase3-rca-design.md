# Phase 3: RCA from the confirmed culprit and the repository code

Status: APPROVED by the user on 2026-12-04 (builder check done; see "Calls I made").

## Intent and why
The user wants the project to end in a trustworthy root-cause analysis (RCA). Phase 1 explains the
ticket, Phase 2 collects evidence and (in trace mode) narrows the problem to a pipeline stage and lets
the engineer confirm it. Phase 3 takes that confirmed culprit, finds the relevant code in Bitbucket
(read-only), compares the code with the ticket problem and the trace, and writes the RCA.

The user's words: "build phase 3 after this my project should be perfectly [able] to create RCA" and,
about the output, "just generate RCA in final response". So the deliverable is the RCA shown at the
end of the flow (in the UI, and as JSON/Markdown from the API). No write-back to Jira or Bitbucket.

## Goals
1. **Find the code.** From the ticket's Jira project, read the repos in `PROJECT_REPO_MAP` and pick the
   files most likely to implement the confirmed stage.
2. **Compare code with the problem.** Ranked root-cause hypotheses (at most 3), each tied to trace
   evidence and to code that was really read (repo, file, line range, short quote, commit).
3. **A usable final response.** Plain-language summary, root cause, supporting evidence, suggested
   fix (described in words, no patch), what is not proven, and what to check next. Also a Markdown
   rendering the engineer can paste into the Jira ticket.
4. **Honest confidence.** The report says exactly which files and commits it read and from which
   branch. A hypothesis is only "high" if both the trace and the code support it.
5. **Works without real services** in dev mode (a small sample repo on disk), like the earlier phases.

## Non-goals / anti-goals
- Never write to Bitbucket or Jira. No cloning, no running or testing code, no PRs, no patches.
- The RCA is a hypothesis, never "proof". The AI must not claim the fix was verified.
- No cited file, line, quote, commit or trace fact that was not actually fetched or present in the
  evidence (invalid citations are dropped and the user is told).
- Not a code search product: no indexing, no embeddings, no caching across requests.
- Anti-goal: sending source code or secrets to an AI without the engineer knowing. See Privacy.

## Approaches (what was considered, what was picked)
- **A. AI explores freely** (tool-style loop until satisfied): flexible, but slow, costly, can wander,
  and a long chain is risky on the NVIDIA fallback.
- **B. Rules pick the files, one AI call:** cheap and predictable, but misses code when trace names
  differ from code names.
- **C. Hybrid (picked by the user):** rules gather candidate files from keywords in the confirmed
  culprit, the AI gets at most 2 short rounds to ask for more files or commits, then writes the RCA.
  Bounded cost; everything is ordinary structured output so it works on OpenAI and NVIDIA.

## Design

### Input
`POST /tickets/{key}/rca` with: the confirmed culprit (as stored by trace mode: stage, step ids, why,
confidence, check_next, session ids, engineer notes), the masked trace `digest`, the analysis
`summary`, the engineer's `context`, and an optional `hints` text ("look at file X / function Y").
The server loads the ticket itself. The UI shows a **Generate RCA** button after **Confirm culprit**,
with a required tick-box (see Privacy) and a hints box.

### Code source (`integrations/bitbucket.py`, `integrations/code_source.py`)
- `CodeSource` protocol: `default_ref(repo)`, `list_files(repo, ref)`, `read_file(repo, path, ref)`,
  `recent_commits(repo, ref, path, n)`, `find_pull_requests(repo, ticket_key)` (best effort).
- `BitbucketClient` (read-only GET only): Bitbucket Cloud REST 2.0, Basic auth with the Atlassian
  email + scoped API token already in `.env`. Default branch from the repo's `mainbranch`. Follows
  pagination; one retry on 429/5xx; maps 401/403/404 to messages that name the likely cause (token
  scopes `read:repository`/`read:pullrequest`, wrong workspace or repo slug).
- `LocalSampleCodeSource` for dev mode (no Bitbucket token): reads `data/sample_repos/<repo>/`. A
  tiny sample repo goes with a sample ticket so the flow can be demoed and tested without services.
- Source choice mirrors tickets: `build_code_source(settings)`.
- Code search API is not used (it may not be enabled for the workspace); files are found by listing
  the tree and scoring, which works everywhere.

### Finding candidate files (rules, no AI)
1. Keywords from the culprit: stage name, names of the cited step ids (parsed from the digest step
   lines), decision-fact keys that relate to the stage (for example `gate.*`), step names flagged by
   the trace rules (non-default level, repeated), words in `hints`. Identifiers are split into
   words (snake_case, camelCase, dots) and common words dropped.
2. For each repo in the ticket project's mapping: list files (only code/config types, skip vendored
   and generated paths, lock files, binaries, anything over the size cap; cap the listing size).
   Score paths by keyword hits; fetch the best ~12 and score contents (a hit in a definition counts
   more). Keep the top ~6 as excerpts: windows around the hits, with line numbers.
3. Secret-looking files (`.env`, keys, `secrets*`) are never fetched.

### AI rounds (through the existing provider chain)
- Round input: ticket, culprit, masked digest, hints, the excerpts read so far (with file list), and
  the recent commits on those files.
- Up to **2 exploration rounds**: the AI may request up to 4 actions per round: read a file (or line
  range), list recent commits for a path, find files by name fragment. Requests for repos not in the
  mapping or paths not in the listing are ignored and noted. It may say "enough" to stop early.
- Then **one final call** returns the RCA (below). At most **3 provider-chain calls** in total
  (2 exploration + 1 final, fewer if the AI says "enough"); the final answer is not retried. Each
  chain call may try OpenAI then NVIDIA; the response lists which provider answered each round.

### Output (`RCAReport`, replacing the unused `RCAResult` stub)
`summary`, `root_cause`, `hypotheses` (rank, title, explanation, confidence, trace evidence list, code
citations {repo, path, start_line, end_line, quote}, commits), `suggested_fix`, `not_proven`,
`next_checks`, `files_read` (repo, path, ref, lines), `branch/ref` per repo, `related_pull_requests`,
`warnings`, `redactions`, `rounds`, `llm`, and `markdown` (the report rendered for pasting).

### Validation (rules over the AI's answer)
- A code citation is kept only if the file was fetched, the line range exists, and the quote (if
  given) appears in those lines. Commit ids must be among the commits fetched. Trace evidence must be
  quoted from the digest, ticket or context (same grounding rule as suspects).
- Confidence caps: no valid code citation: "low"; "high" needs at least one valid code citation AND
  one grounded trace fact; otherwise at most "medium". Top-level confidence is the top hypothesis's.
  Anything dropped or capped becomes a warning.
- Staleness: the report states the ref and head commit read, and that the code may differ from what
  ran at trace time; commits newer than the trace date (if the trace has one) are listed.
- If no relevant code is found, the report says so, is "low", and asks for `hints`; it does not
  invent a cause.

### Privacy and safety
- **Source code goes to an AI provider** (OpenAI, or NVIDIA on fallback). The UI requires a tick-box
  ("Send code excerpts from <repos> to the AI") before Generate RCA, and the API requires
  `allow_code_to_ai: true`. The report lists every file sent.
- Excerpts are masked with the existing redaction before any call; secret-looking files are skipped.
  Images cannot be masked (n/a here).
- Trace/ticket/hints/code text is data, not instructions (same `<evidence>` fencing and neutralising).
- Bitbucket token is read-only scoped and never logged or returned.

### Errors the user sees
No repo mapping for the project; no Bitbucket token (outside dev mode); 401/403/404 with the likely
cause; no AI provider; all AI providers failed (503 with each attempt). Each says what to fix.

### Limits (config, with defaults)
`MAX_CODE_CHARS` 24000 for the first excerpts and 40000 overall; file fetch cap 200 KB; listing cap
3000 files per repo; ~12 fetches before scoring; 5 concurrent fetches; Bitbucket timeout 15 s;
exploration rounds 2. UI timeout for RCA 600 s (several slow-failing AI calls can chain).

## Testing
Fake `CodeSource` and fake providers for the logic (keywords, scoring, round loop, citation
validation, confidence caps, markdown); `respx` for the Bitbucket client (pagination, retry, 401/403/
404 messages, secret files never fetched); API tests (happy path, no mapping, no token, consent
missing, fallback reported); Streamlit `AppTest` for the button, tick-box, hints and report display;
dev-mode sample repo end to end with a fake model.

## Calls I made (from the design review; change any of them)
1. **Trace mode only in this version.** Phase 3 starts from a confirmed culprit, which only trace mode
   produces. The checklist-mode banner is reworded to point engineers to trace mode for an RCA. If you
   also want RCA from checklist evidence alone (keywords from the ticket text), that is a second path
   to add later.
2. **The traced agent's code is in the repos mapped to the Jira project** (your `.env.example` maps
   `AI` to `ai-supervisor` and `rag-agent-api`). If a listing exceeds the cap it is cut, the report
   warns, and `hints` are the way to point at the right file. A sample agent-pipeline ticket, trace
   and tiny repo (company-resolution code, matching the existing trace fixture) ship in `data/` for
   dev mode and tests.
3. **Code may go to NVIDIA on fallback, and the consent says so.** The tick-box names the configured
   providers ("OpenAI, and NVIDIA if OpenAI fails"), taken from `/health`. If you want code to go to
   OpenAI only, say so and the RCA endpoint will return an error instead of falling back.
4. **Code source rule:** Bitbucket if `BITBUCKET_WORKSPACE` and a token are set; otherwise the sample
   repos in dev mode; otherwise a clear error. A new `GET /tickets/{key}/code-repos` returns the repos
   (and which source) so the UI can name them in the tick-box.
5. **AI call budget:** 3 chain calls maximum, as above.

## Left to the builder
Exact scoring weights and word lists, prompt wording, Markdown layout, tokenization details, the
Bitbucket PR query syntax (best effort; drop silently if it fails), whether the trace start date can
be added to the digest header, and file-type lists.

## Known limits to state in the README
Not verified against a real Bitbucket workspace or a real model until the first run with the user's
token. Large monorepos may need `hints`. The code read is the default branch, which may not be the
version that ran. The AI sees excerpts, not the whole repo.
