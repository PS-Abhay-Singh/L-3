# Code-grounded ticket brief: implementation plan

> Executed inline, test first. **Spec:** `docs/superpowers/specs/2026-12-09-code-grounded-brief-design.md`

**Goal:** "Analyze ticket" reads the code of the chosen branch (pinned to a commit) and writes the
brief (problem, expected solution, evidence checklist) from it, with checked code citations; the RCA
reads the same branch and commit. The UI has a branch picker.

**Tech:** Python 3.13, FastAPI, Streamlit 1.68 (`selectbox(accept_new_options=True)`), pydantic v2,
`respx`, `AppTest`. No new dependency.

## Global constraints

- Existing behaviour stays when no branch is configured or sent (default branch, ticket-only brief).
- LLM schemas have no defaults (Structured Outputs); response models may have defaults.
- No silent fallback to another branch; a repo without the branch is skipped with a warning; if
  none has it, an error.
- Code excerpts are masked (`redact_code`) before any AI call; consent required (`allow_code_to_ai`).
- Branch precedence: request/UI value, else `REPO_BRANCH_MAP[repo]`, else `CODE_BRANCH`, else the
  repo's default branch (today's behaviour). A commit hash works wherever a branch name does.
- ruff line length 100, `mypy --strict`, full suite green after every task.

## Tasks

1. **Code source: branches.** `BranchInfo(name, commit, date)`; `CodeSource.resolve_ref(repo,
   branch) -> (branch, commit)` and `list_branches(repo, query, limit)`. Bitbucket resolves through
   `commits?include=<branch>&pagelen=1` (slashes are safe in a query value) and lists through
   `refs/branches?q=name ~ "..."&sort=-target.date`. Sample source: one `main` branch, no commit.
   Settings `CODE_BRANCH`, `REPO_BRANCH_MAP`; `branch_for(settings, repo, requested)`.
2. **Retrieval pinned to a commit.** `gather(..., branch=None)` resolves a branch when one applies,
   else today's default-branch path. `Retrieval.read_ref(repo)` returns the commit (else the ref) for
   every list, read and commit-history call. A repo without the branch is skipped with a warning.
   `RCARequest.branch`; RCA passes it to `gather`; reports show `repo@branch@commit`.
3. **Shared code context.** Move the RCA's apply-actions, read-range and code-block rendering to
   `agent/code_context.py` (behaviour unchanged, RCA tests stay green).
4. **Brief engine.** Models (`BriefRequest`, `CodeBasis`, `CodeFact`, `LLMCodeBrief`, response
   fields), ticket keywords, prompts, `BriefEngine.generate` (consent, repos, gather, up to
   `RCA_MAX_ROUNDS` rounds, final call, citation checks via the RCA's check, cache per
   ticket+branch+commits+text).
5. **API.** `POST /tickets/{key}/brief` accepts an optional body; `GET
   /tickets/{key}/code-branches?q=&branch=`; `/health` unchanged.
6. **UI.** Sidebar branch picker (dropdown of real branches, typing allowed, per-repo head commit and
   missing-branch notes), "use code" and consent ticks, hints; "Based on the code" banner with commit
   and files; code references per evidence item; ticket-only banner; the RCA request carries the
   branch.
7. **Docs and checks.** README, full suite, ruff, mypy, run in the browser with the sample repos.

## Review focus

- A branch name with slashes and a typo'd branch name (clear error, nothing read).
- Reads use the commit hash, so a push during the run cannot change what the AI saw.
- A citation that is not in the code is dropped; a brief with no verified claim says so.
- Ticket-only requests still work when no code source exists.
