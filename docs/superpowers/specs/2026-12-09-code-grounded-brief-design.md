# Code-grounded ticket brief: design

**Status:** DRAFT, waiting for the owner's approval. Nothing is built yet.

## Why

Today "Analyze ticket" builds the brief (problem, expected solution, evidence checklist) from the
Jira title, description and comments only (`TICKET_BRIEF_SYSTEM`, one AI call, no code). The
evidence checklist is therefore generic ("CloudWatch logs for the failing request") and the problem
and expected solution are the model's reading of the ticket, not what the code does. The owner
wants the brief to come from the real code of the **current working branch**
(`backup/prod/from-2026-11-18`), so that:

- the problem is explained by how the code behaves, not by general thinking;
- the expected solution is what the code is meant to do (from the code, docstrings, tests), with
  anything inferred marked as inferred;
- the evidence to collect names real things the code produces: logger names, log messages, trace
  step names, ids, tables, config keys, each tied to a file and line.

Phase 3 (RCA) must read the **same** branch and commit, so Phase 1 and Phase 3 agree.

## Goals

- Read code at a configured branch, pinned to the commit that branch points to when the brief is
  made. Show "repo @ branch @ commit" and the files read in the UI.
- Brief claims about code carry citations (repo, path, lines, short quote) that are checked against
  the text that was read, using the same checks as the RCA. Unverified citations are dropped with a
  visible warning.
- Evidence items name concrete log lines, step names or ids found in the code, so the engineer knows
  exactly what to search for.
- Anything the code cannot tell stays in `unknowns`; ticket-only statements stay labelled as such.

## Non-goals and anti-goals

- No silent fallback to another branch. A wrong-branch brief that looks confident is the failure
  this design exists to prevent.
- No guessing from the ticket alone when code is expected: ticket-only is an explicit choice, shown
  with a banner "not checked against code".
- Not a code search engine and not a full repository index (content search is a later improvement).
- No change to how Jira, caching or the Term check work.

## Decisions (my calls, say if you disagree)

| Decision | Choice | Reason |
|---|---|---|
| Where the branch is set | `CODE_BRANCH` in `.env` (default for all mapped repos), optional `REPO_BRANCH_MAP` per repo, and a "Code branch" box in the sidebar prefilled from `.env` | The branch name changes over time (`from-2026-11-18`); the engineer should be able to change it without editing `.env` |
| Branch picker in the UI | Sidebar "Code branch" selector: a dropdown of the real branches (newest first, with a type-to-filter box, for example `backup/prod`) plus the option to type a name. It starts on `CODE_BRANCH` from `.env`. After picking, the sidebar shows the branch's head commit and date for each mapped repo, and which repos do not have the branch. The choice is kept for the browser session and sent with every brief and RCA request | The engineer can switch the working branch without editing `.env`, and sees exactly which code will be read before clicking Analyze |
| Repo without that branch | Skipped, with a visible warning; if no repo has it, the brief stops with a clear error | Never read the wrong code quietly |
| How code is pinned | Resolve the branch to its head commit hash, then read every file and the file list at that hash | Branch names with slashes are ambiguous in Bitbucket's `/src/{ref}/` paths; a hash is exact and also fixes "reads not pinned to a commit" |
| Which files | Same retrieval as the RCA (rules score paths and content from keywords), keywords taken from the ticket text (identifiers, error strings, file and function names, stage names, hints box) | Reuses tested code |
| AI calls | Up to 2 exploration rounds, then one final brief call (same shape as RCA) | Lets the model ask for the file it needs; bounded cost |
| Consent | Same tick-box as the RCA: code excerpts are sent to an AI provider. Required before any code is read | Same data-leaving-the-machine rule as Phase 3 |
| Reuse | One engine shared with the RCA for branch resolution, retrieval, masking and citation checks | One place to fix and test |
| Cost control | The brief is cached per ticket, branch commit and ticket text, so clicking again does not re-spend | Code excerpts make each brief larger |
| Ticket-only mode | Still available (untick "use code"); canned briefs in dev mode keep working | Backward compatible |

## Approaches considered

1. **Prompt change only** (tell the model to "think about the code"): rejected. It cannot see code,
   so it would sound more confident without being grounded.
2. **Reuse the RCA retrieval and checks for the brief** (chosen): ticket keywords pick files, the
   model may ask for 2 more rounds, a final call writes the brief with cited code, rules verify the
   citations.
3. **Index the whole repo (embeddings) first**: better recall but a large build (indexing, storage,
   refresh per branch). Left for later if file-name and content scoring prove too weak.

## Shape of the change

- `CodeSource`: replace `default_ref` use with `resolve_ref(repo, branch | None) -> (ref, commit)`;
  Bitbucket resolves a branch through `commits/{branch}` and then reads by hash. The sample source
  ignores the branch.
- New `BriefEngine` (reusing `rca_retrieval` and the citation checks) producing the existing
  `TicketBrief` plus `code_basis` (branch, repo, commit, files read) and per-evidence-item
  `code_refs`. `TicketBrief` fields stay, so the UI and Phase 2 keep working.
- `POST /tickets/{key}/brief` takes an optional body `{use_code, branch, allow_code_to_ai, hints}`.
  No body keeps today's behaviour. Errors: 400 no consent, 422 no repos, 502 code source, 503 AI.
- RCA uses the same branch and commit (the brief's `code_basis`), not the default branch.
- `GET /tickets/{key}/code-branches?q=` lists branches of the ticket's mapped repos from Bitbucket
  (`refs/branches`, newest first, filtered by `q`, capped at 50 per repo) with each repo's head commit;
  the sample source returns a fixed list.
- UI: sidebar "Code branch" picker (see Decisions), "Use code" tick and consent tick; the brief shows a "Based on the
  code" banner with the commit and files, evidence items show their code references, and a
  ticket-only brief shows a warning banner.

## Do we need RAG (embeddings and a vector database)?

**Not to start.** What this design does is already retrieval-augmented generation: find the
relevant code first, give it to the model, check its citations. It just finds the code with rules
(keywords from the ticket matched against file paths and lines) and with the model asking for files
(2 rounds), not with embeddings.

A vector index would add: a build step per repo and per branch (re-run when the branch moves), a
store, embedding cost, and the code leaving the machine for an embedding provider (a second consent
question). In return it finds code whose words differ from the ticket's words.

Plan: ship the lexical version first, and fix its weak spots cheaply (search file contents, not
only paths; follow imports and callers). Measure retrieval on real tickets (is the file that was
finally fixed among the files read?). Add embeddings only to rank candidate files if that
measurement shows misses that lexical search cannot fix. Start such a measurement set from the
tickets you have already resolved.

## What is left to the builder

Prompt wording for the code-grounded brief; excerpt budgets (start from the RCA's limits); the
cache key details; README and tests (fake code source and fake AI, as in the RCA tests).

## Risks

- I cannot reach your Bitbucket from here; the real check is on your machine with the VPN and token.
- A ticket that names nothing the code contains (no identifiers, no stage names) gives weak
  keywords. The hints box and the two exploration rounds are the answer; the brief will say when
  little code matched instead of inventing a link.
- Larger prompts cost more tokens per Analyze click.
