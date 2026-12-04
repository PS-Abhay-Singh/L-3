# Trace mode, culprit finding and confirmation chat - design

Status: APPROVED by the user ("Approved, build it"). Built; see the README for what it does today.

## Why
- Checklist evidence is generic. For this agent the evidence is almost always Langfuse traces plus
  some context text.
- After Phase 2 the user wants to know *where* in the agent's pipeline things went wrong (a tool, the
  formatter, the execution planner, ...), or to be told the case is ready for Phase 3.
- Before Phase 3 the user wants a short conversation to confirm the suspected culprit.
- One good piece of evidence must be enough to proceed.

## Goals
1. **Trace mode** at step 4: a fixed slot "Langfuse traces" (several files) plus a context box
   (session ids, what looked wrong). The generated checklist stays available as the other mode.
2. **Trace analysis**: ranked suspect stages with the observation ids that support each one, what to
   check next in the traces, a confidence level, and a `ready_for_phase3` verdict.
3. **Confirmation chat**: starts from the analysis; the user can ask, correct and add facts; the
   agent can revise the suspect. "Confirm culprit" stores it as the Phase 3 starting point.
4. **Proceed with one evidence**: at least one OK item is enough. Missing or skipped items are listed
   as "lowers confidence"; a provided-but-flawed item shows its problem and offers "Proceed anyway".
   Nothing usable at all still blocks.

## Non-goals / anti-goals
- No Phase 3 (no Bitbucket access, no code comparison). The confirmed culprit is only stored.
- No fetching from Langfuse; the user uploads exports.
- No hard-coded stage names: the pipeline's stages are inferred from the uploaded trace at run time.
- The AI must not cite an observation id that is not in the trace (such citations are dropped and
  flagged), and must not present a guess as a fact.
- No persistence beyond the browser session.

## Approaches
1. **Rules extract facts, AI judges (chosen).** Code builds a timeline from the trace tree: each
   observation's name, type, level, status message, duration, parent, order, and trimmed masked
   input/output. It also computes the first error, what ran just before and after it, empty or null
   outputs, retries and slow outliers. The AI reads that compact timeline plus the ticket brief and
   the context, and decides which stage is the culprit.
2. AI on the raw trace JSON. Simpler but large (traces are ~100 KB), costly, and invents ids.
3. Rules only. Cannot tell a planner mistake from a formatter mistake.

## What a real trace looks like (from the user's example, structure only)
- Shape: `{"trace": {...}, "observations": [...]}` (Strands agents + LangGraph, exported from Langfuse).
  The current Phase 2 parser already recognises it (37 entries, 0 errors).
- **Every observation has level `DEFAULT` and no status message, and the export has no per-observation
  input/output.** So there is no "ERROR" step to point at: failures are wrong decisions, not exceptions.
- The decision data lives at trace level: `trace.input` (the user question), `trace.output` (here an
  `interrupt` asking the user to pick a company), `trace.sessionId`, and `trace.metadata`, a JSON
  *string* holding the gate's decisions (`fact_request_*`, `entity_resolution_*`, `gate.outcome`,
  candidate names and ids, rag_required and its reason, final fact request).
- Structure: a gate (fact extraction, company resolution through an MCP search) followed by a resume
  span that runs a LangGraph pipeline: input prep, metric resolution, chunk retrieval (metadata
  retrieval, Cohere rerank, chunk assessment, redaction), financial fetches, conflict detection,
  priority resolution, derived metrics, recency, final answer. Nesting, order and latency per step
  are available.
- A trace that ends in an `interrupt` is a normal pause, not a failure.
- Consequences: the analysis must read the trace-level decision data as its main evidence, use step
  structure and latency for localisation, and tell the user which observation to open in Langfuse
  next (to see its input/output) instead of pretending it saw them. Several traces (for example two
  stage sessions) are grouped by `sessionId` and compared.

## Design
- `evidence_parsing`: `build_timeline(trace_json) -> Timeline` (tree, depth, durations, order, facts
  such as the slowest steps, steps that took ~0 ms, repeated names). Also decodes `trace.metadata`,
  `trace.input` and `trace.output` when they are JSON strings into a compact "decision facts" block.
  Handles `observations` at top level, under `trace`, and nested `children`. Masks `pk-lf-`/`sk-lf-`
  style keys as well as the existing secret patterns.
- Models: `TraceAnalysisRequest` (traces as text files, context, optional brief), `Suspect` (stage,
  observation_ids, why, confidence, check_next), `TraceAnalysis` (timelines summary, suspects,
  ready_for_phase3, summary, llm, warnings), `ChatTurn`, `ChatRequest`, `ChatReply`
  (reply, suspect revision, questions), `ConfirmedCulprit`.
- API: `POST /tickets/{key}/trace-analysis`, `POST /tickets/{key}/trace-chat` (stateless: the UI sends
  the history), both through the provider chain with the same fallback and `llm` field.
- Readiness: `ready_for_rca` means "can proceed" (at least one item OK); the check also returns
  `proceed_warnings`. Existing tests that pin the old rule are updated.
- UI: mode switch, trace + context inputs, analysis panel (suspects, check-next list), chat panel,
  "Confirm culprit" button that stores `st.session_state["confirmed_culprit"]` and shows
  "Ready for Phase 3".
- Privacy: trace input/output can contain customer data. Everything sent to the AI is masked and
  trimmed (per-observation snippet cap, total cap), as with other evidence.

## Phase 3 (for context, not built here)
Reads the confirmed culprit, the ticket brief and the trace facts, finds the relevant repository code
in Bitbucket (read-only) and compares it with the problem and the trace to propose possible root
causes.

## Left to the builder
Prompt wording; snippet and total caps; chat UI layout. Real trace exports have not been inspected
(stage names come from the uploaded files at run time), so the first real run may need prompt tuning.
