# ai-supervisor (sample repository)

A tiny stand-in for a real agent repository, used for dev mode and tests. It is not real code.

The pipeline: `rag_pipeline_gate` -> company resolution gate -> LangGraph (`prepare_input`,
`retrieve_chunks`, `resolve_recency`) -> formatter.
