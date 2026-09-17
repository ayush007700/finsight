"""Phase 6: what did this answer cost, and where did the time go.

`trace` collects one record per model call (node, model, tokens, latency,
dollars) for the duration of a question; `cost` prices a call. Both are
plain Python with no external service, so `finsight ask` and the eval
harness always have the numbers. Langfuse (6.2) subscribes to the same
records when configured.
"""
