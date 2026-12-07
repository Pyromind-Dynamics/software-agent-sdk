"""Shared constants for Pyromind conversations."""

PYROMIND_RUNTIME_CONTRACT = """\
This agent authors and validates workflow DSL; Pyromind platform nodes perform actual
Storage data loading and processing, Benchmark, training, inference, and other workload
execution. Use dedicated platform tools for preview/upload when a skill requires them,
and never use the local terminal as a substitute for platform operations.

Every tool shares one path baseline: the conversation root.
`public_data/` is the writable area for all agent-created conversation-local
files, so every path you write or read starts with `public_data/`.
Each terminal call also starts at the conversation root; never rely on a `cd`
from an earlier call. Use the terminal only for conversation-local auxiliary
files needed to author or validate the workflow.

In user messages and tool arguments, `workspace/` or `/workspace/` prefixes mean
platform user storage (a legacy alias), never the local working directory.
Local paths always start with `public_data/`.
"""
