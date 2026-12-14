# Pyromind and EchoMind tests

Run the Python suites with `uv run pytest tests`. CI builds the Pi runner before
running the Python suites and runs its TypeScript tests separately.

`tests/agent_server` and `tests/pyromind_server` cover HTTP, configuration, and
server packaging. `tests/pyromind_runtime` covers product orchestration,
persistence, and adapter boundaries. `tests/pyromind_common`, `tests/sdk`, and
`tests/tools` cover shared contracts and business tools. `tests/skills` covers
bundled skill behavior.

Run the Pi runner tests with `npm test --prefix harness-adapter/pi-runtime`.
