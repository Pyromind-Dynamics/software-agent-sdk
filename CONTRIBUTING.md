# Contributing

Pyromind and EchoMind share a Product Runtime. Follow [rule.md](rule.md) for
package boundaries and runtime responsibilities.

## Principles we review PRs with

We welcome all contributions, big or small, to improve or extend the software agent SDK.

You may find that occasionally we are opinionated about several things:

- **Prefer interfaces over special cases**: if a client needs something, add or improve a
  clean, reusable interface/extension point instead of adding a shortcut.
- **Extensibility over one-off patches**: design features so multiple clients can adopt them
  without rewriting core logic.
- **Avoid hidden assumptions**: don’t rely on particular env vars, workspace layouts, request
  contexts, or runtime quirks that only exist in one app.
  - Workspaces *do* encode environment specifics (local/Docker/remote), but keep those assumptions
    explicit (params + validation) and contained to the `workspace` layer.
- **No client-specific code paths**: avoid logic that only makes sense for one
  downstream app.
  - It’s fine to have multiple workspace implementations; it’s not fine for SDK core behavior to
    branch on whether the caller is CLI/app-server/SaaS. Prefer capabilities/config over app-identity.
- **Keep the agent loop stable**: treat stability as a feature; be cautious with control-flow
  changes and "small" behavior tweaks.
- **Compatibility is part of the API**: if something could break downstream clients, call it
  out explicitly and consider a migration path. We have a deprecation mechanism you may want to use.

If you’re not sure whether a change crosses these lines, please ask early. We’re happy to help think
through the shape of a clean interface.

## Practical pointers

This file is mostly about principles. For the mechanics, please see:
- [AGENTS.md](AGENTS.md) for AI agents
- [DEVELOPMENT.md](DEVELOPMENT.md) for humans
