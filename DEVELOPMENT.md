# Development Guide

## Setup

```bash
cd software-agent-sdk
make build
```

## Code Quality

```bash
make format                              # Format code
make lint                                # Lint code
uv run pre-commit run --all-files        # Run all checks
```

Pre-commit hooks run automatically on commit with type checking and linting.

## Testing

```bash
uv run pytest                            # All tests
uv run pytest tests/sdk/                 # SDK tests only
uv run pytest tests/tools/               # Tools tests only
```

## Project Structure

```
software-agent-sdk/
├── pyromind-common/          # Shared contracts, SDK utilities and business tools
├── pyromind-runtime/         # Product commands, events and persistence
├── pyromind-embodied-runtime/ # Processing for frozen sandbox jobs
├── harness-adapter/          # Pi integration and TypeScript runner
├── pyromind-agent-server/    # HTTP, authentication and service bootstrap
└── tests/                    # Python test suites
```

## Contributing

1. Create a new branch
2. Make your changes
3. Run tests and checks
4. Push and create a pull request
