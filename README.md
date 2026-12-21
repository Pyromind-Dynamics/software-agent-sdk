# Pyromind Agent Server

Pyromind and EchoMind use the Pi harness. The product APIs deliver snapshots
and stream conversation events over SSE.

## Packages

- `pyromind-agent-server`: FastAPI application, authentication, projects, callbacks and service lifecycle.
- `pyromind-runtime`: product commands, snapshots, events, workflows and persistent state.
- `harness-adapter`: Pi sessions, tools, sandbox integration and the TypeScript runner under `pi-runtime`.
- `pyromind-common`: shared business tools, content models, permissions, secrets and workspace contracts. It does not contain an agent execution loop.
- `pyromind-embodied-runtime`: deterministic Python 3.10 processing used by frozen EDP sandbox jobs.

## Development

Requires Python 3.13, uv, Node.js 22 and npm.

```bash
uv sync --group dev
npm ci --prefix harness-adapter/pi-runtime
npm run build --prefix harness-adapter/pi-runtime
export OPENAI_API_KEY=your-key
export APP_ENV=dev
export PYROMIND_PI_TERMINAL_BACKEND=os-sandbox
./start.sh
```

`start.sh` defaults to portal authentication; local standalone use can set
`OH_ENABLE_PYROMIND_JWT_AUTH=false`. Development debug headers retain their
existing environment restriction. Linux `os-sandbox` execution requires the
platform sandbox dependencies checked by the Pi runner.

### Run each conversation in a platform Agent sandbox

`start_inference.sh` uses `PYROMIND_SANDBOX_TYPE=auto` by default. For new
conversations on `cn-east-1` (including `cn-east-1#pre`), the session adapter
uses the signed-in user's platform credentials and request cluster to create
an image-based Agent sandbox. Other regions keep the existing per-conversation
CUSTOM backend. To require Agent sandboxes and fail on unsupported regions,
start the service with the following settings and send the cluster in the
`x-cluster` header.

```bash
export PYROMIND_PI_TERMINAL_BACKEND=sandbox
export PYROMIND_SANDBOX_TYPE=agent
export PYROMIND_SANDBOX_IMAGE=pyromind-registry-vpc.cn-shanghai.cr.aliyuncs.com/pyromind/pyromind-sandbox-all-in-one:amd64-v5
./start_inference.sh
```

New Agent sandboxes default to the `amd64-v5` image above. A conversation's
`extra.sandbox.image` takes precedence over `PYROMIND_SANDBOX_IMAGE`. Leave the
variable unset to keep the regional defaults for CUSTOM sandboxes. Changing
the image affects newly created containers only.

The platform injects Rift. Agent commands use the SDK's
`SandboxClient.exec_command_stream(..., use_rift=True)`. The SDK prefers Rift
and can fall back to Middleware before dispatch. Commands with private
environment variables and binary uploads use Rift's native environment and
stdin frames. A lost exit acknowledgement never triggers a command replay.

The image needs Bash, coreutils (including
`sleep infinity`), GNU tar and Python 3.10+ with venv and ensurepip or the
prebuilt Actor SDK environment. The service stages the SDK wheel with the
platform helpers. The generic bootstrap needs a package index for dependencies.
Set `PYROMIND_SANDBOX_CPU` and `PYROMIND_SANDBOX_MEMORY` together to change
the default 4 CPUs and 8 GiB.
Agent sandboxes do not support GPUs. No router tunnel or fixed target is needed.

Each conversation has its own instance and starts in
`/workspace/.pyromind-agent/<conversation_id>`. The user's Storage at
`/workspace` is shared across that user's conversations. Processes can
access other files the user owns. Keep persistent results on this mount.
If a create response is lost, the adapter looks up the recorded unique name
before using any instance. Check that name in the platform console if creation
stays unconfirmed.

#### Idle resource management

- With a live session, the adapter pauses an Agent sandbox after 10 minutes
  without sandbox activity (`PYROMIND_AGENT_SANDBOX_IDLE_PAUSE_SECONDS=600`).
  This also covers conversations waiting for input or platform jobs. Commands
  and file transfers keep the instance active until they finish, even without
  output. Polling the conversation alone does not extend this timer.
- By default, the server releases an eligible runner five minutes after a turn
  finishes. Closing the runner also pauses its sandbox and frees compute.
  Once released, the instance is due for deletion 10 minutes after the last
  conversation access (`PYROMIND_SANDBOX_IDLE_DELETE_SECONDS=600`).
- The next operation resumes the paused instance or creates a new one after
  deletion. Both use the conversation's existing Storage directory. Keep
  results there because the container's local filesystem can be lost on pause.

Set either timeout to `0` to disable that specific timer. On graceful shutdown
or reload the service deletes its active and paused conversation sandboxes.
It leaves mounted Storage, fixed Actors and unrelated platform instances alone.
After an interrupted shutdown, the first worker checks saved bindings using
the matching owner's existing runtime access for that cluster. Records remain
available for retry if access is missing or the platform cannot confirm deletion.
No request credentials are written to the binding files.

Existing Agent and CUSTOM bindings retain their backend. To revisit a legacy
fixed Actor workspace, use the original route with the development launcher
below. Set `PYROMIND_SANDBOX_TYPE=custom` to use CUSTOM for new conversations.
The service and sandbox use the bundled PyroMind SDK 0.1.24 wheel for
Agent sandbox requests, Rift execution and Studio DSL submission. The lockfile
and terminal installer pin the same SHA-256 digest.

### Legacy development with a dedicated Actor

For a local tunnel, start the supervisor in its own terminal or service. It
uses the normal `kubectl` configuration, including a `KUBECONFIG` path or inline
YAML. Use absolute paths for any certificate files referenced by inline YAML.

```bash
python3 scripts/actor_forward_supervisor.py
```

In a separate terminal, run `start_actor_dev.sh` beside your personal
`start_inference.sh` and provide the Actor target.

```bash
export PYROMIND_SANDBOX_ACTOR_URL=http://127.0.0.1:8081
export PYROMIND_SANDBOX_ACTOR_TARGET=your-atespace/your-actor
./start_actor_dev.sh
```

The supervisor keeps the tunnel alive across EchoMind restarts. It reconnects
when the forward exits or the router stops responding. For a different local
port, pass `--port` and set `PYROMIND_SANDBOX_ACTOR_URL` to the matching URL.
A directly reachable router URL can be used without a supervisor.

The launcher waits for the Actor's `/readyz`, then runs `start_inference.sh`
with the sandbox terminal backend. Your existing script manages the model,
credentials, database, Kafka, dependencies and other service settings.

Operations should provision one Actor and the corresponding JuiceFS user disk
per developer, with an egress policy for the required services. Pin the same
image digest in every template. The tested `amd64-v3` digest is
`sha256:ad1e8070460cec98cf0ca4eb8f7945a39e64ffff5bcd202a5246111c45ee025f`.
For TLS inspection, provision a trusted PEM bundle containing the required
public and egress trust anchors inside the Actor. Set
`PYROMIND_SANDBOX_ACTOR_CA_BUNDLE` to its absolute Actor path so authenticated
SDK terminal commands use it for Requests and OpenSSL-based clients.

EchoMind Eval report validation runs inside the project Actor. Provision Python
Playwright and Chromium with its system libraries in the Actor image. The Agent
server can point to their sandbox paths with `PYROMIND_REPORT_BROWSER_PYTHON`
and `PYROMIND_REPORT_CHROMIUM`. Use `PYROMIND_REPORT_BROWSER_PATH` to select a
Playwright-managed browser cache. Eval submission and report delivery wait for
the sandbox browser to verify the generated HTML.

### Run checks

```bash
uv run pytest tests
npm test --prefix harness-adapter/pi-runtime
uv run pre-commit run --all-files
make build-server
```

Some tests require a separately prepared DataFlow environment or platform
credentials; their real results and environment limitations must be reported.

## Compatibility

The product APIs remain `/api/v2/pyromind/conversations` and
`/api/v2/echomind/conversations`; snapshot and SSE event contracts remain in use.
Project APIs, workflow callbacks, debug requests, progress polling, workspace
artifact URLs, authentication cookies and session headers retain their routes.
Warm pools still initialize through `/api/init`.

Existing `OH_*`, `OPENHANDS_CONFIG_DIR`, `OPENHANDS_AGENT_SERVER_CONFIG_PATH` and
build metadata environment keys are deployment compatibility names. The packaged
binary retains the `openhands-agent-server` filename and `agent-server` CLI alias;
both start `pyromind_agent_server` and use Pi.

Archived Product Store records, including records missing a harness ID, keep
their original ownership and are read-only. New records explicitly use `pi`.
A command for an archived conversation returns HTTP 409 with
`legacy_harness_retired`. Pending task callbacks can still record terminal status.
