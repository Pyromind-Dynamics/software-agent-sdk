#!/usr/bin/env bash
# ============================================================
# Pyromind Agent Server - Startup Script
# ============================================================
# Usage:
#   chmod +x start_inference.sh
#   ./start_inference.sh
#   ./start_inference.sh --agentgenome       # enable workflow tools
#   ./start_inference.sh --test-agentgenome  # validate without model keys
# ============================================================

if [ -z "${BASH_VERSION:-}" ]; then
  exec bash "$0" "$@"
fi

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export SOFTWARE_AGENT_SDK_DIR="${SOFTWARE_AGENT_SDK_DIR:-${SCRIPT_DIR}}"

# Load local dotenv fields before applying defaults; exported environment wins.
if [[ -f "${SCRIPT_DIR}/.env.test.local" ]]; then
  local_env_exports="$(
    uv run --project "${SOFTWARE_AGENT_SDK_DIR}" python - "${SCRIPT_DIR}/.env.test.local" <<'PYTHON'
import os
import re
import shlex
import sys

from dotenv import dotenv_values

for name, value in dotenv_values(sys.argv[1], interpolate=False).items():
    if value is not None and name not in os.environ:
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
            raise ValueError("Invalid environment variable name in .env.test.local")
        print(f"export {name}={shlex.quote(value)}")
PYTHON
  )"
  eval "${local_env_exports}"
  unset local_env_exports
fi

# Override EXPERIMENT_DB_BACKEND=sqlite to use a local database.
export EXPERIMENT_DB_BACKEND="${EXPERIMENT_DB_BACKEND:-mariadb}"
case "${EXPERIMENT_DB_BACKEND}" in
  sqlite)
    export EXPERIMENT_SQLITE_PATH="${EXPERIMENT_SQLITE_PATH:-${SCRIPT_DIR}/workspace/experiments/experiments.sqlite3}"
    ;;
  mariadb)
    EXPERIMENT_PLAN_ENV_FILE="${EXPERIMENT_PLAN_ENV_FILE:-${SCRIPT_DIR}/.env.experiment-plans.local}"
    if [[ -z "${EXPERIMENT_PLAN_DATABASE_URL:-}" && -f "${EXPERIMENT_PLAN_ENV_FILE}" ]]; then
      source "${EXPERIMENT_PLAN_ENV_FILE}"
    fi
    if [[ -z "${EXPERIMENT_PLAN_DATABASE_URL:-}" ]]; then
      echo "ERROR: MariaDB requires EXPERIMENT_PLAN_DATABASE_URL" >&2
      exit 1
    fi
    export EXPERIMENT_PLAN_DATABASE_URL
    ;;
  *) echo "ERROR: EXPERIMENT_DB_BACKEND must be sqlite or mariadb" >&2; exit 1 ;;
esac

export OPENAI_API_KEY
export OPENROUTER_API_KEY
export PYROMIND_HARNESS_BACKEND="${PYROMIND_HARNESS_BACKEND:-pi}"
export PYROMIND_ECHOMIND_HARNESS_BACKEND="${PYROMIND_ECHOMIND_HARNESS_BACKEND:-codex}"
echo "Product default harness: ${PYROMIND_HARNESS_BACKEND}"
echo "New EchoMind conversation harness: ${PYROMIND_ECHOMIND_HARNESS_BACKEND}"
export PYROMIND_RUN_ARCHIVES_ENABLED=1
# Studio, Storage and Sandbox route by this environment and the request region.
export APP_ENV="${APP_ENV:-prod}"
export PYROMIND_PI_TERMINAL_BACKEND="${PYROMIND_PI_TERMINAL_BACKEND:-sandbox}"
export PYROMIND_AGENTGENOME_ENABLED=1
export PYROMIND_PUBLIC_API_BASE="${PYROMIND_PUBLIC_API_BASE:-http://localhost:5173}"
export PYROMIND_AGENT_ACCESS_KEY_REQUEST_SECRET

# Only the os-sandbox backend binds tools to the host OS sandbox helpers;
# the default platform sandbox runs in a remote container and needs none of
# these binaries.
if [[ "${PYROMIND_PI_TERMINAL_BACKEND}" == "os-sandbox" ]]; then
  case "$(uname -s)" in
    Darwin)
      if [[ ! -x /usr/bin/sandbox-exec ]]; then
        echo "ERROR: Pi os-sandbox requires /usr/bin/sandbox-exec on macOS." >&2
        exit 1
      fi
      ;;
    Linux)
      for sandbox_dependency in rg bwrap socat; do
        if ! command -v "${sandbox_dependency}" >/dev/null 2>&1; then
          echo "ERROR: Pi os-sandbox requires ${sandbox_dependency} on Linux." >&2
          exit 1
        fi
      done
      ;;
    *)
      echo "ERROR: Pi os-sandbox supports only Linux and macOS." >&2
      exit 1
      ;;
  esac
fi

# ----------------------------------------------------------
# LLM Configuration
# ----------------------------------------------------------
# LiteLLM requires a provider prefix (e.g. openai/) for custom OpenAI-compatible endpoints.
# export LLM_MODEL="${LLM_MODEL:-deepseek-v4.1-flash-1017}"
export LLM_MODEL="${LLM_MODEL:-gpt-6.1-sol}"
# export LLM_BASE_URL="${LLM_BASE_URL:-https://token-plan-cn-east-1.pyromind-asia.cn/v1}"
export LLM_BASE_URL="https://api.aivr.cc/v1"
# export LLM_MODEL="deepseek/deepseek-v4.1-flash-1017"
# export LLM_BASE_URL="https://openrouter.ai/api/v1"
export OPENAI_API_KEY="${OPENAI_API_KEY:-}"


export LABEL_STUDIO_BASE_URL=https://pre-label-studio.pyromind.ai
export LABEL_STUDIO_PORTAL_BASE_URL=https://pre-label-studio.pyromind.ai

#export LLM_MODEL="openai/deepseek-v4-pro"
#export LLM_BASE_URL="https://api.deepseek.com"
if [[ -z "${OPENAI_API_KEY:-}" ]]; then
  echo "ERROR: OPENAI_API_KEY is required. Export it before running start_inference.sh." >&2
  exit 1
fi


# export DF_API_BASE_URL="https://openrouter.ai/api/v1"
# export DF_API_URL="https://openrouter.ai/api/v1/chat/completions"
# export DF_MODEL_NAME="deepseek/deepseek-v4.1-flash-1017"
export DF_API_BASE_URL="https://token-plan-cn-east-1.pyromind-asia.cn/v1"
export DF_API_URL="https://token-plan-cn-east-1.pyromind-asia.cn/v1/chat/completions"
export DF_MODEL_NAME="deepseek-v4.1-flash-1017"
export DF_API_KEY="${DF_API_KEY:-${OPENROUTER_API_KEY:-}}"
if [[ -z "${DF_API_KEY:-}" ]]; then
  echo "ERROR: DF_API_KEY is required. Set DF_API_KEY or OPENROUTER_API_KEY." >&2
  exit 1
fi


# ----------------------------------------------------------
# Langfuse Configuration
# ----------------------------------------------------------
LANGFUSE_ENV_FILE="${LANGFUSE_ENV_FILE:-${SCRIPT_DIR}/.env.langfuse.local}"
if [[ -f "${LANGFUSE_ENV_FILE}" ]]; then
  set -a
  source "${LANGFUSE_ENV_FILE}"
  set +a
fi

if [[ -z "${OPENHANDS_BUILD_GIT_SHA:-}" ]] &&
   build_git_sha="$(git -C "${SCRIPT_DIR}" rev-parse --verify HEAD 2>/dev/null)"; then
  export OPENHANDS_BUILD_GIT_SHA="${build_git_sha}"
  export PYROMIND_BUILD_DIRTY=false
  if ! git -C "${SCRIPT_DIR}" diff --quiet HEAD --; then
    export PYROMIND_BUILD_DIRTY=true
  fi
fi

# ----------------------------------------------------------
# Agent Server Configuration
# ----------------------------------------------------------
# Session API key for authenticating requests (leave empty for unsecured dev mode)
export SESSION_API_KEY="${SESSION_API_KEY:-pyromind_agent}"

# Secret key for encrypting LLM API keys in stored conversations
# Generate with: openssl rand -hex 32
if [[ -n "${OH_SECRET_KEY:-}" ]]; then
  export OH_SECRET_KEY
elif [[ -n "${SESSION_API_KEY}" ]]; then
  export OH_SECRET_KEY="${SESSION_API_KEY}"
fi

export OH_ENABLE_PYROMIND_JWT_AUTH="${OH_ENABLE_PYROMIND_JWT_AUTH:-true}"

# Use the JWT signing key from the selected Studio environment.
# Export PYROMIND_WEB_SECRET_KEY or provide a web_secret_key file under
# PYROMIND_SECRET_PATH (defaults to /etc/secrets). Never print the key.
export PYROMIND_WEB_SECRET_KEY="${PYROMIND_WEB_SECRET_KEY:-}"
export PYROMIND_SECRET_PATH="${PYROMIND_SECRET_PATH:-/etc/secrets}"
case "${OH_ENABLE_PYROMIND_JWT_AUTH}" in
  true|True|TRUE|1)
    uv run --project "${SOFTWARE_AGENT_SDK_DIR}" python -c \
      'from pyromind_common.platform.auth import find_secret_key; find_secret_key()'
    ;;
esac

# Consume workflow events from the selected platform environment.
export KAFKA_ENV="${KAFKA_ENV:-${APP_ENV}}"
export POD_NAME="${POD_NAME:-local-agent-server-${USER:-unknown}}"
export KAFKA_URL="${KAFKA_URL:-kafka-portal.pyromind.ai:31011,kafka-portal.pyromind.ai:31012,kafka-portal.pyromind.ai:31013}"

# Allow all CORS origins in development
export OH_ALLOW_CORS_ORIGIN_REGEX="${OH_ALLOW_CORS_ORIGIN_REGEX:-https?://.+}"

# ----------------------------------------------------------
# Workspace
# ----------------------------------------------------------
# Deployment may set lowercase workspace_dir. Keep uppercase WORKSPACE_DIR as a
# convenience alias, then derive the Config fields the server actually consumes.
export workspace_dir="${workspace_dir:-${WORKSPACE_DIR:-${SOFTWARE_AGENT_SDK_DIR}/workspace}}"
export WORKSPACE_DIR="${workspace_dir}"
export OPENHANDS_CONFIG_DIR="${OPENHANDS_CONFIG_DIR:-${WORKSPACE_DIR}}"
export OPENHANDS_AGENT_SERVER_CONFIG_PATH="${OPENHANDS_AGENT_SERVER_CONFIG_PATH:-${OPENHANDS_CONFIG_DIR}/openhands_agent_server_config.json}"
export OH_CONVERSATIONS_PATH="${OH_CONVERSATIONS_PATH:-${WORKSPACE_DIR}/conversations}"
export OH_WORKSPACE_PATH="${OH_WORKSPACE_PATH:-${WORKSPACE_DIR}/project}"
export OH_BASH_EVENTS_DIR="${OH_BASH_EVENTS_DIR:-${WORKSPACE_DIR}/bash_events}"
mkdir -p \
  "${OPENHANDS_CONFIG_DIR}" \
  "${OH_CONVERSATIONS_PATH}" \
  "${OH_WORKSPACE_PATH}" \
  "${OH_BASH_EVENTS_DIR}"

# ----------------------------------------------------------
# Pyromind Knowledge Base
# ----------------------------------------------------------
# Points to the knowledge/ folder in this repository by default.
export PYROMIND_KNOWLEDGE_BASE_PATH="${PYROMIND_KNOWLEDGE_BASE_PATH:-${SOFTWARE_AGENT_SDK_DIR}/knowledge}"
export PYROMIND_SKILLS_PATH="${PYROMIND_SKILLS_PATH:-${SOFTWARE_AGENT_SDK_DIR}/.agents/skills}"

for required_dir in basic jupyterlab nodes sdk studio; do
  if [[ ! -d "${PYROMIND_KNOWLEDGE_BASE_PATH}/${required_dir}" ]]; then
    echo "ERROR: knowledge directory missing: ${PYROMIND_KNOWLEDGE_BASE_PATH}/${required_dir}" >&2
    exit 1
  fi
done

if [[ ! -f "${PYROMIND_KNOWLEDGE_BASE_PATH}/dataset_processing_workflow.py" ]]; then
  echo "ERROR: knowledge workflow example missing: ${PYROMIND_KNOWLEDGE_BASE_PATH}/dataset_processing_workflow.py" >&2
  exit 1
fi

if [[ ! -f "${PYROMIND_SKILLS_PATH}/generate-workflow-dsl/SKILL.md" ]]; then
  echo "ERROR: workflow DSL skill missing: ${PYROMIND_SKILLS_PATH}/generate-workflow-dsl/SKILL.md" >&2
  exit 1
fi

if [ -x "${HOME}/.local/bin/uv" ]; then
  export PATH="${HOME}/.local/bin:${PATH}"
fi

if ! command -v uv >/dev/null 2>&1; then
  echo "Error: uv is required but was not found in PATH." >&2
  echo "Install it with: curl -LsSf https://astral.sh/uv/install.sh | sh" >&2
  exit 127
fi

# ----------------------------------------------------------
# Node TLS Trust
# ----------------------------------------------------------
# The Pi runtime runs on Node, which ignores the macOS system keychain, so
# gateways chained to a root missing from the local OpenSSL store fail with
# "Connection error.". Point Node at certifi's Mozilla CA bundle instead.
if [[ -z "${NODE_EXTRA_CA_CERTS:-}" ]]; then
  export NODE_EXTRA_CA_CERTS="$(
    uv run --project "${SOFTWARE_AGENT_SDK_DIR}" python -c \
      'import certifi; print(certifi.where())'
  )"
fi

# ----------------------------------------------------------
# Shared DataFlow Runtime
# ----------------------------------------------------------
# Keep DataFlow outside the agent-server venv: some native dependencies do not
# provide Python 3.13 wheels. Every harness inherits the same interpreter via
# DATAFLOW_PYTHON, so adapters do not need harness-specific setup.
DATAFLOW_VERSION="${DATAFLOW_VERSION:-1.0.13}"
DATAFLOW_RUNTIME_DIR="${DATAFLOW_RUNTIME_DIR:-${WORKSPACE_DIR}/runtime/dataflow-cpu-venv}"

if [[ -z "${DATAFLOW_PYTHON:-}" ]]; then
  export DATAFLOW_PYTHON="${DATAFLOW_RUNTIME_DIR}/bin/python"
  if [[ ! -x "${DATAFLOW_PYTHON}" ]]; then
    echo "Creating shared DataFlow runtime (Python 3.12)..."
    uv python install 3.12
    uv venv --python 3.12 "${DATAFLOW_RUNTIME_DIR}"
  fi
elif [[ ! -x "${DATAFLOW_PYTHON}" ]]; then
  echo "ERROR: DATAFLOW_PYTHON is not executable: ${DATAFLOW_PYTHON}" >&2
  exit 1
fi
export DATAFLOW_PYTHON

DATAFLOW_CPU_REQUIREMENTS="${PYROMIND_SKILLS_PATH}/data-processing/scripts/preparation/requirements-cpu.txt"
DATAFLOW_RUNTIME_STAMP="$("${DATAFLOW_PYTHON}" -c '
import hashlib
import sys
from pathlib import Path

print(f"{sys.argv[1]}:{hashlib.sha256(Path(sys.argv[2]).read_bytes()).hexdigest()}")
' "${DATAFLOW_VERSION}" "${DATAFLOW_CPU_REQUIREMENTS}")"
DATAFLOW_STAMP_PATH="$(dirname "${DATAFLOW_PYTHON}")/../open-dataflow-version"

if [[ ! -f "${DATAFLOW_STAMP_PATH}" ]] || \
   [[ "$(cat "${DATAFLOW_STAMP_PATH}")" != "${DATAFLOW_RUNTIME_STAMP}" ]] || \
   ! "${DATAFLOW_PYTHON}" -c '
import importlib.metadata
import sys

import dataflow

sys.exit(importlib.metadata.version("open-dataflow") != sys.argv[1])
' "${DATAFLOW_VERSION}" 2>/dev/null; then
  echo "Installing DataFlow CPU dependencies into shared runtime..."
  uv pip install --python "${DATAFLOW_PYTHON}" -r "${DATAFLOW_CPU_REQUIREMENTS}"
  uv pip install --python "${DATAFLOW_PYTHON}" --no-deps \
    "open-dataflow==${DATAFLOW_VERSION}"
  printf '%s\n' "${DATAFLOW_RUNTIME_STAMP}" > "${DATAFLOW_STAMP_PATH}"
fi

"${DATAFLOW_PYTHON}" -c '
import importlib.metadata

import dataflow

version = importlib.metadata.version("open-dataflow")
print(f"DataFlow runtime ready: open-dataflow=={version}")
'

# ----------------------------------------------------------
# Pi Runtime
# ----------------------------------------------------------
PI_RUNTIME_DIR="${SOFTWARE_AGENT_SDK_DIR}/harness-adapter/pi-runtime"

if ! command -v node >/dev/null 2>&1 || ! command -v npm >/dev/null 2>&1; then
  echo "Error: node and npm are required to install and build the Pi runtime." >&2
  exit 127
fi

if [[ ! -f "${PI_RUNTIME_DIR}/package.json" || ! -f "${PI_RUNTIME_DIR}/package-lock.json" ]]; then
  echo "ERROR: Pi runtime package is incomplete: ${PI_RUNTIME_DIR}" >&2
  exit 1
fi

echo "Installing Pi runtime dependencies for the registered Pi adapter and legacy sessions..."
npm --prefix "${PI_RUNTIME_DIR}" ci --engine-strict

echo "Building the registered Pi adapter runtime (new EchoMind harness: ${PYROMIND_ECHOMIND_HARNESS_BACKEND})..."
npm --prefix "${PI_RUNTIME_DIR}" run build

node --input-type=module - "${PI_RUNTIME_DIR}" <<'JS'
import { readFileSync } from "node:fs";
import { join } from "node:path";

console.log(`Pi runtime ready (Node ${process.versions.node}):`);
for (const name of ["@earendil-works/pi-coding-agent", "pi-subagents"]) {
  const manifest = JSON.parse(readFileSync(join(process.argv[2], "node_modules", name, "package.json"), "utf8"));
  console.log(`  ${name}@${manifest.version}`);
}
JS

# Apply additive plan migrations before serving requests.
if [[ -n "${EXPERIMENT_DB_BACKEND:-}" ]]; then
  uv run --project "${SOFTWARE_AGENT_SDK_DIR}" python -m pyromind_agent_server.plan_migrations
fi

# ----------------------------------------------------------
# Start Agent Server
# ----------------------------------------------------------
cd "${SOFTWARE_AGENT_SDK_DIR}"

echo "============================================"
echo " Pyromind Agent Server"
echo "============================================"
echo " Default harness:   ${PYROMIND_HARNESS_BACKEND}"
echo " New EchoMind:      ${PYROMIND_ECHOMIND_HARNESS_BACKEND}"
echo " Codex binary:      ${PYROMIND_CODEX_BINARY:-codex}"
echo " LLM Base URL:      ${LLM_BASE_URL}"
echo " Node CA bundle:    ${NODE_EXTRA_CA_CERTS}"
echo " Server root:       ${SOFTWARE_AGENT_SDK_DIR}"
echo " Knowledge Base:    ${PYROMIND_KNOWLEDGE_BASE_PATH}"
echo " Skills:            ${PYROMIND_SKILLS_PATH}"
echo " DataFlow Python:   ${DATAFLOW_PYTHON}"
echo " Workspace root:    ${WORKSPACE_DIR}"
echo " Conversations:     ${OH_CONVERSATIONS_PATH}"
echo " Project workspace: ${OH_WORKSPACE_PATH}"
echo " Bash events:       ${OH_BASH_EVENTS_DIR}"
echo " Config path:       ${OPENHANDS_AGENT_SERVER_CONFIG_PATH}"
echo " Plan database:     ${EXPERIMENT_DB_BACKEND}"
echo " Pyromind JWT auth: ${OH_ENABLE_PYROMIND_JWT_AUTH}"
echo " Server env:        ${APP_ENV:-prod}"
echo " Kafka env:         ${KAFKA_ENV}"
echo " Kafka brokers:     ${KAFKA_URL:-cluster-internal default}"
echo " Kafka group:       ${POD_NAME}"
echo " Session API key:   $([[ -n "${SESSION_API_KEY}" ]] && echo configured || echo disabled)"
echo " Host:              127.0.0.1"
echo " Port:              8000"
echo " Auto-reload:       enabled"
echo "============================================"
echo ""

uv run python -m pyromind_agent_server \
  --host 127.0.0.1 \
  --port 8000 \
  --reload
