import { randomUUID } from "node:crypto";
import { setTimeout as delay } from "node:timers/promises";

import { isRecord } from "./protocol.js";
import type { ActorEndpoint } from "./sandbox-operations.js";
import {
  SandboxTerminalExecutionError,
  type TerminalExecOptions,
  type TerminalExecResult,
  type TerminalExecutionEvidence,
} from "./terminal-execution.js";

const PAGE_BYTES = 64 * 1024;
const MAX_EXEC_REQUEST_BYTES = 64 * 1024;
const RECOVERY_TIMEOUT_MS = 30_000;
const OBSERVATION_TIMEOUT_MS = 5_000;
const MAX_RETRY_DELAY_MS = 2_000;

function actorUrl(endpoint: ActorEndpoint, path: string): URL {
  return new URL(endpoint.baseUrl.replace(/\/+$/, "") + path);
}

export function actorFileUrl(endpoint: ActorEndpoint, path: string): URL {
  const url = actorUrl(endpoint, "/files");
  url.searchParams.set("path", path);
  return url;
}

export class ActorRequestError extends Error {
  constructor(method: string, readonly status: number) {
    super(`Actor ${method} request failed (HTTP ${status})`);
  }
}

class ActorStartupUnconfirmedError extends Error {
  constructor(id: string) {
    super(`Actor command startup is unconfirmed (run_id=${id}); do not replay the command.`);
  }
}

export async function actorRequest(endpoint: ActorEndpoint, url: URL, init: RequestInit): Promise<Response> {
  const headers = new Headers(init.headers);
  headers.set("ate-target-actor", endpoint.actorTarget);
  const timeout = AbortSignal.timeout(120_000);
  const response = await fetch(url, {
    ...init, headers, redirect: "error",
    signal: init.signal ? AbortSignal.any([init.signal, timeout]) : timeout,
  });
  if (response.ok) return response;
  await response.body?.cancel();
  throw new ActorRequestError(init.method ?? "GET", response.status);
}

const statuses = new Set(["running", "succeeded", "failed", "timed_out", "canceled"]);

async function state(response: Response, id: string) {
  const data: unknown = await response.json();
  if (!isRecord(data) || data.run_id !== id || typeof data.status !== "string" ||
      !statuses.has(data.status) || typeof data.stdout !== "string" || typeof data.stderr !== "string" ||
      typeof data.stdout_offset !== "number" || !Number.isSafeInteger(data.stdout_offset) ||
      typeof data.stderr_offset !== "number" || !Number.isSafeInteger(data.stderr_offset)) {
    throw new Error("invalid Actor execution response");
  }
  return {
    status: data.status,
    exitCode: typeof data.exit_code === "number" && Number.isInteger(data.exit_code) ? data.exit_code : null,
    stdout: Buffer.from(data.stdout, "base64"),
    stderr: Buffer.from(data.stderr, "base64"),
    stdoutOffset: data.stdout_offset,
    stderrOffset: data.stderr_offset,
    truncated: data.stdout_truncated === true || data.stderr_truncated === true,
  };
}

function transient(error: unknown): boolean {
  return error instanceof TypeError ||
    error instanceof Error && error.name === "TimeoutError" ||
    error instanceof ActorRequestError && (error.status === 408 || error.status === 429 || error.status >= 500);
}

function connectionFailed(error: unknown): boolean {
  const cause = error instanceof TypeError ? error.cause : undefined;
  return isRecord(cause) && typeof cause.code === "string" &&
    ["ECONNREFUSED", "ENETUNREACH", "EHOSTUNREACH", "UND_ERR_CONNECT_TIMEOUT"].includes(cause.code);
}

async function retryObservation<T>(
  observe: (signal: AbortSignal) => Promise<T>, signal: AbortSignal,
  retryable: (error: unknown) => boolean = transient,
): Promise<T> {
  const recovery = AbortSignal.timeout(RECOVERY_TIMEOUT_MS);
  const waiting = AbortSignal.any([signal, recovery]);
  let backoff = 250;
  for (;;) {
    waiting.throwIfAborted();
    try {
      return await observe(AbortSignal.any([waiting, AbortSignal.timeout(OBSERVATION_TIMEOUT_MS)]));
    } catch (error) {
      if (waiting.aborted || !retryable(error)) throw error;
      await delay(backoff, undefined, { signal: waiting });
      backoff = Math.min(backoff * 2, MAX_RETRY_DELAY_MS);
    }
  }
}

async function pollRun(
  endpoint: ActorEndpoint, url: URL, id: string, signal: AbortSignal, awaitRegistration = false,
) {
  try {
    return await retryObservation(
      async (attempt) => state(await actorRequest(endpoint, url, { signal: attempt }), id), signal,
      (error) => transient(error) ||
        awaitRegistration && error instanceof ActorRequestError && error.status === 404,
    );
  } catch (error) {
    if (awaitRegistration && (transient(error) ||
        error instanceof ActorRequestError && error.status === 404 ||
        error instanceof Error && error.name === "AbortError")) {
      throw new ActorStartupUnconfirmedError(id);
    }
    throw error;
  }
}

async function cancelRun(endpoint: ActorEndpoint, url: URL, id: string): Promise<boolean> {
  const signal = AbortSignal.timeout(5_000);
  try {
    let response = await actorRequest(endpoint, new URL(url.href + "/cancel"), { method: "POST", signal });
    while ((await state(response, id)).status === "running") {
      await delay(100, undefined, { signal });
      response = await actorRequest(endpoint, url, { signal });
    }
    return true;
  } catch {
    return false;
  }
}

export async function runActorCommand(
  endpoint: ActorEndpoint, argv: string[], cwd: string, options: TerminalExecOptions,
): Promise<TerminalExecResult> {
  options.signal?.throwIfAborted();
  const env = [];
  for (const [name, value] of Object.entries(options.env ?? {})) {
    if (value === undefined) continue;
    if (!/^[A-Za-z_][A-Za-z0-9_]*$/.test(name) || value.includes("\0")) {
      throw new Error("invalid process environment");
    }
    env.push(`${name}=${value}`);
  }
  const timeout = Math.ceil(options.timeout && options.timeout > 0 ? options.timeout : 300);
  if (!Number.isFinite(timeout) || timeout > 3600) {
    throw new Error(`Command not started. Received timeout=${timeout} seconds. Omit timeout for the 300-second default or use at most 3600 seconds (120 for two minutes).`);
  }
  const id = randomUUID();
  const body = JSON.stringify({
    run_id: id, command: env.length ? ["/usr/bin/env", ...env, ...argv] : argv, cwd, timeout_seconds: timeout,
  });
  if (Buffer.byteLength(body) > MAX_EXEC_REQUEST_BYTES) {
    const directory = `${cwd}/.actor-exec-${id}`;
    const path = `${directory}/request.json`;
    const created = await runActorCommand(endpoint, ["mkdir", "-m", "700", "--", directory], cwd, {
      signal: options.signal, onData: () => undefined,
    });
    if (created.exitCode !== 0) throw new Error("Could not stage Actor execution context");
    try {
      await actorRequest(endpoint, actorFileUrl(endpoint, path), {
        method: "PUT", body: Buffer.from(JSON.stringify({argv, env: options.env ?? {}})),
        signal: options.signal, headers: {"content-type": "application/octet-stream"},
      });
      const launcher = "import json,os,sys; p=sys.argv[1]; " +
        "r=json.load(open(p)); os.unlink(p); os.rmdir(os.path.dirname(p)); " +
        "e=os.environ.copy(); e.update({k:v for k,v in r['env'].items() if v is not None}); " +
        "os.execvpe(r['argv'][0],r['argv'],e)";
      return await runActorCommand(endpoint, ["python3", "-c", launcher, path], cwd, {
        ...options, env: undefined,
      });
    } finally {
      await runActorCommand(endpoint, ["rm", "-f", "--", path], cwd, {
        timeout: 10, onData: () => undefined,
      }).catch(() => undefined);
      await runActorCommand(endpoint, ["rmdir", "--", directory], cwd, {
        timeout: 10, onData: () => undefined,
      }).catch(() => undefined);
    }
  }
  let deadline: AbortSignal | undefined;
  let signal = options.signal ?? new AbortController().signal;
  const url = actorUrl(endpoint, "/exec/" + id);
  const execution: TerminalExecutionEvidence = {
    execution_id: id, remote_run_dir: "", phase: "connecting", started: false, stopped: false,
  };
  let launchAttempted = false;
  let launchUncertain = false;
  try {
    signal.throwIfAborted();
    deadline = AbortSignal.timeout((timeout + 5) * 1000);
    signal = AbortSignal.any([signal, deadline]);
    execution.phase = "starting";
    let view;
    try {
      const response = await retryObservation(async (attempt) => {
        launchAttempted = true;
        try {
          return await actorRequest(endpoint, actorUrl(endpoint, "/exec"), {
            method: "POST", headers: { "Content-Type": "application/json" }, body, signal: attempt,
          });
        } catch (error) {
          if (connectionFailed(error)) launchAttempted = false;
          throw error;
        }
      }, signal, connectionFailed);
      view = await state(response, id);
    } catch (error) {
      if (!launchAttempted || signal.aborted || !transient(error)) throw error;
      // A lost launch response is recoverable by run ID without replaying the shell command.
      launchUncertain = true;
      view = await pollRun(endpoint, url, id, signal, true);
    }
    execution.started = true;
    execution.phase = "observing";
    let stdoutOffset = 0;
    let stderrOffset = 0;
    for (;;) {
      execution.stopped = view.status !== "running";
      if (view.truncated || view.stdoutOffset !== stdoutOffset + view.stdout.length ||
          view.stderrOffset !== stderrOffset + view.stderr.length) {
        throw new Error("Actor command output was lost. Redirect large output to a workspace file.");
      }
      if (view.stdout.length) options.onData(view.stdout);
      if (view.stderr.length) options.onData(view.stderr);
      const fullPage = view.stdout.length === PAGE_BYTES || view.stderr.length === PAGE_BYTES;
      if (execution.stopped && !fullPage) {
        execution.phase = "finished";
        if (view.status === "timed_out" || view.status === "canceled") {
          execution.error_code = view.status === "timed_out" ? "execution_timeout" : "aborted";
          throw new Error(view.status === "timed_out" ? `timeout:${timeout}` : "aborted");
        }
        if (view.exitCode === null) throw new Error("Actor command exited without an exit code");
        return { exitCode: view.exitCode, execution };
      }
      stdoutOffset = view.stdoutOffset;
      stderrOffset = view.stderrOffset;
      const poll = new URL(url);
      poll.searchParams.set("stdout_offset", String(stdoutOffset));
      poll.searchParams.set("stderr_offset", String(stderrOffset));
      if (!fullPage) await delay(100, undefined, { signal });
      view = await pollRun(endpoint, poll, id, signal);
    }
  } catch (error) {
    const rejected = !launchAttempted ||
      !launchUncertain && !execution.started && (connectionFailed(error) ||
        error instanceof ActorRequestError && error.status < 500 && !transient(error));
    const unauthorized = error instanceof ActorRequestError && [401, 403].includes(error.status);
    if (!execution.stopped) execution.stopped = rejected || !unauthorized && await cancelRun(endpoint, url, id);
    if (!rejected) execution.started = true; // An accepted launch may have lost its response.
    const unconfirmed = error instanceof ActorStartupUnconfirmedError;
    const message = options.signal?.aborted ? "aborted" : !unconfirmed && deadline?.aborted ? `timeout:${timeout}`
      : error instanceof Error ? error.message : "Actor execution failed";
    execution.error_code ??= options.signal?.aborted ? "aborted" : unconfirmed ? "actor_start_unconfirmed"
      : deadline?.aborted ? "execution_timeout" : "actor_execution_failed";
    throw new SandboxTerminalExecutionError(message, execution);
  }
}
