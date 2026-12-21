import { randomUUID } from "node:crypto";
import { isRecord, MAX_FRAME_BYTES, type JsonObject } from "./protocol.js";
import type { JsonlRpcPeer } from "./rpc-peer.js";
import type { AgentEndpoint, SandboxEndpointSession } from "./sandbox-operations.js";
import {
  SandboxTerminalExecutionError,
  type TerminalExecOptions,
  type TerminalExecResult,
} from "./terminal-execution.js";

const WRITE_CHUNK_BYTES = 64 * 1024;

export class AgentSandbox {
  private readonly outputs = new Map<string, TerminalExecOptions["onData"]>();

  constructor(private readonly peer: Pick<JsonlRpcPeer, "request">) {}

  output({ execution_id, data }: JsonObject): JsonObject {
    const consume = typeof execution_id === "string" && this.outputs.get(execution_id);
    if (!consume || typeof data !== "string") throw new Error("unexpected sandbox output");
    const bytes = Buffer.from(data, "base64");
    if (bytes.toString("base64") !== data) throw new Error("invalid sandbox output");
    consume(bytes);
    return { accepted: true };
  }

  async exec(
    endpoints: SandboxEndpointSession, endpoint: AgentEndpoint,
    command: string, cwd: string, options: TerminalExecOptions,
  ): Promise<TerminalExecResult> {
    const id = randomUUID();
    const evidence = { execution_id: id, remote_run_dir: "" };
    const request = endpoints.currentRequest;
    const current = await request;
    if (!request || !current || !("agent" in current) || current.sandboxId !== endpoint.sandboxId ||
        current.workspacePath !== endpoint.workspacePath) {
      throw new SandboxTerminalExecutionError("Sandbox endpoint has changed. Command not started.", {
        ...evidence, phase: "preparing", started: false, stopped: true, error_code: "stale_sandbox_endpoint",
      });
    }
    options.signal?.throwIfAborted();
    const timeout = Math.ceil(options.timeout && options.timeout > 0 ? options.timeout : 300);
    if (!Number.isFinite(timeout) || timeout > 3600) {
      throw new SandboxTerminalExecutionError("Command not started. Use a sandbox timeout of at most 3600 seconds.", {
        ...evidence, phase: "preparing", started: false, stopped: true, error_code: "invalid_timeout",
      });
    }
    if (command.includes("\0") || Buffer.byteLength(command) >= 128 * 1024) {
      throw new Error("Command not started. Bash arguments must be under 128 KiB and contain no NUL. Write a script and execute it by path.");
    }
    const env: Record<string, string> = {};
    for (const [name, value] of Object.entries(options.env ?? {})) {
      if (value === undefined) continue;
      if (!/^[A-Za-z_][A-Za-z0-9_]*$/.test(name) || value.includes("\0")) {
        throw new Error("invalid process environment");
      }
      env[name] = value;
    }
    const params = { sandbox_id: endpoint.sandboxId, execution_id: id, command, cwd, env, timeout };
    if (Buffer.byteLength(JSON.stringify(params)) > MAX_FRAME_BYTES - 256) {
      throw new Error("sandbox command exceeds the RPC size limit. Write a script and execute it by path.");
    }
    const deadline = AbortSignal.timeout((timeout + 10) * 1000);
    const signal = options.signal ? AbortSignal.any([options.signal, deadline]) : deadline;
    const started = performance.now();
    const timings = () => ({ sandbox_exec: Math.round(performance.now() - started) });
    let code: unknown;
    this.outputs.set(id, options.onData);
    try {
      const reply = await this.peer.request("sandbox.exec", params, signal);
      if (isRecord(reply)) {
        code = reply.error_code;
        if (!code && typeof reply.exit_code === "number" && Number.isSafeInteger(reply.exit_code)) {
          return {
            exitCode: reply.exit_code,
            execution: { ...evidence, phase: "finished", started: true, stopped: true, timings_ms: timings() },
          };
        }
      }
    } catch (error) {
      code = isRecord(error) ? error.code : undefined;
    } finally {
      this.outputs.delete(id);
    }
    const failure = { ...evidence, timings_ms: timings() };
    if (code === "stale_sandbox_endpoint" || code === "preparation_failed") {
      endpoints.invalidate(request);
      throw new SandboxTerminalExecutionError(`Sandbox command not started (${code}).`, {
        ...failure, phase: "preparing", started: false, stopped: true, error_code: code,
      });
    }
    // A server-side deadline is acknowledged, unlike a lost RPC or local cancellation.
    if (code === "execution_timeout") {
      throw new SandboxTerminalExecutionError(
        `Sandbox command timed out after ${timeout}s. It may still be running. Check outputs and platform receipts before retrying.`,
        { ...failure, phase: "observing", started: true, stopped: false, error_code: code },
      );
    }
    const reason = options.signal?.aborted ? "aborted"
      : code === "connection_lost" ? "connection_lost" : "execution_unconfirmed";
    if (reason === "aborted") {
      endpoints.replaceSandbox(request, endpoint.sandboxId);
    } else {
      // A lost acknowledgement can leave the command running on the original sandbox.
      endpoints.invalidate(request);
    }
    if (signal.aborted) {
      void this.peer.request("sandbox.cancel", { execution_id: id }, AbortSignal.timeout(5000)).catch(() => {});
    }
    const detail = deadline.aborted ? "RPC deadline expired without an acknowledgement. " : "";
    throw new SandboxTerminalExecutionError(`${detail}Sandbox command outcome unconfirmed (${reason}). Do not replay.`, {
      ...failure, phase: "observing", started: true, stopped: false, error_code: reason,
    });
  }
}

function quote(value: string): string {
  return `'${value.replace(/'/g, "'\\''")}'`;
}

export async function readAgentFile(
  endpoints: SandboxEndpointSession, endpoint: AgentEndpoint, path: string, limit: number, signal?: AbortSignal,
): Promise<Buffer> {
  const chunks: Buffer[] = [];
  let size = 0;
  const command = `head -c ${limit + 1} < ${quote(path)} 2>/dev/null`;
  const result = await endpoint.agent.exec(endpoints, endpoint, command, endpoint.workspacePath, {
    signal,
    onData: (bytes) => {
      size += bytes.length;
      if (size <= limit) chunks.push(bytes);
    },
  });
  if (result.exitCode !== 0) throw new Error(`sandbox read failed (${result.exitCode}): ${path}`);
  if (size > limit) throw new Error("file exceeds size limit");
  return Buffer.concat(chunks);
}

const WRITE_CHUNK = `import base64, sys
from pathlib import Path
path, token, offset, data, last = sys.argv[1:]
target = Path(path)
target.parent.mkdir(parents=True, exist_ok=True)
temp = target.with_name(".pi-write-" + token)
try:
    with temp.open("xb" if offset == "0" else "ab") as out:
        if out.tell() != int(offset):
            raise ValueError("Incomplete upload")
        out.write(base64.b64decode(data, validate=True))
    if last == "1":
        temp.replace(target)
except Exception:
    temp.unlink(missing_ok=True)
    raise`;

export async function writeAgentFile(
  endpoints: SandboxEndpointSession, endpoint: AgentEndpoint, path: string, body: Buffer, signal?: AbortSignal,
): Promise<void> {
  const token = randomUUID();
  for (let start = 0; start < Math.max(1, body.length); start += WRITE_CHUNK_BYTES) {
    const end = start + WRITE_CHUNK_BYTES;
    const args = [WRITE_CHUNK, path, token, String(start), body.subarray(start, end).toString("base64"),
      end >= body.length ? "1" : "0"];
    const command = "python3 -I -c " + args.map(quote).join(" ");
    const result = await endpoint.agent.exec(endpoints, endpoint, command, endpoint.workspacePath, {
      signal, onData: () => undefined,
    });
    if (result.exitCode !== 0) throw new Error(`sandbox write failed (${result.exitCode}): ${path}`);
  }
}
