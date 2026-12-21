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
    const request = endpoints.currentRequest;
    const current = await request;
    if (!request || !current || !("agent" in current) || current.sandboxId !== endpoint.sandboxId ||
        current.workspacePath !== endpoint.workspacePath) {
      throw new Error("sandbox endpoint has changed");
    }
    options.signal?.throwIfAborted();
    const timeout = Math.ceil(options.timeout && options.timeout > 0 ? options.timeout : 300);
    if (timeout > 3600) throw new Error("sandbox timeout exceeds 3600 seconds");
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
    const id = randomUUID();
    const params = { sandbox_id: endpoint.sandboxId, execution_id: id, command, cwd, env, timeout };
    if (Buffer.byteLength(JSON.stringify(params)) > MAX_FRAME_BYTES - 256) {
      throw new Error("sandbox command exceeds the RPC size limit. Write a script and execute it by path.");
    }
    const deadline = AbortSignal.timeout((timeout + 10) * 1000);
    const signal = options.signal ? AbortSignal.any([options.signal, deadline]) : deadline;
    const evidence = { execution_id: id, remote_run_dir: "", started: true };
    const started = performance.now();
    const timings = () => ({ sandbox_exec: Math.round(performance.now() - started) });
    let timedOut = false;
    this.outputs.set(id, options.onData);
    try {
      const reply = await this.peer.request("sandbox.exec", params, signal);
      timedOut = isRecord(reply) && reply.error_code === "execution_timeout";
      if (!isRecord(reply) || typeof reply.exit_code !== "number" || !Number.isSafeInteger(reply.exit_code)) {
        throw new Error("missing sandbox exit code");
      }
      return { exitCode: reply.exit_code, execution: { ...evidence, phase: "finished", stopped: true, timings_ms: timings() } };
    } catch {
      // The SDK may have dispatched the command even if its reply never arrived.
      endpoints.replaceSandbox(request, endpoint.sandboxId);
      if (signal.aborted) {
        void this.peer.request("sandbox.cancel", { execution_id: id }, AbortSignal.timeout(5000)).catch(() => {});
      }
      const reason = options.signal?.aborted ? "aborted" : timedOut || deadline.aborted ? "execution_timeout" : "connection_lost";
      const message = reason === "execution_timeout"
        ? `Sandbox command exceeded its ${timeout}s limit. Check outputs and platform receipts before deciding whether to retry.`
        : "Sandbox command outcome unconfirmed.";
      throw new SandboxTerminalExecutionError(`${message} (${reason}). Do not replay.`, {
        ...evidence, phase: "observing", stopped: false, error_code: reason, timings_ms: timings(),
      });
    } finally {
      this.outputs.delete(id);
    }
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
