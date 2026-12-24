import { readFile } from "node:fs/promises";
import { posix } from "node:path";
import { setTimeout as delay } from "node:timers/promises";

import type {
  EditOperations,
  ReadOperations,
  WriteOperations,
} from "@earendil-works/pi-coding-agent";

import { readAgentFile, writeAgentFile, type AgentSandbox } from "./sandbox-agent.js";
import type { SandboxReadMirror } from "./sandbox-paths.js";
import { ActorRequestError, actorFileUrl, actorRequest, runActorCommand } from "./sandbox-actor.js";
import { type JsonObject } from "./protocol.js";
import { bounded } from "./terminal-channel.js";

/** Endpoint bundle handed to the runner by the control plane on demand. */
interface EndpointBase {
  baseUrl: string;
  sandboxId: string;
  /** Sandbox-side conversation root. */
  workspacePath: string;
  /** Sandbox-side Storage mount root, addressed by its absolute path. */
  storagePath: string;
}

export interface AgentEndpoint extends EndpointBase {
  agent: AgentSandbox;
  idlePauseSeconds?: number;
}

export interface ActorEndpoint extends EndpointBase {
  actorTarget: string;
}

export interface PlatformEndpoint extends EndpointBase {
  /** Cluster-direct base URL; the portal domain does not proxy WebSocket. */
  wsBaseUrl: string;
  apiKey: string;
  cluster?: string;
}

export type SandboxEndpoint = AgentEndpoint | ActorEndpoint | PlatformEndpoint;

export interface SandboxEndpointRequest {
  /** Re-read the sandbox instead of returning the control plane's cached one. */
  refresh: boolean;
  /** Replace the current sandbox after an execution may still be running. */
  replace?: boolean;
  replaceSandboxId?: string;
}

export type SandboxEndpointProvider = (
  request: SandboxEndpointRequest,
) => Promise<SandboxEndpoint>;

/**
 * Session-scoped endpoint bundle.
 *
 * The control plane owns sandbox lifecycle, so a bundle this runner holds goes
 * stale while the runner keeps serving turns: the container can be rebuilt or
 * re-keyed between two calls. Marking the bundle invalid makes the next resolve
 * ask for the sandbox again instead of replaying a dead endpoint forever.
 */
export class SandboxEndpointSession {
  private cached: Promise<SandboxEndpoint> | undefined;
  private next: SandboxEndpointRequest = { refresh: false };
  private expiresAt = Infinity;
  private agentId?: string;

  constructor(private readonly provider: SandboxEndpointProvider) {}

  get currentRequest(): Promise<SandboxEndpoint> | undefined {
    return this.cached;
  }

  resolve(): Promise<SandboxEndpoint> {
    const start = performance.now();
    if (this.cached && start < this.expiresAt) return this.cached;
    const options = this.next;
    const requested = this.provider(options);
    this.next = { refresh: false };
    this.cached = requested;
    this.expiresAt = Infinity;
    requested.then(endpoint => {
      if (this.cached !== requested || !("agent" in endpoint)) return;
      this.agentId = endpoint.sandboxId;
      if (endpoint.idlePauseSeconds && endpoint.idlePauseSeconds > 0) {
        // Allow for dispatch latency before the control plane may pause this sandbox.
        const ttl = endpoint.idlePauseSeconds * 1000;
        this.expiresAt = start + ttl - Math.min(1000, ttl / 10);
      }
    }, () => {
      if (this.cached !== requested) return;
      this.cached = undefined;
      // Only a replacement scoped to the original sandbox is safe to retry.
      if (options.replaceSandboxId) this.next = options;
    });
    return requested;
  }

  invalidate(expected?: Promise<SandboxEndpoint>): void {
    if (expected && this.cached && this.cached !== expected) return;
    this.cached = undefined;
    this.next = { ...this.next, refresh: true };
  }

  replaceSandbox(expected?: Promise<SandboxEndpoint>, sandboxId?: string): void {
    // A long command may outlive an endpoint refresh for the same sandbox.
    if (expected && this.cached && this.cached !== expected && !(sandboxId && this.agentId === sandboxId)) return;
    this.cached = undefined;
    this.next = { refresh: true, replace: true, ...(sandboxId ? { replaceSandboxId: sandboxId } : {}) };
  }
}

export const SANDBOX_FILE_MAX_BYTES = 1024 * 1024 * 1024;
const UPLOAD_CHUNK_BYTES = 2 * 1024 * 1024;
const REQUEST_TIMEOUT_MS = 120_000;
/**
 * Budget for the file API's first request in a session.
 *
 * The portal domain is not cluster-direct, so a runner which cannot reach it
 * has to learn that from one short request instead of spending the full
 * request budget on every file call. Once a request has answered, later
 * requests use the full budget: a large file read may legitimately outlive
 * the probe.
 *
 * Kept short because the client retries this budget while the portal is
 * unproven, and every retry is time the terminal transport could already be
 * serving the call.
 */
export const SANDBOX_FILE_PROBE_TIMEOUT_MS = 5_000;

export class SandboxFileError extends Error {
  constructor(
    message: string,
    readonly status: number | undefined = undefined,
    options?: ErrorOptions,
  ) {
    super(message, options);
    this.name = "SandboxFileError";
  }
}

export interface SandboxFileClientOptions {
  /** See {@link SANDBOX_FILE_PROBE_TIMEOUT_MS}. */
  probeTimeoutMs?: number;
}

/** Thin HTTP client for the sandbox file API (read / chunked write / delete). */
export class SandboxFileClient {
  private portalProven = false;

  constructor(
    private readonly endpoints: SandboxEndpointSession,
    private readonly options: SandboxFileClientOptions = {},
  ) {}

  async read(path: string, limit = SANDBOX_FILE_MAX_BYTES, signal?: AbortSignal): Promise<Buffer> {
    return this.withEndpoint(async (endpoint) => {
      if ("agent" in endpoint) return readAgentFile(this.endpoints, endpoint, path, limit, signal);
      if ("actorTarget" in endpoint) {
        const url = actorFileUrl(endpoint, path);
        const response = await this.actorFetch(endpoint, url, { signal });
        return this.bytes("GET", url, response, limit);
      }
      const url = this.url(endpoint, `/sandboxes/${endpoint.sandboxId}/files/read`);
      url.searchParams.set("path", path);
      return this.bytes("GET", url, await this.fetch(endpoint, url, { signal }), limit);
    }, signal);
  }

  async access(path: string, signal?: AbortSignal): Promise<void> {
    await this.read(path, undefined, signal);
  }

  async write(path: string, content: string | Buffer, signal?: AbortSignal): Promise<void> {
    const body = typeof content === "string" ? Buffer.from(content, "utf8") : content;
    await this.withEndpoint((endpoint) => this.upload(endpoint, path, body, signal), signal);
  }

  private async upload(
    endpoint: SandboxEndpoint,
    path: string,
    body: Buffer,
    signal?: AbortSignal,
  ): Promise<void> {
    if ("agent" in endpoint) return writeAgentFile(this.endpoints, endpoint, path, body, signal);
    if ("actorTarget" in endpoint) {
      const url = actorFileUrl(endpoint, path);
      const put = () => this.putActorFile(endpoint, url, body, signal);
      try {
        await put();
      } catch (error) {
        if (!(error instanceof SandboxFileError) || error.status !== 404) throw error;
        const result = await runActorCommand(endpoint, ["mkdir", "-p", "--", posix.dirname(path)], endpoint.workspacePath, {
          signal, onData: () => undefined,
        });
        if (result.exitCode !== 0) throw new Error("could not create sandbox file directory");
        await put();
      }
      return;
    }
    const base = this.url(endpoint, `/sandboxes/${endpoint.sandboxId}/files/chunks`);
    const totalChunks = Math.max(1, Math.ceil(body.byteLength / UPLOAD_CHUNK_BYTES));
    const init = new URL(`${base}/init`);
    init.searchParams.set("total_size", String(body.byteLength));
    init.searchParams.set("total_chunks", String(totalChunks));
    const initialized = await this.json(
      "POST", init,
      await this.fetch(endpoint, init, { method: "POST", signal }),
    );
    const uploadId = readString(initialized, "upload_id");
    try {
      for (let index = 0; index < totalChunks; index += 1) {
        const chunk = body.subarray(
          index * UPLOAD_CHUNK_BYTES,
          (index + 1) * UPLOAD_CHUNK_BYTES,
        );
        const part = new URL(`${base}/${encodeURIComponent(uploadId)}/part`);
        part.searchParams.set("chunk_index", String(index));
        await this.fetch(endpoint, part, {
          method: "PUT",
          body: new Uint8Array(chunk),
          signal,
          // The body length is left to fetch: the runner imports the Pi
          // packages, whose undici installs a dispatcher that rejects an
          // explicitly set Content-Length on a byte-array body.
          headers: { "Content-Type": "application/octet-stream" },
        });
      }
      const complete = new URL(`${base}/${encodeURIComponent(uploadId)}/complete`);
      complete.searchParams.set("path", path);
      complete.searchParams.set("total_chunks", String(totalChunks));
      await this.fetch(endpoint, complete, { method: "POST", signal });
    } catch (error) {
      await this.fetch(endpoint, new URL(`${base}/${encodeURIComponent(uploadId)}`), {
        method: "DELETE",
        signal,
      }).catch(() => undefined);
      throw error;
    }
  }

  private async actorFetch(endpoint: ActorEndpoint, url: URL, init: RequestInit): Promise<Response> {
    try {
      return await actorRequest(endpoint, url, init);
    } catch (error) {
      init.signal?.throwIfAborted();
      if (error instanceof ActorRequestError) {
        throw new SandboxFileError(error.message, error.status, { cause: error });
      }
      throw transportError(init.method ?? "GET", url, error);
    }
  }

  private async putActorFile(endpoint: ActorEndpoint, url: URL, body: Buffer, signal?: AbortSignal): Promise<void> {
    try {
      await this.actorFetch(endpoint, url, { method: "PUT", body: new Uint8Array(body), signal });
    } catch (error) {
      if (signal?.aborted || !isTransportFailure(error)) throw error;
      // A lost response may follow a successful PUT. Confirm the bytes before replaying it.
      try {
        const response = await this.actorFetch(endpoint, url, { signal });
        if ((await this.bytes("GET", url, response, body.byteLength)).equals(body)) return;
      } catch (observationError) {
        signal?.throwIfAborted();
        if (observationError instanceof SandboxFileError && observationError.status !== undefined &&
            observationError.status < 500 && observationError.status !== 404) throw observationError;
      }
      throw error;
    }
  }

  /**
   * Run one call against the current endpoint bundle, escalating one step per
   * failure.
   *
   * A transport failure usually means the network blipped while the bundle was
   * still good, so the same endpoint gets one retry. Only a failure which
   * repeats is treated as a sandbox the control plane has already rebuilt or
   * re-keyed, which is what asking for a fresh bundle repairs. An error the
   * sandbox itself returned is the caller's to handle and never retried.
   */
  private async withEndpoint<T>(
    operation: (endpoint: SandboxEndpoint) => Promise<T>,
    signal?: AbortSignal,
  ): Promise<T> {
    signal?.throwIfAborted();
    const request = this.endpoints.resolve();
    const endpoint = await bounded(request, Infinity, signal);
    try {
      return await operation(endpoint);
    } catch (error) {
      if (signal?.aborted || !isTransportFailure(error)) throw error;
    }
    try {
      return await operation(endpoint);
    } catch (error) {
      if (signal?.aborted || !isTransportFailure(error)) throw error;
    }
    this.endpoints.invalidate(request);
    try {
      return await operation(await bounded(this.endpoints.resolve(), Infinity, signal));
    } catch (error) {
      throw new SandboxFileError(
        `${describeError(error)} (retried with a refreshed sandbox endpoint)`,
        error instanceof SandboxFileError ? error.status : undefined,
        { cause: error },
      );
    }
  }

  private async bytes(method: string, url: URL, response: Response, limit: number): Promise<Buffer> {
    try {
      const reader = response.body?.getReader();
      if (!reader) {
        this.portalProven = true;
        return Buffer.alloc(0);
      }
      const chunks: Buffer[] = [];
      let total = 0;
      try {
        while (true) {
          const { value, done } = await reader.read();
          if (done) break;
          total += value.byteLength;
          if (total > limit) throw new Error("file exceeds size limit");
          chunks.push(Buffer.from(value));
        }
        this.portalProven = true;
        return Buffer.concat(chunks);
      } finally { await reader.cancel(); }
    } catch (error) {
      // A connection that dies mid-body is a transport failure too.
      throw transportError(method, url, error);
    }
  }

  private url(endpoint: SandboxEndpoint, path: string): URL {
    return new URL(`${endpoint.baseUrl.replace(/\/+$/, "")}${path}`);
  }

  private async fetch(
    endpoint: PlatformEndpoint,
    url: URL,
    init: RequestInit = {},
  ): Promise<Response> {
    const headers = new Headers(init.headers);
    headers.set("Authorization", `Bearer ${endpoint.apiKey}`);
    headers.set("Accept", "application/json");
    if (endpoint.cluster) headers.set("X-Cluster", endpoint.cluster);
    let response: Response;
    try {
      const timeoutMs = this.portalProven
        ? REQUEST_TIMEOUT_MS
        : (this.options.probeTimeoutMs ?? REQUEST_TIMEOUT_MS);
      const requestSignal = init.signal
        ? AbortSignal.any([AbortSignal.timeout(timeoutMs), init.signal])
        : AbortSignal.timeout(timeoutMs);
      response = await fetch(url, {
        ...init,
        headers,
        signal: requestSignal,
      });
    } catch (error) {
      throw transportError(init.method ?? "GET", url, error);
    }
    if (!response.ok) {
      const detail = await response.text().catch(() => "");
      this.portalProven = true;
      throw new SandboxFileError(
        `sandbox file request failed: ${init.method ?? "GET"} ${url.pathname} ` +
          `-> ${response.status}${detail ? ` ${detail.slice(0, 300)}` : ""}`,
        response.status,
      );
    }
    return response;
  }

  private async json(method: string, url: URL, response: Response): Promise<Record<string, unknown>> {
    let text: string;
    try {
      text = await response.text();
    } catch (error) {
      throw transportError(method, url, error);
    }
    this.portalProven = true;
    const payload: unknown = JSON.parse(text);
    if (!isRecord(payload)) throw new SandboxFileError("sandbox file response is not an object");
    const data = isRecord(payload.data) ? payload.data : payload;
    return data;
  }
}

/**
 * How long one file API failure keeps the client on the terminal transport.
 *
 * A portal the runner cannot reach must not cost every call its own timeout,
 * but one blip must not pin the whole session to the slow transport either:
 * the terminal pays an acknowledged round trip per staging burst where the
 * file API pays one request for the same bytes. After this cooldown the client
 * probes the file API again and drops the fallback as soon as it answers.
 */
const FILE_API_RETRY_MS = 30_000;

export interface FallbackSandboxFileClientOptions {
  /** See {@link FILE_API_RETRY_MS}. */
  retryFileApiMs?: number;
  endpoints?: SandboxEndpointSession;
}

export function isWorkflowPlan(path: string): boolean {
  return path === "public_data/workflowPLAN.json" || path.endsWith("/public_data/workflowPLAN.json");
}

/**
 * File API first, terminal transport as the fallback.
 *
 * The file API is the cheap path when the runner can reach the portal: a read
 * is one HTTP request and a write is three, while the terminal transport pays
 * a command round trip per staging burst for the same bytes. A transport
 * failure switches the session to the terminal transport, and the client
 * re-probes the file API after {@link FILE_API_RETRY_MS}.
 */
export class FallbackSandboxFileClient implements SandboxFileClientLike {
  private readonly retryFileApiMs: number;
  private terminalOnlyUntil = 0;

  constructor(
    private readonly fileApi: SandboxFileClientLike,
    private readonly terminal: SandboxFileClientLike,
    private readonly options: FallbackSandboxFileClientOptions = {},
  ) {
    this.retryFileApiMs = options.retryFileApiMs ?? FILE_API_RETRY_MS;
  }

  read(path: string, limit?: number, signal?: AbortSignal): Promise<Buffer> {
    return this.use(path, signal, (client) => client.read(path, limit, signal));
  }

  access(path: string, signal?: AbortSignal): Promise<void> {
    return this.use(path, signal, (client) => client.access(path, signal));
  }

  write(path: string, content: string | Buffer, signal?: AbortSignal): Promise<void> {
    return this.use(path, signal, (client) => client.write(path, content, signal));
  }

  private async use<T>(
    path: string, signal: AbortSignal | undefined, run: (client: SandboxFileClientLike) => Promise<T>,
  ): Promise<T> {
    signal?.throwIfAborted();
    const endpoint = this.options.endpoints && await bounded(this.options.endpoints.resolve(), Infinity, signal);
    if (endpoint && "agent" in endpoint) return run(this.fileApi);
    const actor = endpoint && "actorTarget" in endpoint;
    if (this.terminalOnlyUntil > Date.now() || isWorkflowPlan(path) && !actor) return run(this.terminal);
    try {
      const result = await run(this.fileApi);
      this.terminalOnlyUntil = 0;
      return result;
    } catch (error) {
      if (signal?.aborted || !isFileApiUnavailable(error)) throw error;
      this.terminalOnlyUntil = Date.now() + this.retryFileApiMs;
      return run(this.terminal);
    }
  }
}

/** A file API failure which the terminal transport can answer instead. */
function isFileApiUnavailable(error: unknown): boolean {
  return error instanceof SandboxFileError
    && (error.status === undefined || error.status >= 500);
}

/**
 * undici reports every transport failure as a bare "fetch failed" and keeps the
 * actionable detail (TLS, DNS, reset socket) in `cause`.
 */
function transportError(method: string, url: URL, error: unknown): SandboxFileError {
  return new SandboxFileError(
    `sandbox file request failed: ${method} ${url.pathname} -> ${describeErrorChain(error)}`,
    undefined,
    { cause: error },
  );
}

function describeError(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

/** A failure which never reached the sandbox, so the bundle may still be good. */
function isTransportFailure(error: unknown): boolean {
  return error instanceof SandboxFileError && error.status === undefined;
}

export function describeErrorChain(error: unknown): string {
  const parts: string[] = [];
  let current: unknown = error;
  while (current !== null && current !== undefined && parts.length < 5) {
    if (!(current instanceof Error)) {
      parts.push(String(current));
      break;
    }
    const code = "code" in current && typeof current.code === "string" ? current.code : "";
    parts.push(code ? `${current.message} [${code}]` : current.message);
    current = current.cause;
  }
  return parts.join(" <- ") || String(error);
}

function readString(value: Record<string, unknown>, key: string): string {
  const item = value[key];
  if (typeof item !== "string" || !item) {
    throw new SandboxFileError(`sandbox file response is missing ${key}`);
  }
  return item;
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return value !== null && typeof value === "object" && !Array.isArray(value);
}

const IMAGE_MAGIC: Array<{ mimeType: string; matches: (buffer: Buffer) => boolean }> = [
  { mimeType: "image/png", matches: (b) => b.subarray(0, 8).equals(PNG_MAGIC) },
  { mimeType: "image/jpeg", matches: (b) => b[0] === 0xff && b[1] === 0xd8 && b[2] === 0xff },
  { mimeType: "image/gif", matches: (b) => b.subarray(0, 6).toString("ascii").match(/^GIF8[79]a$/) !== null },
  { mimeType: "image/webp", matches: (b) => b.subarray(0, 4).toString("ascii") === "RIFF" && b.subarray(8, 12).toString("ascii") === "WEBP" },
  { mimeType: "image/bmp", matches: (b) => b[0] === 0x42 && b[1] === 0x4d },
];
const PNG_MAGIC = Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]);

export function detectImageMimeType(buffer: Buffer): string | undefined {
  return IMAGE_MAGIC.find((candidate) => candidate.matches(buffer))?.mimeType;
}

type ValidatePlan = (content: string, taskUpdate?: JsonObject) => Promise<unknown>;

// Pi serializes file mutations for the same path. Read the current ledger inside
// that queue, and never let a compact update reach storage as a replacement.
export async function resolvePlanWrite(
  content: string, readCurrent: () => Promise<Buffer>, validate?: ValidatePlan,
): Promise<string> {
  let input: unknown;
  try { input = JSON.parse(content); }
  catch { throw new Error("The workflow plan is incomplete or invalid JSON. Use a compact task_update or a precise edit."); }
  if (isRecord(input) && "task_update" in input) {
    if (!validate || !isRecord(input.task_update) || Object.keys(input).length !== 1) {
      throw new Error("Provide only a task_update object for an initialized workflow plan.");
    }
    // Only a definite missing path permits creation. A timeout, permission
    // error, generic 404 or empty file must never reset an existing ledger.
    const original = await readCurrent().catch((error: unknown) => {
      if (error instanceof Error && "code" in error && error.code === "ENOENT") return undefined;
      throw error;
    });
    if (original?.length === 0) throw new Error("Empty workflow plan. Inspect before repairing.");
    if (original && original.length > 1024 * 1024) throw new Error("Workflow plan exceeds 1 MiB");
    const result = await validate(original?.toString("utf8") ?? "", input.task_update as JsonObject);
    if (!isRecord(result) || typeof result.content !== "string" || !result.content) {
      throw new Error("No validated workflow plan returned. The ledger was not changed.");
    }
    return result.content;
  }
  await validate?.(content);
  return content;
}

export interface SandboxFileOperations {
  read: ReadOperations;
  write: WriteOperations;
  edit: EditOperations;
}

/**
 * The file surface both transports implement.
 *
 * `SandboxFileClient` reaches the file API over HTTP; the terminal transport
 * reaches the same sandbox over the cluster-direct WebSocket. Pi's file tools
 * only need these three calls.
 */
export interface SandboxFileClientLike {
  read(path: string, limit?: number, signal?: AbortSignal): Promise<Buffer>;
  access(path: string, signal?: AbortSignal): Promise<void>;
  write(path: string, content: string | Buffer, signal?: AbortSignal): Promise<void>;
}

/**
 * Pi file operations backed by a sandbox file transport.
 *
 * The read tool asks for the MIME type before reading the bytes, so the probe
 * keeps the last fetched buffer and lets `readFile` reuse it: one transport
 * round trip per read instead of two.
 */
export function createSandboxFileOperations(
  client: SandboxFileClientLike,
  mirror?: SandboxReadMirror,
  signal?: AbortSignal,
  validatePlan?: ValidatePlan,
): SandboxFileOperations {
  let cached: { path: string; buffer: Buffer } | undefined;
  const readBytes = async (path: string): Promise<Buffer> => {
    const host = mirror?.resolveHost(path);
    if (host !== undefined) {
      const buffer = await readMirroredFile(host).catch((error: unknown) => {
        if (isMissingFile(error)) return undefined;
        throw error;
      });
      if (buffer !== undefined) return buffer;
      // The sandbox copies are uploaded from these roots, so a host miss means
      // the resource is absent. Handing the host path to the file API would
      // only ask the sandbox to read a path that exists on neither side.
      throw missingResource(mirror?.resolveHostAlias(host) ?? host);
    }
    return client.read(path, undefined, signal);
  };
  const read = async (path: string): Promise<Buffer> => {
    if (cached?.path === path) {
      const buffer = cached.buffer;
      cached = undefined;
      return buffer;
    }
    return readBytes(path);
  };
  // The read and edit tools both probe before they read, so priming the cache
  // lets the read that follows reuse the probe's bytes instead of paying a
  // second transport round trip for the same file.
  const primeRead = async (path: string): Promise<void> => {
    cached = { path, buffer: await readBytes(path) };
  };
  const writeFile = async (path: string, content: string): Promise<void> => {
    const isPlan = isWorkflowPlan(path);
    if (isPlan) {
      content = await resolvePlanWrite(content, () => client.read(path, 1024 * 1024 + 1, signal), validatePlan);
    }
    signal?.throwIfAborted();
    await client.write(path, content, signal);
    if (!isPlan) return;
    const expected = Buffer.from(content);
    for (const waitMs of [0, 250, 1000]) {
      if (waitMs) await delay(waitMs, undefined, { signal });
      if ((await client.read(path, undefined, signal)).equals(expected)) return;
    }
    throw new Error("The saved workflow plan differs from the requested content. Verify the workspace file before continuing.");
  };
  return {
    read: {
      readFile: read,
      access: primeRead,
      detectImageMimeType: async (path) => {
        const buffer = cached?.path === path ? cached.buffer : await readBytes(path);
        cached = { path, buffer };
        return detectImageMimeType(buffer);
      },
    },
    write: {
      writeFile,
      // Both transports create parent directories for a write, so the explicit
      // mkdir the write tool issues before writing is already covered.
      mkdir: async () => undefined,
    },
    edit: {
      readFile: read,
      writeFile,
      access: primeRead,
    },
  };
}

/** Read a file the runner already holds, under the file API's size limit. */
async function readMirroredFile(path: string): Promise<Buffer> {
  const buffer = await readFile(path);
  if (buffer.byteLength > SANDBOX_FILE_MAX_BYTES) {
    throw new Error("file exceeds size limit");
  }
  return buffer;
}

function isMissingFile(error: unknown): boolean {
  const code =
    error instanceof Error && "code" in error
      ? (error as { code?: unknown }).code
      : undefined;
  return code === "ENOENT" || code === "ENOTDIR";
}

function missingResource(alias: string): Error {
  return new Error(`File not found: ${alias}`);
}
