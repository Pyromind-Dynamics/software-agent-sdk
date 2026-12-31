import { randomUUID } from "node:crypto";
import { quote } from "shell-quote";
import { open, readdir, realpath, stat, unlink } from "node:fs/promises";
import { homedir } from "node:os";
import {
  delimiter,
  basename,
  dirname,
  parse,
  resolve,
  sep,
} from "node:path";
import { fileURLToPath } from "node:url";
import {
  SandboxManager,
  type SandboxRuntimeConfig,
} from "@anthropic-ai/sandbox-runtime";
import {
  createLocalBashOperations,
  type BashOperations,
} from "@earendil-works/pi-coding-agent";
import { inside, privatePiDirectory, WorkspaceAccessPolicy } from "./workspace-policy.js";
import { ToolCoordinator } from "./tool-coordinator.js";

interface SandboxController {
  checkDependencies(ripgrepConfig?: { command: string; args?: string[] }): boolean;
  initialize(config: SandboxRuntimeConfig): Promise<void>;
  isSandboxingEnabled(): boolean;
  updateConfig(config: SandboxRuntimeConfig): void;
  wrapWithSandbox(
    command: string,
    binShell?: string,
    customConfig?: Partial<SandboxRuntimeConfig>,
    abortSignal?: AbortSignal,
  ): Promise<string>;
}

interface WorkspaceSandboxDependencies {
  controller?: SandboxController;
  localOperations?: BashOperations;
  userHome?: string;
  runtimeReadRoots?: string[];
  runtimeReadRootsForEnvironment?: (environment?: NodeJS.ProcessEnv) => Promise<string[]>;
  allowedNetworkDomains?: (environment?: NodeJS.ProcessEnv) => string[];
  resourceLimits?: ResourceLimitsConfig;
}

const OH_SANDBOX_VMEM_LIMIT_ENV = "OH_SANDBOX_VMEM_LIMIT";
const DEFAULT_SANDBOX_VMEM_LIMIT = "500M";
const OH_SANDBOX_NPROC_LIMIT_ENV = "OH_SANDBOX_NPROC_LIMIT";
const DEFAULT_SANDBOX_NPROC_LIMIT = 2;

export interface ResourceLimitsConfig {
  memoryLimitBytes: number;
  nprocLimit: number;
}

export type PiTerminalBackend = "os-sandbox" | "sandbox";

/**
 * Per-command address-space cap in KiB (RLIMIT_AS for `ulimit -v`).
 *
 * RLIMIT_AS is a process-level soft limit
 * inherited by every forked command, so one runaway sandbox command cannot
 * exhaust the shared pod. Linux only — on macOS the shell address space is
 * huge by design and `ulimit -v` kills bash outright.
 */
export function sandboxVmemKb(memoryLimitBytes?: number): number | null {
  if (process.platform !== "linux") return null;
  if (memoryLimitBytes !== undefined) {
    if (!Number.isInteger(memoryLimitBytes) || memoryLimitBytes <= 0) {
      return null;
    }
    return Math.floor(memoryLimitBytes / 1024);
  }
  const raw = (process.env[OH_SANDBOX_VMEM_LIMIT_ENV] ?? DEFAULT_SANDBOX_VMEM_LIMIT)
    .trim();
  const match = /^(\d+)\s*([kmg]?)/i.exec(raw);
  if (!match) return null;
  const multiplier = { "": 1, k: 1024, m: 1024 ** 2, g: 1024 ** 3 } as
    Record<string, number>;
  const bytes = Number(match[1]) * multiplier[match[2].toLowerCase()];
  if (!Number.isFinite(bytes) || bytes <= 0) return null;
  return Math.floor(bytes / 1024);
}

export function sandboxNprocLimit(nprocLimit?: number): number | null {
  if (process.platform !== "linux") return null;
  if (nprocLimit !== undefined) return nprocLimit;
  const raw = (process.env[OH_SANDBOX_NPROC_LIMIT_ENV] ?? DEFAULT_SANDBOX_NPROC_LIMIT)
    .toString()
    .trim();
  const limit = Number(raw);
  return Number.isInteger(limit) && limit >= 2 ? limit : null;
}

function commandWithResourceCaps(
  command: string,
  limits?: ResourceLimitsConfig,
): string {
  const vmemKb = sandboxVmemKb(limits?.memoryLimitBytes);
  const nprocLimit = sandboxNprocLimit(limits?.nprocLimit);
  if (vmemKb === null && nprocLimit === null) return command;
  const nprocGuard = nprocLimit === null ? "" : [
    "map=$(awk 'NR==1{print $3}' /proc/self/uid_map);",
    `[ \"$map\" != \"4294967295\" ]`,
    `&& ulimit -u ${nprocLimit} 2>/dev/null; `,
  ].join(" ");
  const vmemGuard = vmemKb === null
    ? ""
    : `ulimit -v ${vmemKb} 2>/dev/null; `;
  return `${nprocGuard}${vmemGuard}${command}`;
}

interface WorkspaceSandboxHandle {
  operations: BashOperations;
  initialize(): Promise<void>;
}

export async function createWorkspaceBashOperations(
  backend: PiTerminalBackend,
  policy: WorkspaceAccessPolicy,
  dependencies: WorkspaceSandboxDependencies = {},
): Promise<BashOperations> {
  if (backend !== "os-sandbox") {
    throw new Error("WORKSPACE_SANDBOX_UNAVAILABLE: os-sandbox is required");
  }
  const sandbox = createWorkspaceSandbox(policy, dependencies);
  await sandbox.initialize();
  return sandbox.operations;
}

export function createWorkspaceSandboxedBashOperations(
  policy: WorkspaceAccessPolicy,
  dependencies: WorkspaceSandboxDependencies = {},
): BashOperations {
  return createWorkspaceSandbox(policy, dependencies).operations;
}

// sandbox-runtime embeds its full macOS policy in argv, repeating the
// command's log tag on each rule. Keep the exact policy but pass it via
// sandbox-exec -f when the wrapper approaches the Darwin exec limit.
export function macProfileFileCommand(wrapped: string, command: string, file: string) {
  const marker = " sandbox-exec -p ";
  const start = wrapped.indexOf(marker);
  const suffix = " -c " + quote([command]);
  if (!wrapped.startsWith("env ") || start < 0 || !wrapped.endsWith(suffix)) return;
  const shell = wrapped.lastIndexOf(" ", wrapped.length - suffix.length - 1);
  const argument = wrapped.slice(start + marker.length, shell);
  // Decode only the single argument produced by shell-quote. Never parse
  // or evaluate the command; reject unrecognized encodings and layouts.
  const body = argument.slice(1, -1);
  const profile = argument[0] === '"' ? body.replace(/\\(["\\$`!])/g, "$1") : body;
  if (!profile.startsWith("(version 1)\n") || quote([profile]) !== argument) return;
  return {
    profile,
    wrapped: wrapped.slice(0, start) + " sandbox-exec -f " + quote([file]) + wrapped.slice(shell),
  };
}

function createWorkspaceSandbox(
  policy: WorkspaceAccessPolicy,
  dependencies: WorkspaceSandboxDependencies,
): WorkspaceSandboxHandle {
  const controller = dependencies.controller ?? SandboxManager;
  const localOperations = dependencies.localOperations ?? createLocalBashOperations();
  const userHome = resolve(dependencies.userHome ?? homedir());
  // The proxy reads process-wide config for the entire lifetime of a command.
  const commands = dependencies.allowedNetworkDomains ? new ToolCoordinator() : undefined;
  let initialization: Promise<void> | undefined;

  async function configuration(environment?: NodeJS.ProcessEnv): Promise<SandboxRuntimeConfig> {
    const runtimeReadRoots = [
      ...(dependencies.runtimeReadRoots ?? await configuredRuntimeReadRoots()),
      ...(await dependencies.runtimeReadRootsForEnvironment?.(environment) ?? []),
    ];
    const denyRead = await workspacePolicyDenyPaths(
      policy,
      userHome,
      runtimeReadRoots,
    );
    return {
      network: {
        allowedDomains: dependencies.allowedNetworkDomains?.(environment) ?? [],
        deniedDomains: [],
        allowUnixSockets: [],
        allowLocalBinding: false,
      },
      filesystem: {
        denyRead,
        allowWrite: [...policy.terminalWriteRoots],
        denyWrite: await workspacePolicyDenyWritePaths(
          policy,
          userHome,
        ),
      },
      // sandbox-runtime 0.0.26 incorrectly requires rg on macOS even though
      // only its Linux filesystem implementation invokes it. Naming the
      // default command as an explicit override skips that false-negative;
      // if a future macOS implementation starts using rg, execution still
      // fails closed when the command is unavailable.
      ...(process.platform === "darwin"
        ? { ripgrep: { command: "rg" } }
        : {}),
    };
  }

  async function prepare(environment?: NodeJS.ProcessEnv): Promise<SandboxRuntimeConfig> {
    // Create the directory before enumerating deny rules. Neither agent
    // may read or modify the other command's policy, even concurrently.
    if (process.platform === "darwin") await privatePiDirectory(policy.workspaceRoot, "sandbox-profiles");
    const config = await configuration(environment);
    if (!initialization) {
      initialization = (async () => {
        if (!controller.checkDependencies(config.ripgrep)) {
          const required = process.platform === "linux"
            ? "rg, bwrap, and socat"
            : process.platform === "darwin"
              ? "/usr/bin/sandbox-exec"
              : "Linux or macOS";
          throw new Error(
            `sandbox runtime dependencies are unavailable; required: ${required}`,
          );
        }
        await controller.initialize(config);
        if (!controller.isSandboxingEnabled()) {
          throw new Error("sandbox runtime did not enable isolation");
        }
      })();
    }
    await initialization;
    controller.updateConfig(config);
    return config;
  }

  const execute: BashOperations["exec"] = async (command, cwd, options) => {
    await assertWorkspaceCwd(cwd, policy.workspaceRoot);
    try {
      const config = await prepare(options.env);
      const scopedCommand = config.network.allowedDomains.length > 0
        ? "export NO_PROXY= no_proxy=; " + command : command;
      const capped = commandWithResourceCaps(scopedCommand, dependencies.resourceLimits);
      const wrapped = await wrapWithPrivateTemp(
        controller,
        capped,
        config,
        policy.terminalTempRoot,
        options.signal,
      );
      const run = (script: string) => localOperations.exec(script, policy.workspaceRoot, {
        ...options,
        env: {
          ...options.env,
          TMPDIR: policy.terminalTempRoot,
          TMP: policy.terminalTempRoot,
          TEMP: policy.terminalTempRoot,
        },
      });
      if (process.platform !== "darwin" || Buffer.byteLength(wrapped) < 512 * 1024) return await run(wrapped);
      const file = resolve(policy.workspaceRoot, "pi", "sandbox-profiles", randomUUID() + ".sb");
      const external = macProfileFileCommand(wrapped, capped, file);
      if (!external) return await run(wrapped);
      const handle = await open(file, "wx", 0o600);
      try {
        try {
          await handle.writeFile(external.profile);
        } finally {
          await handle.close();
        }
        return await run(external.wrapped);
      } finally {
        await unlink(file);
      }
    } catch (error) {
      if (
        error instanceof Error
        && (error.message.startsWith("WORKSPACE_")
          || error.message.startsWith("sandboxed command"))
      ) {
        throw error;
      }
      throw sandboxUnavailable(error);
    }
  };
  return {
    async initialize() {
      try {
        await prepare();
      } catch (error) {
        throw sandboxUnavailable(error);
      }
    },
    operations: {
      exec: (...args) => commands
        ? commands.run(args[2].signal, () => execute(...args)) : execute(...args),
    },
  };
}

async function wrapWithPrivateTemp(
  controller: SandboxController,
  command: string,
  config: SandboxRuntimeConfig,
  temporary: string,
  signal?: AbortSignal,
): Promise<string> {
  const previous = process.env.CLAUDE_TMPDIR;
  process.env.CLAUDE_TMPDIR = temporary;
  try {
    return await controller.wrapWithSandbox(
      command,
      undefined,
      config,
      signal,
    );
  } finally {
    if (previous === undefined) {
      delete process.env.CLAUDE_TMPDIR;
    } else {
      process.env.CLAUDE_TMPDIR = previous;
    }
  }
}

async function assertWorkspaceCwd(cwd: string, workspace: string): Promise<void> {
  let canonicalCwd: string;
  try {
    canonicalCwd = await realpath(resolve(cwd));
  } catch {
    throw new Error(
      "WORKSPACE_SCOPE_ERROR: terminal cwd must be an existing conversation root",
    );
  }
  if (canonicalCwd !== workspace) {
    throw new Error(
      "WORKSPACE_SCOPE_ERROR: every terminal call must start at the conversation root",
    );
  }
}

function sandboxUnavailable(error: unknown): Error {
  if (
    error instanceof Error
    && error.message.startsWith("WORKSPACE_SANDBOX_UNAVAILABLE:")
  ) {
    return error;
  }
  const reason = error instanceof Error ? error.message : "unknown error";
  return new Error(`WORKSPACE_SANDBOX_UNAVAILABLE: ${reason}`);
}

/**
 * sandbox-runtime exposes deny-only read rules. Compile the policy's allow
 * roots into deny entries at the three protected boundaries: the user's home,
 * the conversations directory, and the repository that owns skills/knowledge.
 */
export async function workspacePolicyDenyPaths(
  policy: WorkspaceAccessPolicy,
  userHome: string = homedir(),
  runtimeReadRoots: string[] = [],
): Promise<string[]> {
  const canonicalHome = await realpath(resolve(userHome)).catch(() => undefined);
  const allowed = (await existingCanonicalPaths([
    ...policy.terminalReadRoots,
    ...runtimeReadRoots,
  ])).filter((root) => root !== canonicalHome);
  const boundaries = await protectedBoundaries(policy, userHome);
  const denied = new Set<string>();
  for (const boundary of boundaries) {
    for (const path of await denyUnapprovedEntries(boundary, allowed)) {
      denied.add(path);
    }
  }
  return [...denied].sort();
}

/**
 * macOS sandbox-runtime grants its system TMPDIR parent write access. Explicit
 * deny rules keep protected workspace and repository trees closed even when a
 * conversation is created below that directory. Immediate-child globs prevent
 * creating new siblings beside an allowed branch; existing unapproved entries
 * are denied recursively.
 */
export async function workspacePolicyDenyWritePaths(
  policy: WorkspaceAccessPolicy,
  userHome: string = homedir(),
): Promise<string[]> {
  const allowed = policy.terminalWriteRoots;
  const boundaries = await protectedBoundaries(policy, userHome);
  const denied = new Set<string>();
  for (const boundary of boundaries) {
    for (const path of await denyWritesOutsideAllowedRoots(boundary, allowed)) {
      denied.add(path);
    }
  }
  return [...denied].sort();
}

async function protectedBoundaries(
  policy: WorkspaceAccessPolicy,
  userHome: string,
): Promise<string[]> {
  const candidates = [
    resolve(userHome),
    dirname(policy.workspaceRoot),
    resourceBoundary([...policy.readOnlyRoots]),
  ].filter((value): value is string => Boolean(value));
  const existing = await existingCanonicalPaths(candidates);
  const filesystemRoot = parse(policy.workspaceRoot).root;
  return existing
    .filter((boundary) => boundary !== filesystemRoot)
    .filter((boundary, index, values) =>
      !values.some((other, otherIndex) =>
        otherIndex !== index && inside(boundary, other) && boundary !== other
      )
    );
}

async function denyUnapprovedEntries(
  boundary: string,
  allowedRoots: string[],
): Promise<string[]> {
  const denied: string[] = [];

  async function visit(directory: string): Promise<void> {
    for (const entry of await readdir(directory, { withFileTypes: true })) {
      const path = resolve(directory, entry.name);
      if (allowedRoots.some((allowed) => inside(path, allowed))) continue;
      const leadsToAllowed = allowedRoots.some((allowed) => inside(allowed, path));
      if (leadsToAllowed && entry.isDirectory()) {
        await visit(path);
      } else {
        denied.push(path);
      }
    }
  }

  await visit(boundary);
  return denied;
}

async function denyWritesOutsideAllowedRoots(
  boundary: string,
  allowedRoots: readonly string[],
): Promise<string[]> {
  const denied: string[] = [];

  async function visit(directory: string): Promise<void> {
    denied.push(`${directory}${sep}*`);
    for (const entry of await readdir(directory, { withFileTypes: true })) {
      const path = resolve(directory, entry.name);
      if (allowedRoots.some((allowed) => inside(path, allowed))) continue;
      const leadsToAllowed = allowedRoots.some((allowed) => inside(allowed, path));
      if (leadsToAllowed && entry.isDirectory()) {
        await visit(path);
      } else {
        denied.push(path);
      }
    }
  }

  await visit(boundary);
  return denied;
}

function resourceBoundary(readOnlyRoots: string[]): string | undefined {
  if (readOnlyRoots.length === 0) return undefined;
  const candidates = readOnlyRoots.map((root) => {
    const marker = `${sep}.agents${sep}skills${sep}`;
    const index = root.indexOf(marker);
    if (index >= 0) return root.slice(0, index);
    return dirname(root);
  });
  return candidates.reduce((left, right) => commonAncestor(left, right));
}

function commonAncestor(left: string, right: string): string {
  let candidate = resolve(left);
  const target = resolve(right);
  while (!inside(target, candidate)) {
    const parent = dirname(candidate);
    if (parent === candidate) return parent;
    candidate = parent;
  }
  return candidate;
}

export async function configuredRuntimeReadRoots(): Promise<string[]> {
  const pathRoots = (process.env.PATH ?? "")
    .split(delimiter)
    .filter(Boolean)
    .map(runtimeRootForBinDirectory);
  return existingCanonicalPaths([
    ...pathRoots,
    runtimeRootForBinDirectory(dirname(process.execPath)),
    ...["SSL_CERT_FILE", "SSL_CERT_DIR", "NODE_EXTRA_CA_CERTS"]
      .map((name) => process.env[name])
      .filter((value): value is string => Boolean(value)),
    ...piRuntimeReadRoots(),
  ]);
}

/**
 * The pi-runtime installation holds sandbox-runtime's apply-seccomp binary,
 * which the sandboxed command itself must exec inside the bwrap namespace.
 * Compiled deny rules mount tmpfs over unapproved read paths, so without this
 * root the namespace hides the very binary the wrapper then fails to exec
 * (ENOENT, exit 127) — every terminal command would fail.
 */
export function piRuntimeReadRoots(): string[] {
  const configured = process.env.PYROMIND_PI_RUNTIME?.trim();
  if (configured) {
    return [resolve(dirname(dirname(configured)))];
  }
  // Local development layout: <pi-runtime>/src|dist/workspace-sandbox.js
  return [resolve(dirname(dirname(fileURLToPath(import.meta.url))))];
}

function runtimeRootForBinDirectory(path: string): string {
  const directory = resolve(path);
  const parent = dirname(directory);
  const parentName = basename(parent).toLowerCase();
  if (
    basename(directory) === "bin"
    && (parentName === ".venv"
      || parentName === "venv"
      || parentName === "env"
      || parentName.endsWith("-venv")
      || parent.includes(`${sep}.nvm${sep}versions${sep}node${sep}`))
  ) {
    return parent;
  }
  return directory;
}

async function existingCanonicalPaths(paths: string[]): Promise<string[]> {
  const canonical: string[] = [];
  for (const path of paths) {
    try {
      await stat(path);
      const resolved = await realpath(path);
      if (resolved !== parse(resolved).root) canonical.push(resolved);
    } catch {
      // Optional runtime roots may not exist in every image.
    }
  }
  return [...new Set(canonical)];
}
