import { access, lstat, mkdir, readFile, writeFile, open } from "node:fs/promises";
import { constants, mkdirSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, isAbsolute, join, posix, relative, resolve, sep } from "node:path";
import timers from "node:timers/promises";
import {
  type AgentTool,
} from "@earendil-works/pi-agent-core";
import { type ImageContent, type TextContent, type TSchema } from "@earendil-works/pi-ai";
import {
  createEditTool as createCodingEditTool,
  createReadTool as createCodingReadTool,
  createWriteTool as createCodingWriteTool,
} from "@earendil-works/pi-coding-agent";
import { decodeObjectArgument, isRecord, type JsonObject } from "./protocol.js";
import type { JsonlRpcPeer } from "./rpc-peer.js";
import {
  createSandboxFileOperations,
  isWorkflowPlan,
  resolvePlanWrite,
  FallbackSandboxFileClient,
  SANDBOX_FILE_PROBE_TIMEOUT_MS,
  SandboxEndpointSession,
  SandboxFileClient,
  type SandboxEndpointProvider,
} from "./sandbox-operations.js";
import { PROJECT_PLAN_PATH, SandboxPathPolicy, type SandboxReadMirror } from "./sandbox-paths.js";
import {
  LazySandboxTerminalOperations,
  SANDBOX_SCRIPT_CHUNK_CHARS,
  type SandboxTerminalConnector,
  type SandboxTerminalTimeouts,
} from "./sandbox-terminal.js";
import { SandboxTerminalFileClient } from "./sandbox-terminal-files.js";
import {
  createWorkspaceBashOperations,
  type PiTerminalBackend,
  type ResourceLimitsConfig,
} from "./workspace-sandbox.js";
import {
  privatePiDirectory,
  WorkspaceAccessPolicy,
  type WorkspacePathOperation,
} from "./workspace-policy.js";

import type { ExecutionAccess } from "./workflow-execution.js";
import { createTerminalTool, type TerminalEnvironmentProvider } from "./terminal-tool.js";
import { platformSdkNetworkDomains, platformSdkReadRoots } from "./sdk-environment.js";
import { bounded } from "./terminal-channel.js";

// Capture the short host temp path before Platform selects its conversation
// directory. Main must not initialize bridge sockets under Platform's logs.
const runtimeTmp = join(tmpdir(), "pi-terminal");
const OMITTED_IMAGE_TEXT = "[Image omitted: Pi only accepts inline base64 image data.]";
const SANDBOX_READ_PATH_SCOPE =
  "Use /workspace/<path> for user Storage and public_data/<path> for conversation files. Storage is writable. Configured skill directories and knowledge are read-only; .agents/skills/ and knowledge/ address their configured resource directories.";
const SANDBOX_WRITE_PATH_SCOPE =
  "Use /workspace/<path> for user Storage and public_data/<path> for conversation files.";

export interface BusinessToolConfig {
  name: string;
  description: string;
  inputSchema: JsonObject;
  interactive?: boolean;
}

export interface SkillRootConfig {
  name: string;
  path: string;
}

export interface CreateToolsOptions {
  /** Workspace access without platform execution or plan editing. */
  workspaceOnly?: boolean;
  toolContext?: () => JsonObject;
  terminalEnvironment?: Record<string, string>;
  platformSdkEnvironment?: TerminalEnvironmentProvider;
  interpreterProvider?: TerminalEnvironmentProvider;
  terminalTimeouts?: SandboxTerminalTimeouts;
  /** Base64 characters one staging line carries; see the sandbox transport. */
  scriptChunkChars?: number;
  /** Test seam: the terminal socket used by a sandbox session. */
  terminalConnect?: SandboxTerminalConnector;
  onExecutionReady?: (access: ExecutionAccess) => void;
  onSandboxToolsReady?: (tools: SandboxTools) => void;
  onChildTerminalReady?: (tool: AgentTool) => void;
  skillsDirectory?: string;
  /** Present only when the session runs its execution plane in a sandbox. */
  sandbox?: SandboxEndpointProvider;
  /**
   * Host copies of the read-only resource roots, so a skill or knowledge read
   * never has to reach the sandbox. Sandbox sessions only.
   */
  readMirror?: SandboxReadMirror;
}

export interface SandboxToolLane {
  tools: AgentTool[];
  access: ExecutionAccess;
  terminal: LazySandboxTerminalOperations;
}

export interface SandboxTools {
  main: SandboxToolLane;
  workflow: SandboxToolLane;
  createLane(owner: string, workspacePath?: string): SandboxToolLane;
}

function requirePlanAccess(options: CreateToolsOptions) {
  if (options.workspaceOnly) throw new Error("The execution plan is read-only in this session.");
}

export async function createTools(
  peer: JsonlRpcPeer,
  workspaceRoot: string,
  terminalBackend: PiTerminalBackend,
  skillRoots: SkillRootConfig[],
  knowledgeRoot: string | undefined,
  resourceLimits: ResourceLimitsConfig | undefined,
  businessTools: BusinessToolConfig[],
  options: CreateToolsOptions = {},
): Promise<AgentTool[]> {
  if (terminalBackend === "sandbox") {
    return createSandboxTools(peer, workspaceRoot, businessTools, options);
  }
  const { skillsDirectory } = options;
  const verificationRoot = await privatePiDirectory(workspaceRoot, "genome-verification");
  const policy = await WorkspaceAccessPolicy.create({
    workspaceRoot,
    workspaceOnly: options.workspaceOnly,
    readOnlyRoots: [...skillRoots.map((root) => root.path), verificationRoot],
    skillsDirectory,
    knowledgeRoot,
  });
  // Native overflow uses the process tmpdir. After Main attaches, stage logs
  // outside both terminals' roots until outputPreview copies each to its owner.
  const terminalOutputTemp = options.workspaceOnly
    ? await privatePiDirectory(policy.workspaceRoot, "relay-staging") : policy.terminalTempRoot;
  mkdirSync(runtimeTmp, { recursive: true, mode: 0o700 });
  process.env.TMPDIR = runtimeTmp;
  process.env.TMP = runtimeTmp;
  process.env.TEMP = runtimeTmp;
  const read = createCodingReadTool(workspaceRoot);
  const writeWorkspaceFile = async (path: string, content: string): Promise<void> => {
    if (isWorkflowPlan(path)) {
      requirePlanAccess(options);
      content = await resolvePlanWrite(content, () => readFile(path), (original, patch) =>
        peer.request("workflow.plan_write.validate", { content: original, ...(patch && { task_update: patch }) }));
    }
    await writeFile(path, content, "utf8");
  };
  const write = createCodingWriteTool(workspaceRoot, {
    operations: {
      mkdir: async (dir) => { await mkdir(dir, { recursive: true }); },
      writeFile: writeWorkspaceFile,
    },
  });
  const edit = createCodingEditTool(workspaceRoot, {
    operations: {
      access: (path) => access(path, constants.R_OK | constants.W_OK),
      readFile,
      writeFile: writeWorkspaceFile,
    },
  });
  const terminalOperations = await createWorkspaceBashOperations(
    terminalBackend,
    policy,
    {
      resourceLimits,
      ...(options.platformSdkEnvironment ? {
        allowedNetworkDomains: platformSdkNetworkDomains,
        runtimeReadRootsForEnvironment: platformSdkReadRoots,
      } : {}),
    },
  );
  const allowedReadRoots = [policy.publicDataRoot, ...policy.readOnlyRoots];
  options.onExecutionReady?.({ operations: terminalOperations, cwd: workspaceRoot,
    env: { ...safeShellEnvironment(), ...options.terminalEnvironment }, confirmsAbort: true,
    allowedReadRoots,
    protectedRoot: verificationRoot,
    readFile: async (path, limit) => {
      const file = await open(path, "r");
      try {
        const buffer = Buffer.alloc(limit + 1);
        const { bytesRead } = await file.read(buffer, 0, buffer.length, 0);
        if (bytesRead > limit) throw new Error("file exceeds size limit");
        return buffer.subarray(0, bytesRead);
      } finally { await file.close(); }
    },
    writeFile: async (path, content) => {
      await mkdir(dirname(path), { recursive: true });
      await writeFile(path, content);
    },
    resolvePath: (path, operation) => policy.resolvePath(path, operation) });
  // sandbox-runtime creates Linux bridge sockets under os.tmpdir(). Initialize
  // it before pointing process temp variables at the conversation's much longer
  // terminal-output path, which can exceed sockaddr_un.sun_path's 108-byte limit.
  process.env.TMPDIR = terminalOutputTemp;
  process.env.TMP = terminalOutputTemp;
  process.env.TEMP = terminalOutputTemp;
  const terminalOptions = {
    operations: terminalOperations,
    exposeSessionEnvironment: false,
    spawnHook: ({ command }: { command: string }) => {
      if (writesProjectPlan(command)) requirePlanAccess(options);
      return {
        command,
        cwd: workspaceRoot,
        env: { ...safeShellEnvironment(), ...options.terminalEnvironment },
      };
    },
  };
  const terminal = createTerminalTool(workspaceRoot, {
    ...terminalOptions,
    environmentProvider: options.platformSdkEnvironment,
    interpreterProvider: options.platformSdkEnvironment ? options.interpreterProvider : undefined,
  });
  if (options.platformSdkEnvironment) {
    options.onChildTerminalReady?.(createTerminalTool(workspaceRoot, terminalOptions));
  }
  return [
    bindPathTool(
      read,
      (path, operation) => policy.resolvePath(path, operation),
      "read",
    ),
    bindPathTool(
      write,
      (path, operation) => policy.resolvePath(path, operation),
      "write",
    ),
    bindPathTool(
      edit,
      (path, operation) => policy.resolvePath(path, operation),
      "write",
    ),
    terminal,
    ...businessTools.map((config) => businessTool(peer, config, undefined, options.toolContext)),
  ];
}

/**
 * Sandbox execution plane: the terminal tool drives the sandbox TTY, and the
 * file tools prefer the file API over the cluster-direct socket when the
 * runner cannot reach the portal. The endpoint is resolved on first use so a
 * conversation that never touches files never creates a sandbox.
 *
 * Each lane has a logical workspace rooted either at the conversation or a
 * delegated task. The sandbox resolves that root to a physical directory, so
 * the host conversation directory never enters model-visible paths.
 */
async function createSandboxTools(
  peer: JsonlRpcPeer,
  workspaceRoot: string,
  businessTools: BusinessToolConfig[],
  options: CreateToolsOptions,
): Promise<AgentTool[]> {
  const provider = options.sandbox;
  if (!provider) {
    throw new Error("SANDBOX_ENDPOINT_MISSING: sandbox terminal backend requires a provider");
  }
  const sandboxCwd = ".";
  const endpoints = new SandboxEndpointSession(provider);
  // The sandbox PTY is the Linux one, so its staging lines may be far longer
  // than the macOS-safe default the transport itself falls back to.
  const scriptChunkChars = options.scriptChunkChars ?? SANDBOX_SCRIPT_CHUNK_CHARS;
  const fileApi = new SandboxFileClient(endpoints, { probeTimeoutMs: SANDBOX_FILE_PROBE_TIMEOUT_MS });
  const resolvePolicy = async (
    workspacePath: string,
    signal?: AbortSignal,
  ): Promise<SandboxPathPolicy> => {
    signal?.throwIfAborted();
    const resolved = await bounded(endpoints.resolve(), Infinity, signal);
    const laneWorkspace = posix.resolve(resolved.workspacePath, workspacePath);
    const skillsDirectory = `${resolved.workspacePath}/.agents/skills`;
    const knowledgeRoot = `${resolved.workspacePath}/knowledge`;
    return SandboxPathPolicy.create({
      workspacePath: laneWorkspace,
      conversationRoot: resolved.workspacePath,
      readOnlyRoots: [skillsDirectory, knowledgeRoot],
      skillsDirectory,
      knowledgeRoot,
      storageRoot: resolved.storagePath,
    });
  };

  const createLane = (owner: string, workspacePath = sandboxCwd): SandboxToolLane => {
    const laneWorkspace = posix.normalize(workspacePath);
    if (
      posix.isAbsolute(laneWorkspace) ||
      laneWorkspace === ".." ||
      laneWorkspace.startsWith("../")
    ) {
      throw new Error("sandbox lane workspace must stay inside the conversation root");
    }
    const allowedReadRoots: string[] = [];
    const resolveLanePath = async (
      path: string,
      operation: "read" | "write",
      signal?: AbortSignal,
    ): Promise<string> => {
      const policy = await resolvePolicy(laneWorkspace, signal);
      if (allowedReadRoots.length === 0) {
        allowedReadRoots.push(
          ...(policy.storageRoot ? [policy.storageRoot] : []),
          policy.publicDataPath,
          ...policy.readOnlyRoots,
        );
      }
      return policy.resolvePath(path, operation);
    };
    const terminal = new LazySandboxTerminalOperations(endpoints, {
      owner,
      journalPath: join(workspaceRoot, "pi", "terminal-runs", owner + ".json"),
      connect: options.terminalConnect,
      scriptChunkChars,
      ...options.terminalTimeouts,
    });
    const fileClient = new FallbackSandboxFileClient(
      fileApi,
      new SandboxTerminalFileClient(terminal, { chunkChars: scriptChunkChars }),
      { endpoints },
    );
    const access: ExecutionAccess = {
      operations: terminal, cwd: laneWorkspace, env: options.terminalEnvironment, allowedReadRoots,
      writeFile: (path, content) => fileClient.write(path, content),
      readFile: (path, limit) => fileClient.read(path, limit),
      resolvePath: resolveLanePath,
    };
    const tools = createSandboxLaneTools(peer, laneWorkspace, access, fileClient, {
      ...options,
      platformSdkEnvironment: owner === "main" ? options.platformSdkEnvironment : undefined,
    });
    return { tools, access, terminal };
  };
  const main = createLane(options.workspaceOnly ? "analysis" : "main");
  const workflow = createLane(options.workspaceOnly ? "analysis-workflow" : "workflow");
  options.onExecutionReady?.(workflow.access);
  options.onSandboxToolsReady?.({ main, workflow, createLane });
  return [...main.tools, ...businessTools.map((config) => businessTool(peer, config, undefined, options.toolContext))];
}

function createSandboxLaneTools(
  peer: JsonlRpcPeer,
  sandboxCwd: string,
  access: ExecutionAccess,
  fileClient: FallbackSandboxFileClient,
  options: CreateToolsOptions,
): AgentTool[] {
  // The Pi file tool keeps a probe cache. Keep it within a single call and
  // pass the caller's abort signal through both file transports.
  const fileTool = (create: (fileOperations: ReturnType<typeof createSandboxFileOperations>) => AgentTool): AgentTool => {
    const operations = (signal?: AbortSignal) => createSandboxFileOperations(
      fileClient, options.readMirror, signal,
      (content, patch) => {
        requirePlanAccess(options);
        return peer.request("workflow.plan_write.validate", { content, ...(patch && { task_update: patch }) }, signal);
      },
    );
    return {
      ...create(operations()),
      execute: (id, args, signal, update) => create(operations(signal)).execute(id, args, signal, update),
    };
  };
  const read = fileTool((files) => createCodingReadTool(sandboxCwd, { operations: files.read }));
  const write = fileTool((files) => createCodingWriteTool(sandboxCwd, { operations: files.write }));
  const edit = fileTool((files) => createCodingEditTool(sandboxCwd, { operations: files.edit }));
  const terminal = createTerminalTool(sandboxCwd, {
    operations: access.operations,
    analysisOnly: options.workspaceOnly,
    environmentProvider: options.platformSdkEnvironment,
    interpreterProvider: options.platformSdkEnvironment ? options.interpreterProvider : undefined,
    exposeSessionEnvironment: false,
    spawnHook: ({ command }) => {
      if (writesProjectPlan(command)) {
        requirePlanAccess(options);
        throw new Error(
          "Command was blocked before execution. Prepare Init uses only prepare-init.json. " +
          `Only active Project tasks use the conversation read/write/edit tools for ${PROJECT_PLAN_PATH}. ` +
          "Check for an existing receipt. If no task was created, submit in a terminal command that does not write the plan.",
        );
      }
      return {
        command,
        cwd: sandboxCwd,
        env: { ...options.terminalEnvironment, PYTHONDONTWRITEBYTECODE: "1" },
      };
    },
  });
  if (!options.workspaceOnly) terminal.description +=
    " Execute tasks and platform submissions here. Track Prepare Init only through the SDK receipt in prepare-init.json. " +
    "For active Project tasks, record submission receipts in the plan ledger with conversation write/edit using the plan task ID. " +
    "Commands and scripts must not modify that ledger. If recording a returned task ID fails, retry the ledger update without resubmitting the job.";
  terminal.description +=
    " Search for this conversation's scripts, configs, and outputs under public_data/ " +
    "or use an exact path from this conversation's recorded artifacts. " +
    "Never search the shared agent directory or another conversation's workspace for examples, settings, or credentials. " +
    "Do not grep or list /workspace/evaluations to locate a task by attempt ID. " +
    "Use the exact recorded Run path or ask Platform for checkpoint_status (test_attempts for independent tests). " +
    "When a submission is pending, finish the turn for its callback. " +
    "For external inputs, search only the dataset or project directory specified for this task. " +
    "If a file or credential is missing, ask for its approved source instead of broadening the search. " +
    "Use documented secret references or configured credentials without printing their values.";
  if (options.platformSdkEnvironment) {
    terminal.description +=
      " For Studio workflows, pass validated_workflow_path from validate_workflow_dsl unchanged to submit_validated_workflow." +
      " When checking a model processor or multimodal token lengths, use the separate " +
      "PYROMIND_TRAIN_PROCESSOR_PYTHON interpreter when available. " +
      "PYROMIND_SDK_PYTHON is for platform operations and data pipelines. " +
      "All modes start in the conversation directory. Stay there for dataset_scan. " +
      "Never cd /workspace or use /workspace/public_data. Use absolute input paths. " +
      "In sdk_local use python -m pyromind_common.platform.dataset_scan TRAIN " +
      "--validation VAL --media-root ROOT --media-field images --prompt-field prompt for image splits. " +
      "Before --select-images, check both manifests with dataset_scan ROOT --preview. " +
      "For matching paired tasks with a uniform nonempty training system_prompt and absent validation system_prompt, " +
      "use --select-images 2 --copy-train-system together. Never replace conflicting instructions. " +
      "For confirmed paired pixel boxes, include --stage-box-init with a verified absolute /workspace/models/... path, never a bare model ID, in the same export. " +
      "For multi-step Python checks, write one .py file first and run it directly. Keep submissions separate from checks. " +
      "For short snippets use python - <<'PY' (both quotes required) and a closing PY on its own line. " +
      "Avoid piping checks through tail or tee without pipefail. " +
      "Never instantiate PyroMindAPIClient in sdk_local. Use sdk_query for status. " +
      "For single JSONL image audits prefer mode=sdk_local and python -m pyromind_common.platform.dataset_scan FILE --media-field FIELD --media-root ROOT. " +
      "Use --limit 16 to explore; omit it to check every row. Resume with identical arguments. " +
      "For dataset scans, image validation, hashing, or staging many files, omit timeout (300s by default) " +
      "or allow a longer budget. Save incremental progress and final results under public_data/ " +
      "and print numeric progress (e.g. checked 100 errors 0). Read each source once. " +
      "On timeout or disconnect, check the reported status.json, original process and saved results. " +
      "Do not launch another scan with different arguments while the first is active. " +
      "Resume only unfinished work after confirming it stopped. Never replay an uncertain submission.";
  }
  return [
    bindPathTool(
      read,
      async (path, operation, signal) => {
        // A mirrored resource read is answered from the host, so it must not
        // resolve the endpoint: that would create a sandbox for a doc read.
        const mirrored = options.readMirror?.resolveAlias(path);
        if (mirrored !== undefined) return mirrored;
        return access.resolvePath(path, operation, signal);
      },
      "read",
      SANDBOX_READ_PATH_SCOPE,
    ),
    bindPathTool(
      write,
      access.resolvePath,
      "write",
      SANDBOX_WRITE_PATH_SCOPE,
    ),
    bindPathTool(
      edit,
      access.resolvePath,
      "write",
      SANDBOX_WRITE_PATH_SCOPE,
    ),
    terminal,
  ];
}

function writesProjectPlan(command: string): boolean {
  const planPath = String.raw`["']?(?:[^\s"';&|]*/)?workflowPLAN\.json["']?`;
  const destination = new RegExp(
    String.raw`(?:^|[;&|\n])\s*(?:cp|mv|install)\b[^\n;&|]*\s${planPath}\s*(?:$|[;&|\n])`,
  );
  const directWrite = new RegExp(
    String.raw`(?:^|[;&|\n])\s*(?:rm|touch|tee|truncate)\b[^\n;&|]*${planPath}(?![\w.-])`,
  );
  const redirect = new RegExp(String.raw`(?:^|[^<])>{1,2}\s*${planPath}(?![\w.-])`);
  const inPlace = new RegExp(
    String.raw`(?:^|[;&|\n])\s*sed\s+(?:-[^\s]*i[^\s]*|--in-place(?:=[^\s]+)?)\s[^\n;&|]*${planPath}(?![\w.-])`,
  );
  return destination.test(command) || directWrite.test(command)
    || redirect.test(command) || inPlace.test(command) || writesProjectPlanFromPython(command);
}

function writesProjectPlanFromPython(command: string): boolean {
  const pathLiteral = String.raw`["'](?:[^"'\n]*/)?workflowPLAN\.json["']`;
  const writeCall = String.raw`\.(?:write_text|write_bytes)\s*\(`;
  if (new RegExp(String.raw`${pathLiteral}\s*\)\s*${writeCall}`).test(command)) {
    return true;
  }
  const bindings = new RegExp(String.raw`\b([a-zA-Z_]\w*)\s*=\s*[^\n;]*?${pathLiteral}`, "g");
  for (const [, name] of command.matchAll(bindings)) {
    if (new RegExp(String.raw`\b${name}\s*${writeCall}`).test(command)) return true;
  }
  return false;
}

function bindPathTool(
  tool: AgentTool<any, any>,
  resolvePath: (path: string, operation: WorkspacePathOperation, signal?: AbortSignal) => string | Promise<string>,
  operation: WorkspacePathOperation,
  pathScopeOverride?: string,
): AgentTool<any, any> {
  const pathScope = pathScopeOverride ?? (operation === "read"
    ? "Use /workspace/<path> for user Storage and public_data/<path> for conversation files. Configured skill directories and knowledge are read-only. .agents/skills/ and knowledge/ address their configured resource directories. Other relative paths start at the conversation root."
    : "Use /workspace/<path> for user Storage and public_data/<path> for conversation files. Other relative paths start at the conversation root.");
  const parameters = structuredClone(tool.parameters);
  if (isRecord(parameters.properties) && isRecord(parameters.properties.path)) {
    parameters.properties.path.description = pathScope;
    if (operation === "read") {
      parameters.properties.activity_title = {
        type: "string",
        description: "Name the purpose of this read in the user's language, e.g. 核对 SFT 训练参数. Omit paths and secrets.",
      };
    }
  }
  return {
    ...tool,
    parameters,
    description: operation === "read"
      ? tool.description + " Continue paging only if the result gives a next offset. A later offset returns an empty page at EOF."
      : tool.description,
    async execute(callId, params: any, signal, onUpdate) {
      if (!isRecord(params) || typeof params.path !== "string") throw new Error("path must be a string");
      const safe = {
        ...params,
        path: await resolvePath(params.path, operation, signal),
      };
      if (operation === "read") {
        // Keep presentation metadata on the event only.
        const { activity_title: _, ...input } = safe as Record<string, unknown>;
        try {
          return await tool.execute(callId, input, signal, onUpdate);
        } catch (error) {
          // Pi reports a past-end page as an exception after the authorized read.
          const eof = error instanceof Error && /^Offset (\d+) is beyond end of file \((\d+) lines total\)$/.exec(error.message);
          if (!eof || Number(eof[1]) !== params.offset || Number(eof[2]) >= params.offset) throw error;
          return {
            content: [{ type: "text", text: `[End of file: ${eof[2]} lines. No lines at offset ${eof[1]}.]` }],
            details: { eof: true, totalLines: Number(eof[2]) },
          };
        }
      }
      const result = await tool.execute(callId, safe, signal, onUpdate);
      if (result.isError ||
          isRecord(result.details) && result.details.resultCategory === "failure") return result;
      return {
        ...result,
        details: { ...(isRecord(result.details) ? result.details : {}), workspace_changed: true },
      };
    },
  };
}

const GPU_POLL_INTERVAL_SECONDS = 5;

export function businessTool(peer: JsonlRpcPeer, config: BusinessToolConfig, role?: string, toolContext?: () => JsonObject): AgentTool<TSchema, unknown> & { executeChild: (id: string, args: unknown, signal?: AbortSignal, origin?: JsonObject) => Promise<any> } {
  const executeChild = async (callId: string, params: unknown, signal?: AbortSignal, origin?: JsonObject) => {
      if (!isRecord(params)) throw new Error("tool arguments must be an object");
      const response = await peer.request(role ? "role.tool.execute" : "tool.execute", {
        ...toolContext?.(),
        ...(role ? { role } : {}),
        tool_call_id: callId,
        ...(origin ? { origin } : {}),
        tool_name: config.name,
        arguments: JSON.parse(JSON.stringify(params)) as JsonObject,
      }, signal);
      if (!isRecord(response) || typeof response.is_error !== "boolean" || !Array.isArray(response.content)) {
        throw new Error("invalid Python tool response");
      }
      const details: JsonObject = {
        ...(isRecord(response.details) ? response.details : {}),
        ...(isRecord(response.telemetry) ? response.telemetry : {}),
        resultCategory: response.is_error ? "failure" : "success",
      };
      return {
        content: normalizeBusinessToolContent(response.content),
        details,
      };
  };
  return { name: config.name, label: config.name, description: config.description,
    parameters: config.inputSchema as TSchema, executeChild,
    // Pi otherwise starts validation alongside a preceding canvas write,
    // potentially minting a valid receipt for the previous workflow.
    ...((config.name === "validate_workflow_dsl" || config.name === "submit_workflow") && {
      executionMode: "sequential" as const,
    }),
    ...((config.name === "set_preparation_plan" || config.name === "set_iteration_plan" || config.name === "plan_validate") && {
      prepareArguments: (args: unknown) => preparePlanArguments(args, config.name === "set_iteration_plan"),
    }),
    async execute(id, args, signal, onUpdate) {
      if (config.name !== "get_available_gpu") return executeChild(id, args, signal);
      const started = performance.now();
      let waitMs = 0, probes = 1;
      let result = await executeChild(id, args, signal);
      const measured = () => ({
        ...result,
        details: {
          ...result.details, gpu_probes: probes,
          timings_ms: { gpu_wait: Math.round(waitMs), gpu_probe: Math.round(performance.now() - started - waitMs) },
        },
      });
      const fields = config.inputSchema.properties;
      const wait = isRecord(fields) ? fields.wait_for_available : undefined;
      const explicit = isRecord(args) ? args.wait_for_available : undefined;
      const shouldWait = explicit ?? !(isRecord(wait) && wait.default === false);
      if (!shouldWait ||
          !Array.isArray(result.details.gpu) || result.details.gpu.length > 0) {
        return measured();
      }

      onUpdate?.({
        content: [{
          type: "text",
          text: `No GPU is currently available. Checking again every ${GPU_POLL_INTERVAL_SECONDS} seconds.`,
        }],
        details: { status: "waiting_for_gpu" },
      });
      do {
        const before = performance.now();
        await timers.setTimeout(GPU_POLL_INTERVAL_SECONDS * 1_000, undefined, { signal });
        waitMs += performance.now() - before;
        probes++;
        result = await executeChild(id, args, signal);
      } while (shouldRetryGpuProbe(result.details.gpu));
      return measured();
    },
  };
}

function preparePlanArguments(args: unknown, iteration: boolean): unknown {
  const decoded = decodeObjectArgument(args, "plan");
  if (!isRecord(decoded) || ("plan" in decoded && !isRecord(decoded.plan))) return decoded;
  // Recover only misplaced ExperimentContext fields. Keep ambiguous arguments
  // intact for schema validation and never infer an entry point or permission.
  const outer = { ...decoded };
  const plan = isRecord(decoded.plan) ? { ...decoded.plan } : {};
  // Some clients serialize the method inside the plan object. Lift only an
  // explicit, unambiguous value before validation. Never infer it from prose,
  // a task ID, or a previous round. Keep approvals and permissions untouched.
  const nestedMethod = Object.hasOwn(plan, "training_method");
  if (nestedMethod) {
    if ("training_method" in outer) return decoded;
    outer.training_method = plan.training_method;
    delete plan.training_method;
  }
  for (const key of [
    "goal", "constraints", "resources", "stages", "stage_executions", "tasks",
    "edges", "conclusions", "hypotheses", "open_questions", "next_steps", "blockers", "status",
  ]) {
    if (!(key in outer)) continue;
    if (key in plan) return decoded;
    plan[key] = outer[key];
    delete outer[key];
  }
  if (!Array.isArray(plan.tasks)) return nestedMethod ? { ...outer, plan } : decoded;
  // Some model clients serialize an empty map as []. Only the empty
  // collection is equivalent to the schema default, never a list of links.
  if (Array.isArray(plan.stage_executions) && plan.stage_executions.length === 0) {
    plan.stage_executions = {};
  }
  // stage_executions holds optional display links, not task dependencies.
  // Previous-stage receipts stay on the old plan when the stage is absent.
  if (iteration && Array.isArray(plan.stages) && plan.stages.length &&
      plan.stages.every(s => isRecord(s) && typeof s.id === "string" && s.id) &&
      isRecord(plan.stage_executions)) {
    const stages = new Set(plan.stages.map(s => s.id));
    plan.stage_executions = Object.fromEntries(Object.entries(plan.stage_executions)
      .filter(([id, runs]) => stages.has(id) || !Array.isArray(runs) ||
        !runs.every(run => typeof run === "string" && run.length > 0 && run.length <= 128)));
  }
  // Legacy tools serialized this implicit default. Keep every non-default
  // value for strict validation, particularly older media isolation rules.
  const tasks = plan.tasks.map((task: unknown) => {
    if (!isRecord(task) || !isRecord(task.training_data) || task.training_data.split_unit !== "record") return task;
    const data = { ...task.training_data };
    delete data.split_unit;
    return { ...task, training_data: data };
  });
  return { ...outer, plan: { ...plan, tasks } };
}

function shouldRetryGpuProbe(gpu: unknown): boolean {
  if (Array.isArray(gpu)) return gpu.length === 0;
  if (!isRecord(gpu)) return false;
  const status = gpu.http_status;
  if (gpu.stage === "gpu" && status === null) return true;
  return typeof status === "number" && (status === 408 || status === 429 || status >= 500);
}

export function normalizeBusinessToolContent(
  blocks: unknown[],
): Array<TextContent | ImageContent> {
  const content: Array<TextContent | ImageContent> = [];
  for (const block of blocks) {
    if (!isRecord(block)) continue;
    if (block.type === "text" && typeof block.text === "string") {
      content.push({ type: "text", text: block.text });
      continue;
    }
    if (block.type !== "image") continue;

    if (Array.isArray(block.image_urls)) {
      if (block.image_urls.length === 0) {
        content.push({ type: "text", text: OMITTED_IMAGE_TEXT });
        continue;
      }
      for (const url of block.image_urls) {
        const image = typeof url === "string" ? inlineImageContent(url) : undefined;
        content.push(image ?? { type: "text", text: OMITTED_IMAGE_TEXT });
      }
      continue;
    }

    const mimeType = typeof block.mime_type === "string"
      ? block.mime_type
      : typeof block.mimeType === "string" ? block.mimeType : undefined;
    if (typeof block.data === "string" && block.data && mimeType) {
      content.push({ type: "image", data: block.data, mimeType });
    } else {
      content.push({ type: "text", text: OMITTED_IMAGE_TEXT });
    }
  }
  return content;
}

function inlineImageContent(url: string): ImageContent | undefined {
  const separator = url.indexOf(",");
  if (separator < 0) return undefined;
  const metadata = url.slice(0, separator);
  const data = url.slice(separator + 1);
  const match = /^data:(image\/[^;,\s]+);base64$/i.exec(metadata);
  if (!match || !data || !isBase64(data)) return undefined;
  return { type: "image", data, mimeType: match[1]! };
}

function isBase64(value: string): boolean {
  if (!/^[A-Za-z0-9+/]+={0,2}$/.test(value)) return false;
  try {
    const normalized = value.replace(/=+$/, "");
    return Buffer.from(value, "base64").toString("base64").replace(/=+$/, "") === normalized;
  } catch {
    return false;
  }
}

export async function safePath(
  input: string,
  workspaceRoot: string,
  skillRoots: SkillRootConfig[] | string,
  knowledgeRoot: string | undefined,
  allowReadOnlyResources: boolean,
): Promise<string> {
  const skills = (typeof skillRoots === "string"
    ? [{ name: "skill", path: skillRoots }]
    : skillRoots);
  const verificationRoot = await privatePiDirectory(workspaceRoot, "genome-verification");
  const policy = await WorkspaceAccessPolicy.create({
    workspaceRoot,
    readOnlyRoots: skills.map((root) => root.path),
    knowledgeRoot,
  });
  return policy.resolvePath(input, allowReadOnlyResources ? "read" : "write");
}

export function safeShellEnvironment(): Record<string, string> {
  const names = ["PATH", "LANG", "LC_ALL", "SSL_CERT_FILE", "SSL_CERT_DIR", "NODE_EXTRA_CA_CERTS"];
  return Object.fromEntries(names.flatMap((name) => process.env[name] ? [[name, process.env[name]!]] : []));
}
