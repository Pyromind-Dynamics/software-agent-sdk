import type { AgentTool } from "@earendil-works/pi-agent-core";
import { Type, type Static } from "typebox";
import { isolatedCommand, localInspection, sdkPythonCommand } from "./execution-mode.js";
import { StringDecoder } from "node:string_decoder";
import {
  createBashTool,
  type BashOperations,
  type BashToolDetails,
  type BashToolOptions,
} from "@earendil-works/pi-coding-agent";
import {
  LazySandboxTerminalOperations, SandboxTerminalExecutionError, type TerminalExecutionEvidence,
} from "./sandbox-terminal.js";
import { redact } from "./observability/recorder.js";
import { isRecord } from "./protocol.js";

export type TerminalEnvironmentProvider = (signal?: AbortSignal) => Promise<Record<string, string>>;

export const activityTitleParameter = Type.Optional(Type.String({
  description: "Describe the purpose in the user's language with a short verb phrase. Omit commands, paths and secrets.",
}));

export function withoutActivityTitle(raw: unknown) {
  if (!isRecord(raw) || !("activity_title" in raw)) return raw;
  const { activity_title: _, ...args } = raw;
  return args;
}

interface TerminalExecutionResult {
  exitCode: number | null;
  execution?: TerminalExecutionEvidence;
}

interface TerminalOperations {
  exec(...args: Parameters<BashOperations["exec"]>): Promise<TerminalExecutionResult>;
}

type TerminalIssue = "python_traceback" | "python_syntax_error" | "path_not_found";

// A pipeline or a later command can return zero after an earlier error. Output
// is evidence of a diagnostic, never an exit code for an individual process.
function outputIssue(command: string, output: string): TerminalIssue | undefined {
  if (/(?:^|[;&|])\s*(?:python3?|"\$PYROMIND_SDK_PYTHON"|\$PYROMIND_SDK_PYTHON)\s/m.test(command)) {
    const frame = /^  File "[^"\r\n]+", line \d+/m;
    if (frame.test(output) && /^(?:SyntaxError|IndentationError|TabError):/m.test(output)) {
      return "python_syntax_error";
    }
    const trace = /^Traceback \(most recent call last\):\r?\n  File "[^"\r\n]+", line \d+/m.exec(output);
    if (trace && /^[\w.]*(?:Error|Exception)(?::|$)/m.test(output.slice(trace.index + trace[0].length))) {
      return "python_traceback";
    }
  }
  if (/(?:^|[;&|])\s*(?:ls|grep|cat|head|tail|stat|wc|find)\s/m.test(command) &&
      /^(?:ls|grep|cat|head|tail|stat|wc|find): .+: No such file or directory\r?$/m.test(output)) {
    return "path_not_found";
  }
  return undefined;
}

export interface TerminalToolDetails extends BashToolDetails {
  cwd: string;
  sdk_requested?: boolean;
  execution_mode?: string;
  route_reason?: string;
  timings_ms?: Record<string, number>;
  exitCode?: number | null;
  execution?: TerminalExecutionEvidence;
  error_code?: string;
  timedOut?: boolean;
  cancelled?: boolean;
  resultCategory?: "success" | "failure" | "warning";
  warning_code?: TerminalIssue;
}

// Only recognize a direct interpreter invocation or a simple chain of file
// operations on the first line. Never inspect quoted scripts or heredoc bodies.
function localSdkInvocation(command: string): boolean {
  const first = command.split("\n", 1)[0] ?? "";
  const parts = first.split(/&&|;/);
  const invocation = /^\s*(?:"\$PYROMIND_SDK_PYTHON"|\$PYROMIND_SDK_PYTHON)(?:\s|$)/;
  for (const part of parts) {
    if (invocation.test(part)) return true;
    if (!/^\s*(?:mkdir|cp|sha256sum|cd|pwd|ls|stat|test)\b[\w \t./:+@%-]*$/.test(part)) return false;
  }
  return false;
}

const mode = Type.Optional(Type.Union([
  Type.Literal("local"), Type.Literal("sdk_local"), Type.Literal("platform"),
], { description: "In local use python3, never $PYROMIND_SDK_PYTHON (unset). Use local for ordinary scripts and files without platform credentials. Use sdk_local only for offline imports and helper inspection. Use platform for project_task_out_id, signed task context, API calls and submissions. In both explicit SDK modes python and python3 invoke $PYROMIND_SDK_PYTHON. Omit for automatic shell routing." }));

// Follow Oh My Pi's result-first shell completion while retaining Pi's native
// tool: https://github.com/can1357/oh-my-pi/blob/2220e58146ebe31508e7a216242840d373e082d0/packages/coding-agent/src/tools/bash.ts
export function createTerminalTool(
  cwd: string,
  options: BashToolOptions & {
    operations: TerminalOperations;
    analysisOnly?: boolean;
    environmentProvider?: TerminalEnvironmentProvider;
    interpreterProvider?: TerminalEnvironmentProvider;
  },
) {
  const analysisHint = options.analysisOnly && !options.environmentProvider && !options.interpreterProvider
    ? " This analysis terminal uses plain Python without the platform SDK (pyromind_common). " +
      "Do not search /, shared directories or SDK installation paths, or change sys.path. " +
      "Use recorded receipts and this conversation's artifacts for analysis. " +
      "If an SDK operation is required, ask Platform only for that specific step and retain model selection here."
    : "";
  const native = createBashTool(cwd, options);
  const timeout = Type.Optional(Type.Number({
    description: "Optional seconds. Omit for routine commands. For two minutes use 120. Sandbox maximum is 3600.",
  }));
  const knownSecrets = new Set<string>();
  const properties = {
    ...native.parameters.properties, timeout,
    activity_title: activityTitleParameter,
  };
  const parameters = Type.Object({ ...properties, mode });
  const terminal: AgentTool<typeof parameters, TerminalToolDetails> = {
    ...native,
    name: "terminal",
    label: "terminal",
    description: "Run Bash from the workspace root. Omit timeout for routine commands, or specify seconds. " +
      "Prefer counts, summaries and representative samples over file lists or per-row logs. " +
      "Long output is previewed with a file for read (offset/limit) or grep. " +
      "Run scripts directly to preserve their exit status." + analysisHint,
    parameters: options.interpreterProvider ? parameters : { ...parameters, properties } as typeof parameters,
    prepareArguments(raw: unknown) {
      raw = withoutActivityTitle(raw);
      // Some providers wrap an SDK tool call a second time. Only flatten a
      // single exact envelope. Schema, routing and approval still run on it.
      if (!options.interpreterProvider || !isRecord(raw) || Object.keys(raw).length !== 2 ||
          raw.mode !== "functions.terminal" || !isRecord(raw.parameters)) return raw as Static<typeof parameters>;
      const { activity_title: _, ...args } = raw.parameters;
      return (typeof args.command === "string" && args.mode === "sdk_local" &&
        Object.keys(args).every(key => key === "command" || key === "mode" || key === "timeout")
        ? args : raw) as Static<typeof parameters>;
    },
    async execute(callId, params, signal, onUpdate) {
      let commandCwd = cwd;
      let completed: TerminalExecutionResult | undefined;
      let executionError: unknown;
      let outputDetails: BashToolDetails | undefined;
      const timings: Record<string, number> = {};
      let sdkRequested = false;
      const selected = params.mode;
      // Catch a common misplaced export before Bash starts tee or any other
      // side effect. Leave ordinary directory changes and script bodies alone.
      const firstLine = params.command.split("\n", 1)[0] ?? "";
      if (selected === "sdk_local" &&
          /^\s*cd\s+(?:\/workspace\/?|"\/workspace\/?"|'\/workspace\/?')\s*(?:&&|;)/.test(firstLine) &&
          /(?:&&|;)\s*(?:python3?|"\$PYROMIND_SDK_PYTHON"|\$PYROMIND_SDK_PYTHON)\s+(?:-B\s+)?-m\s+pyromind_common\.platform\.dataset_scan(?:\s|$)/.test(firstLine)) {
        return {
          isError: true,
          content: [{ type: "text", text: "Command not started. Remove cd /workspace. Run dataset_scan directly from the conversation directory with absolute input paths. No files were written." }],
          details: { cwd, execution_mode: "sdk_local", sdk_requested: false, route_reason: "explicit", resultCategory: "failure", error_code: "dataset_scan_cwd" },
        };
      }
      if (selected === "local" && options.interpreterProvider && localSdkInvocation(params.command)) {
        return {
          isError: true,
          content: [{ type: "text", text: "Command not started. In local mode use python3 for scripts and reward checks. $PYROMIND_SDK_PYTHON is unset. Use sdk_local only for offline SDK imports." }],
          details: { cwd, execution_mode: "local", sdk_requested: false, route_reason: "explicit", resultCategory: "failure", error_code: "interpreter_mode_mismatch" },
        };
      }
      let route = "unavailable";
      let progress: ReturnType<typeof setTimeout> | undefined;
      let waiting = false;
      const show = (text: string) => {
        waiting = true;
        onUpdate?.({ content: [{ type: "text", text }], details: { cwd: commandCwd } });
      };
      const report = (label: string) => {
        clearTimeout(progress);
        if (waiting) show(label);
        else progress = setTimeout(() => show(label), 500);
      };
      const measure = async <T>(key: string, label: string, run: () => Promise<T>) => {
        const start = performance.now();
        report(label);
        try { return await run(); }
        finally {
          clearTimeout(progress);
          timings[key] = (timings[key] ?? 0) + Math.round(performance.now() - start);
        }
      };
      const tool = createBashTool(cwd, {
        ...options,
        operations: {
          async exec(command, workingDir, execOptions) {
            commandCwd = workingDir;
            const { environmentProvider: provider, interpreterProvider, operations } = options;
            if (selected !== undefined && (!interpreterProvider ||
                !["local", "sdk_local", "platform"].includes(selected))) {
              throw new Error("Unsupported execution mode. Command not started.");
            }
            route = selected ?? (!provider ? "plain" : localInspection(command) ? "inspection" : "platform");
            sdkRequested = route === "platform";
            if (sdkRequested && !provider) throw new Error("Platform access unavailable");
            let output: ReturnType<typeof protectedOutput> | undefined;
            const prepare = async (signal?: AbortSignal) => {
              const sdk = provider && sdkRequested
                ? await measure("sdk_environment", "正在准备平台 SDK 环境…", () => provider(signal))
                : undefined;
              if (sdk && !sdk.PYROMIND_API_KEY) {
                onUpdate?.({
                  content: [{ type: "text", text: sdk.PYROMIND_SDK_PYTHON
                    ? "平台 AK 暂不可用。SDK 解释器可用于本地准备，提交平台任务需要当前账号的 AK。"
                    : "当前终端没有平台 SDK 授权。请检查当前会话的登录状态。" }],
                  details: { cwd: commandCwd },
                });
              }
              const local = route === "local" || route === "sdk_local" ||
                (route === "inspection" && Boolean(interpreterProvider));
              const offline = route === "sdk_local" && interpreterProvider
                ? await measure("sdk_interpreter", "正在获取本地 SDK 解释器…", () => interpreterProvider(signal))
                : undefined;
              const environment: NodeJS.ProcessEnv = local
                ? { PYTHONDONTWRITEBYTECODE: "1", ...(offline && { PYROMIND_SDK_PYTHON: offline.PYROMIND_SDK_PYTHON }) }
                : { ...execOptions.env, ...sdk };
              const sdkPython = offline?.PYROMIND_SDK_PYTHON ?? sdk?.PYROMIND_SDK_PYTHON;
              if ((selected === "sdk_local" || selected === "platform") && !sdkPython) {
                throw new Error("SDK interpreter unavailable. Command not started. Check session access.");
              }
              let script = sdkPython ? sdkPythonCommand(command, selected !== undefined) : command;
              if (local) {
                for (const [name, value] of Object.entries(execOptions.env ?? {})) {
                  if (value && /(?:TOKEN|SECRET|API_KEY|PASSWORD)$/.test(name)) knownSecrets.add(value);
                }
                script = isolatedCommand(script, Boolean(offline));
              }
              for (const name of ["PYROMIND_API_KEY", "LLM_AUTH_TOKEN", "DF_API_KEY", "WANDB_API_KEY",
                "LLM_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN"]) {
                if (environment[name]) knownSecrets.add(environment[name]);
              }
              if (environment.PYROMIND_DATAFLOW_PROFILES) {
                try {
                  const profiles: unknown = JSON.parse(environment.PYROMIND_DATAFLOW_PROFILES);
                  if (!isRecord(profiles)) throw new Error();
                  for (const profile of Object.values(profiles)) {
                    if (!isRecord(profile)) throw new Error();
                    if (typeof profile.DF_API_KEY === "string" && profile.DF_API_KEY) {
                      knownSecrets.add(profile.DF_API_KEY);
                    }
                  }
                } catch { throw new Error("Invalid terminal model environment"); }
              }
              output = protectedOutput(execOptions.onData, [...knownSecrets]);
              const { write } = output;
              return {
                command: script, env: environment,
                onData: (data: Buffer) => { clearTimeout(progress); write(data); },
              };
            };
            try {
              const sandbox = operations instanceof LazySandboxTerminalOperations;
              const deferSdk = sandbox && (sdkRequested || route === "sdk_local");
              const prepared = deferSdk ? undefined : await prepare(execOptions.signal);
              const script = prepared?.command ?? command;
              const runOptions = prepared ? { ...execOptions, env: prepared.env, onData: prepared.onData } : execOptions;
              completed = sandbox
                ? await operations.exec(script, workingDir, runOptions, {
                  prepareSdk: deferSdk ? prepare : undefined,
                  onPhase: phase => report(phase === "sandbox" ? "正在准备沙箱…" : "正在执行命令…"),
                })
                : await measure("command", "正在执行命令…", () => operations.exec(script, workingDir, runOptions));
              return completed;
            } catch (error) {
              executionError = error;
              throw error;
            } finally {
              clearTimeout(progress);
              output?.finish();
            }
          },
        },
      });
      const details = (): TerminalToolDetails => {
        const execution = executionError instanceof SandboxTerminalExecutionError
          ? executionError.execution : completed?.execution;
        const stages = execution?.timings_ms;
        if (stages?.sandbox !== undefined) timings.sandbox_ready = stages.sandbox;
        if (stages?.command !== undefined) timings.command = stages.command;
        const timedOut = execution?.error_code === "execution_timeout" ||
          execution?.error_code === "startup_timeout" ||
          (executionError instanceof Error && executionError.message.startsWith("timeout:"));
        return {
          ...outputDetails,
          cwd: commandCwd,
          sdk_requested: sdkRequested,
          execution_mode: route,
          route_reason: selected ? "explicit" : sdkRequested ? "unclassified" : "automatic",
          timings_ms: timings,
          ...(completed ? { exitCode: completed.exitCode } : {}),
          ...(execution ? { execution } : {}),
          ...(execution?.error_code ? { error_code: execution.error_code }
            : timedOut ? { error_code: "execution_timeout" }
            : signal?.aborted ? { error_code: "aborted" } : {}),
          ...(timedOut ? { timedOut: true } : {}),
          ...(signal?.aborted ? { cancelled: true } : {}),
        };
      };
      try {
        const result = await tool.execute(callId, params, signal, (partial) => {
          outputDetails = partial.details;
          onUpdate?.({ ...partial, details: { ...partial.details, cwd: commandCwd } });
        });
        const outcome: TerminalToolDetails = { ...details(), ...result.details };
        const raw = result.structuredContent;
        const issue = isRecord(raw) && typeof raw.output === "string"
          ? outputIssue(params.command, raw.output) : undefined;
        if (result.isError) {
          outcome.resultCategory = "failure";
          if (outcome.exitCode === 2 && !outcome.error_code &&
              /<<\s*['"][A-Za-z_]+[ \t]*\r?$/m.test(params.command) &&
              result.content.some(b => b.type === "text" && /unexpected EOF while looking for matching/.test(b.text))) {
            outcome.error_code = "unclosed_heredoc_quote";
            return {
              ...result, details: outcome,
              content: [...result.content, { type: "text" as const,
                text: "Check the heredoc opener (e.g. <<'PY'). Earlier lines may have run. " +
                  "Verify receipts before acting. Do not replay the batch. Run only missing checks from a separate script." }],
            };
          }
          outcome.error_code ??= issue ?? "command_exit_nonzero";
          if (analysisHint && result.content.some(block => block.type === "text" &&
              /ModuleNotFoundError: No module named ['"]pyromind_common['"]/.test(block.text))) {
            return {
              ...result, details: outcome,
              content: [...result.content, { type: "text" as const, text: analysisHint.trim() }],
            };
          }
        } else if (issue && outcome.exitCode === 0) {
          outcome.resultCategory = "warning";
          outcome.warning_code = issue;
        } else {
          outcome.resultCategory = "success";
        }
        return { ...result, details: outcome };
      } catch (error) {
        return {
          content: [{ type: "text", text: redact(error instanceof Error ? error.message : String(error), [...knownSecrets]) }],
          details: { ...details(), resultCategory: "failure" },
        };
      }
    },
  };
  return terminal;
}

function protectedOutput(onData: (data: Buffer) => void, secrets: readonly string[]): {
  write(data: Buffer): void;
  finish(): void;
} {
  if (secrets.length === 0) return { write: onData, finish: () => {} };
  const decoder = new StringDecoder("utf8");
  const window = Math.max(...secrets.map((secret) => secret.length)) - 1;
  let pending = "";
  const emit = (final: boolean) => {
    let end = final ? pending.length : Math.max(0, pending.length - window);
    let previous: number;
    do {
      previous = end;
      for (const secret of secrets) {
        const index = pending.indexOf(secret, Math.max(0, end - secret.length + 1));
        if (index >= 0 && index < end && index + secret.length > end) end = index;
      }
    } while (end !== previous);
    if (end > 0) onData(Buffer.from(redact(pending.slice(0, end), secrets)));
    pending = pending.slice(end);
  };
  return {
    write(data) { pending += decoder.write(data); emit(false); },
    finish() { pending += decoder.end(); emit(true); },
  };
}
