import assert from "node:assert/strict";
import { mkdtemp, readFile, realpath, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import test from "node:test";
import { createLocalBashOperations } from "@earendil-works/pi-coding-agent";
import { createTerminalTool } from "../src/terminal-tool.js";
import { AgentSandbox } from "../src/sandbox-agent.js";
import { SandboxEndpointSession, type SandboxEndpointRequest } from "../src/sandbox-operations.js";
import {
  LazySandboxTerminalOperations, SandboxTerminalExecutionError, type TerminalExecutionEvidence,
} from "../src/sandbox-terminal.js";
import { ToolCoordinator } from "../src/tool-coordinator.js";
import { isRecord } from "../src/protocol.js";

test("terminal activity titles stay on the original call and out of execution arguments", () => {
  for (const interpreterProvider of [undefined, async () => ({})]) {
    const tool = createTerminalTool(".", { operations: createLocalBashOperations(), interpreterProvider });
    assert.equal(tool.parameters.properties.activity_title.type, "string");
    assert.ok(!tool.parameters.required?.includes("activity_title"));
    const raw = { command: "pwd", activity_title: "检查工作目录" };
    assert.deepEqual(tool.prepareArguments!(raw), { command: "pwd" });
    assert.equal(raw.activity_title, "检查工作目录");
    assert.deepEqual(tool.prepareArguments!({ ...raw, activity_title: 42 }), { command: "pwd" });
  }
});

test("only an exact nested offline SDK terminal call is unwrapped before validation", () => {
  const plain = { operations: createLocalBashOperations() };
  const tool = createTerminalTool(".", { ...plain, interpreterProvider: async () => ({}) });
  const args = { mode: "sdk_local", command: "python -m helper", timeout: 30 };
  const wrapped = { mode: "functions.terminal", parameters: args };
  assert.deepEqual(tool.prepareArguments!(wrapped), args);
  assert.notEqual(tool.prepareArguments!(wrapped), args);
  assert.deepEqual(tool.prepareArguments!({ ...wrapped, activity_title: "检查依赖" }), args);
  assert.deepEqual(tool.prepareArguments!({ ...wrapped, parameters: { ...args, activity_title: "检查依赖" } }), args);
  assert.equal(createTerminalTool(".", plain).prepareArguments!(wrapped), wrapped);
  for (const raw of [
    args, { ...wrapped, mode: "functions.read" }, { ...wrapped, command: "different" },
    { ...wrapped, parameters: JSON.stringify(args) },
    { ...wrapped, parameters: { ...args, mode: "platform" } },
    { ...wrapped, parameters: { ...args, command: [] } },
    { ...wrapped, parameters: { ...args, extra: 1 } },
    { ...wrapped, parameters: { ...args, mode: "local" } },
  ]) assert.equal(tool.prepareArguments!(raw), raw);
});

test("analysis terminal explains missing platform SDK without hiding failures or affecting other imports", async () => {
  for (const analysisOnly of [true, false]) {
    const terminal = createTerminalTool(".", { operations: createLocalBashOperations(), analysisOnly });
    assert.equal(terminal.description.includes("plain Python"), analysisOnly);
    for (const pkg of ["pyromind_common", "unrelated"]) {
      const command = "echo \"ModuleNotFoundError: No module named '" + pkg + "'\" >&2; exit 1";
      const result = await terminal.execute("missing", { command });
      assert.equal(result.details?.exitCode, 1);
      assert.equal(result.details?.resultCategory, "failure");
      const output = JSON.stringify(result.content);
      assert.match(output, /ModuleNotFoundError/);
      assert.equal(output.includes("Do not search /"), analysisOnly && pkg === "pyromind_common");
    }
  }
});

test("terminal preserves native shell status and starts every call at its configured cwd", async (context) => {
  const cwd = await realpath(await mkdtemp(join(tmpdir(), "pi-terminal-result-")));
  context.after(() => rm(cwd, { recursive: true, force: true }));
  const tool = createTerminalTool(cwd, { operations: createLocalBashOperations() });
  for (const [command, code] of [
    ["printf ok", 0],
    ["printf 'Traceback: diagnostic text' >&2", 0],
    ["false | cat", 0],
    ["false; printf done", 0],
    ["bash -o pipefail -c 'false | cat'", 1],
    ["exit 7", 7],
    ["__pyromind_missing_executable__", 127],
    ["cd /", 0],
    ["pwd", 0],
  ] as const) {
    const result = await tool.execute(command, { command });
    assert.equal(result.details.exitCode, code, command);
    assert.equal(result.details.cwd, cwd);
    assert.equal(result.details.resultCategory, code === 0 ? "success" : "failure");
    const text = result.content.find((block) => block.type === "text")?.text ?? "";
    if (code !== 0) assert.match(text, new RegExp(`Command exited with code ${code}`));
    if (command === "pwd") assert.equal(text.trim(), cwd);
  }
});

test("terminal separates a masked Python error from the shell exit status without replay", async () => {
  const tool = createTerminalTool(".", { operations: createLocalBashOperations() });
  const failing = "python3 -c 'raise ValueError(\"invalid input\")'";
  for (const command of [
    failing + " 2>&1 | tail -60",
    "python3 - <<'PY'\nraise ValueError('bad')\nPY\npython3 -c 'print(42)'",
  ]) {
    const result = await tool.execute("python", { command });
    assert.equal(result.details.exitCode, 0);
    assert.equal(result.details.resultCategory, "warning");
    assert.equal(result.details.warning_code, "python_traceback");
    assert.equal(result.isError, undefined);
    assert.equal(result.details.error_code, undefined);
    assert.match(result.content[0].text, /ValueError/);
  }
  const direct = await tool.execute("direct", { command: failing });
  assert.equal(direct.details.exitCode, 1);
  assert.equal(direct.details.resultCategory, "failure");
  assert.equal(direct.details.error_code, "python_traceback");
  const syntax = await tool.execute("syntax", { command: "python3 -c 'if )'" });
  assert.equal(syntax.details.error_code, "python_syntax_error");
  const miss = await tool.execute("empty", { command: "printf abc | grep missing" });
  assert.equal(miss.details.error_code, "command_exit_nonzero");
});

test("terminal diagnoses split SDK output without classifying source, logs or clean pipelines", async () => {
  const trace = 'Traceback (most recent call last):\n  File "stage.py", line 8, in <module>\npydantic_core._pydantic_core.ValidationError: bad mapping\n';
  const cases = [
    ['"$PYROMIND_SDK_PYTHON" stage.py 2>&1 | tail -60', trace, "python_traceback"],
    ["cat old.log", trace, undefined],
    ["python3 ok.py | tail -1", 'raise ValueError("No such file or directory")\n', undefined],
    ["python3 ok.py | tail -1", 'Traceback (most recent call last):\nno frame\nValueError: example', undefined],
    ["ls missing; printf ok", "ls: cannot access 'missing': No such file or directory\nok", "path_not_found"],
  ] as const;
  let calls = 0;
  for (const [command, output, warning] of cases) {
    const tool = createTerminalTool(".", { operations: {
      async exec(input, _cwd, options) {
        calls++;
        assert.equal(input, command);
        options.onData(Buffer.from(output.slice(0, 14)));
        options.onData(Buffer.from(output.slice(14)));
        return { exitCode: 0 };
      },
    } });
    const result = await tool.execute("call", { command });
    assert.equal(result.details.warning_code, warning);
    assert.equal(result.details.resultCategory, warning ? "warning" : "success");
    assert.equal(result.content[0].text, output);
  }
  assert.equal(calls, cases.length);
});

test("concurrent terminal calls keep their exit status and sandbox evidence separate", async () => {
  let release: () => void = () => {};
  const gate = new Promise<void>((resolve) => { release = resolve; });
  const evidence = (id: string): TerminalExecutionEvidence => ({
    execution_id: id, remote_run_dir: `/runs/${id}`, phase: "finished", started: true, stopped: true,
  });
  const tool = createTerminalTool(".", {
    operations: {
      async exec(command, cwd, options) {
        if (command === "slow") await gate;
        else release();
        assert.equal(cwd, ".");
        options.onData(Buffer.from(command));
        return { exitCode: command === "slow" ? 9 : 0, execution: evidence(command) };
      },
    },
  });
  const [slow, fast] = await Promise.all([
    tool.execute("1", { command: "slow" }),
    tool.execute("2", { command: "fast" }),
  ]);
  assert.equal(slow.details.exitCode, 9);
  assert.equal(fast.details.exitCode, 0);
  assert.deepEqual(slow.details.execution, evidence("slow"));
  assert.deepEqual(fast.details.execution, evidence("fast"));
});

test("terminal keeps timeout, cancellation and uncertain execution evidence without inventing an exit code", async () => {
  for (const kind of ["timeout", "cancel", "sandbox"] as const) {
    const controller = new AbortController();
    const evidence: TerminalExecutionEvidence = {
      execution_id: "uncertain", remote_run_dir: "/runs/uncertain", phase: "observing",
      started: true, stopped: false, error_code: "termination_unconfirmed",
    };
    const tool = createTerminalTool(".", {
      operations: {
        async exec(_command, _cwd, options) {
          options.onData(Buffer.from("started\n"));
          if (kind === "cancel") {
            controller.abort();
            throw new Error("aborted");
          }
          if (kind === "timeout") throw new Error("timeout:1");
          throw new SandboxTerminalExecutionError("connection lost", evidence);
        },
      },
    });
    const result = await tool.execute(kind, { command: "work" }, controller.signal);
    assert.equal(result.details.resultCategory, "failure");
    assert.equal("exitCode" in result.details, false);
    assert.equal(result.details.timedOut, kind === "timeout" ? true : undefined);
    assert.equal(result.details.cancelled, kind === "cancel" ? true : undefined);
    if (kind === "timeout") assert.equal(result.details.error_code, "execution_timeout");
    if (kind === "cancel") assert.equal(result.details.error_code, "aborted");
    if (kind === "sandbox") {
      assert.deepEqual(result.details.execution, evidence);
      assert.equal(result.details.error_code, "termination_unconfirmed");
    }
  }
});

test("terminal preserves native streaming and full output metadata even on a failed exit", async (context) => {
  const output = "a line of output\n".repeat(5000);
  for (const code of [0, 3]) {
    let updates = 0;
    const tool = createTerminalTool(".", {
      operations: {
        async exec(_command, _cwd, options) {
          options.onData(Buffer.from(output));
          return { exitCode: code };
        },
      },
    });
    const result = await tool.execute(String(code), { command: "large output" }, undefined, () => { updates++; });
    assert(updates > 0);
    assert.equal(result.details.truncation?.truncated, true);
    const path = result.details.fullOutputPath;
    assert.equal(typeof path, "string");
    assert(path);
    context.after(() => rm(path, { force: true }));
    assert.equal(await readFile(path, "utf8"), output);
    assert.equal(result.details.exitCode, code);
    assert.equal(result.details.resultCategory, code === 0 ? "success" : "failure");
  }
});

test("queued commands use the refreshed sandbox's SDK after a disconnect", async (t) => {
  let now = 0;
  t.mock.method(performance, "now", () => now);
  const requests: SandboxEndpointRequest[] = [];
  const commands: unknown[] = [];
  const agent = new AgentSandbox({
    async request(method, params) {
      assert.equal(method, "sandbox.exec");
      assert(isRecord(params.env));
      commands.push([params.command, params.sandbox_id, params.env.PYROMIND_SDK_PYTHON]);
      now += 11;
      if (params.sandbox_id === "sb-1") return {
        error_code: "connection_lost", connection_reason: "socket_closed", channel: "rift",
        ws_close_code: 1006, elapsed_ms: 300012, output_bytes: 512, message: "wire-secret",
      };
      return { exit_code: 0 };
    },
  });
  const endpoints = new SandboxEndpointSession(async (request) => {
    now += 7;
    requests.push(request);
    return {
      agent, sandboxId: "sb-" + requests.length, baseUrl: "https://example.invalid",
      workspacePath: "/workspace/chat", storagePath: "/workspace",
    };
  });
  const terminal = createTerminalTool(".", {
    operations: new LazySandboxTerminalOperations(endpoints),
    environmentProvider: async () => {
      now += 5;
      if (commands.length === 2) throw new Error("SDK unavailable");
      return { PYROMIND_SDK_PYTHON: "/tmp/sdk-" + requests.length };
    },
    interpreterProvider: async () => {
      now += 3;
      return { PYROMIND_SDK_PYTHON: "/tmp/offline-" + requests.length };
    },
    spawnHook: ({ command }) => ({ command, cwd: ".", env: {} }),
  });
  const tool = new ToolCoordinator().wrap(terminal, {
    async request() { now += 2; return { allow: true }; },
  });
  const [lost, done] = await Promise.all([
    tool.execute("first", { command: "one" }),
    tool.execute("second", { command: "two" }),
  ]);
  assert.equal(lost.details.error_code, "connection_lost");
  assert.equal(lost.details.execution.sandbox_id, "sb-1");
  assert.equal(lost.details.execution.connection_reason, "socket_closed");
  assert.equal(lost.details.execution.ws_close_code, 1006);
  assert.equal(lost.details.execution.started, true);
  assert.equal(lost.details.execution.stopped, false);
  assert.match(lost.content[0].text, /^sandbox_id=sb-1 execution_id=.*\n.*Rift.*1006.*300\.01 秒.*512 字节.*避免重复执行/);
  assert.doesNotMatch(JSON.stringify(lost), /wire-secret/);
  assert.deepEqual(requests, [{ refresh: false }, { refresh: true }]);
  assert.equal(done.details.exitCode, 0);
  const stages = { permission: 2, sandbox: 7, sdk: 5, command: 11, sandbox_exec: 11 };
  assert.deepEqual(done.details.timings_ms, { sandbox_ready: 7, sdk_environment: 5, command: 11 });
  assert.deepEqual(lost.details.execution.timings_ms, { ...stages, queue: 0, total: 25 });
  assert.deepEqual(done.details.execution.timings_ms, { ...stages, queue: 25, total: 50 });

  const failed = await tool.execute("third", { command: "three" });
  assert.equal(failed.details.error_code, "sdk_preparation_failed");
  assert.equal(failed.details.execution.sandbox_id, "sb-2");
  assert.match(failed.content[0].text, /^sandbox_id=sb-2 execution_id=/);
  assert.equal(failed.details.execution.started, false);
  assert.deepEqual(failed.details.execution.timings_ms,
    { queue: 0, permission: 2, sandbox: 0, sdk: 5, command: 0, total: 7 });
  assert.deepEqual(commands, [["one", "sb-1", "/tmp/sdk-1"], ["two", "sb-2", "/tmp/sdk-2"]]);

  const offline = await tool.execute("fourth", { command: "python inspect.py", mode: "sdk_local" });
  assert.deepEqual(offline.details.timings_ms, { sandbox_ready: 0, sdk_interpreter: 3, command: 11 });
  const command = commands[2];
  assert.ok(Array.isArray(command));
  assert.match(command[0], /python\(\).*PYROMIND_SDK_PYTHON/);
  assert.deepEqual(command.slice(1), ["sb-2", "/tmp/offline-2"]);
});

test("terminal obtains current SDK environment without retaining credentials on later calls", async () => {
  const base = { PATH: "/bin", MODEL: "existing-model" };
  const environments: Array<NodeJS.ProcessEnv | undefined> = [];
  let calls = 0;
  const tool = createTerminalTool(".", {
    environmentProvider: async (): Promise<Record<string, string>> => ++calls === 1 ? {
      PYROMIND_API_KEY: "sdk-access-key",
      LLM_BASE_URL: "https://model.example",
      LLM_AUTH_TOKEN: "model-access-key",
      LLM_MODEL: "session-model",
    } : {},
    spawnHook: ({ command }) => ({ command, cwd: ".", env: base }),
    operations: {
      async exec(_command, _cwd, options) {
        environments.push(options.env);
        options.onData(Buffer.from("ok"));
        return { exitCode: 0 };
      },
    },
  });
  await tool.execute("first", { command: "python3 script.py" });
  await tool.execute("second", { command: "pwd" });
  assert.equal(environments[0]?.PYROMIND_API_KEY, "sdk-access-key");
  assert.equal(environments[0]?.LLM_AUTH_TOKEN, "model-access-key");
  assert.equal(environments[0]?.LLM_MODEL, "session-model");
  assert.deepEqual(environments[1], base);
  assert.deepEqual(base, { PATH: "/bin", MODEL: "existing-model" });
});

test("SDK and model secrets are filtered across chunks before streaming or full-output persistence", async (context) => {
  const secrets = ["derived-sdk-key-1234567890", "model-access-key-1234567890",
    "dataflow-profile-key-1234567890", "direct-model-key-1234567890", "wandb-key-1234567890"];
  for (const fail of [false, true]) {
    const updates: string[] = [];
    const tool = createTerminalTool(".", {
      environmentProvider: async () => ({
        PYROMIND_API_KEY: secrets[0]!, LLM_AUTH_TOKEN: secrets[1]!, WANDB_API_KEY: secrets[4]!,
      }),
      spawnHook: ({ command }) => ({ command, cwd: ".", env: {
        DF_API_KEY: secrets[3]!,
        PYROMIND_DATAFLOW_PROFILES: JSON.stringify({ text: { DF_API_KEY: secrets[2] }, vision: {} }),
      } }),
      operations: {
        async exec(_command, _cwd, options) {
          for (const secret of secrets) {
            options.onData(Buffer.from(secret.slice(0, 9)));
            options.onData(Buffer.from(secret.slice(9) + "\n"));
          }
          options.onData(Buffer.from("a line\n".repeat(12000)));
          for (const secret of secrets) {
            options.onData(Buffer.from(secret.slice(0, 5)));
            options.onData(Buffer.from(secret.slice(5)));
          }
          if (fail) throw new Error("request failed: " + secrets.join(" "));
          return { exitCode: 0 };
        },
      },
    });
    const result = await tool.execute(String(fail), { command: "run SDK script" }, undefined,
      (partial) => { updates.push(JSON.stringify(partial)); });
    assert(secrets.every((secret) => !JSON.stringify(result).includes(secret)));
    assert(updates.every((update) => secrets.every((secret) => !update.includes(secret))));
    const path = result.details.fullOutputPath;
    assert(path);
    context.after(() => rm(path, { force: true }));
    const content = await readFile(path, "utf8");
    assert(secrets.every((secret) => !content.includes(secret)));
    assert(content.includes("[REDACTED]"));
    assert.equal(result.details.resultCategory, fail ? "failure" : "success");
  }
});

test("local inspections skip SDK injection, scripts and ambiguous commands retain it", async () => {
  const environments: Array<string | undefined> = [];
  const tool = createTerminalTool(".", {
    environmentProvider: async () => ({ PYROMIND_API_KEY: "test-value" }),
    operations: { async exec(_cmd, _dir, opts) {
      environments.push(opts.env?.PYROMIND_API_KEY);
      return { exitCode: 0 };
    } },
  });
  for (const command of [
    "ls -l public_data", "pwd", "sed -n '1,20p' file",
    "rg -n 'test|another' path | head -3; du -sh path",
    "if test -f output; then cat output; fi",
    "ls -l media/* 2>/dev/null; ps -eo args | grep '[p]ython'",
  ]) {
    const result = await tool.execute("local", { command });
    assert.equal(environments.at(-1), undefined);
    assert.equal(result.details.sdk_requested, false);
    assert.equal(result.details.timings_ms?.sdk_environment, undefined);
    assert.equal(typeof result.details.timings_ms?.command, "number");
  }
  for (const command of ["python script.py", "pwd; python script.py", 'cat "$PYROMIND_SDK_PYTHON"', "ls $(python run.py)", "cat <<EOF\nfoo\nEOF"]) {
    const result = await tool.execute("script", { command });
    assert.equal(environments.at(-1), "test-value");
    assert.equal(result.details.sdk_requested, true);
    assert.equal(typeof result.details.timings_ms?.sdk_environment, "number");
  }
});

test("slow SDK progress gives way to command progress before the first byte", async () => {
  const updates: string[] = [];
  const tool = createTerminalTool(".", {
    environmentProvider: async () => {
      await new Promise(resolve => setTimeout(resolve, 550));
      return { PYROMIND_API_KEY: "test-value" };
    },
    operations: { async exec(_cmd, _dir, opts) {
      opts.onData(Buffer.from("done"));
      return { exitCode: 0 };
    } },
  });
  await tool.execute("progress", { command: "python script.py" }, undefined,
    result => { if (result.content.length) updates.push(JSON.stringify(result.content)); });
  assert.match(updates[0]!, /准备平台 SDK/);
  assert.match(updates[1]!, /正在执行命令/);
  assert.doesNotMatch(updates.at(-1)!, /准备平台 SDK/);
});

test("offline modes drop inherited credentials, preserve quoting and never retry with a platform grant", async () => {
  let sdk = 0, interpreter = 0;
  const tool = createTerminalTool(process.cwd(), {
    environmentProvider: async () => { sdk++; return { PYROMIND_API_KEY: "not-for-local" }; },
    interpreterProvider: async () => { interpreter++; return { PYROMIND_SDK_PYTHON: "/offline/python", DF_API_KEY: "unexpected" }; },
    spawnHook: ({command, cwd}) => ({ command, cwd, env: { ...process.env, LLM_API_KEY: "inherited" } }),
    operations: createLocalBashOperations(),
  });
  for (const mode of ["local", "sdk_local"] as const) {
    const result = await tool.execute(mode, { mode,
      command: "printf '%s' \"[$PYROMIND_SDK_PYTHON][$LLM_API_KEY][$DF_API_KEY][$PYROMIND_API_KEY]\"; exit 3" });
    assert.equal(result.details.exitCode, 3);
    assert.equal(result.details.execution_mode, mode);
    assert.ok(result.content[0]?.type === "text" &&
      result.content[0].text.startsWith(mode === "local" ? "[][][][]" : "[/offline/python][][][]"));
  }
  assert.equal(interpreter, 1);
  assert.equal(sdk, 0);
});

test("inspection routing parses quoted expressions and rejects commands with side effects", async () => {
  const tool = createTerminalTool(".", {
    environmentProvider: async () => ({}),
    operations: { async exec() { return { exitCode: 0 }; } },
  });
  for (const command of ["rg 'a\\.(b|c)' src | cut -c1-80;", "find . -type f | sort; sha256sum data", "cat x; ls;"]) {
    assert.equal((await tool.execute("read", {command})).details.sdk_requested, false, command);
  }
  for (const command of ["rg '--pre=app' x", "rg --pre x", "sed -n '1e ls' x", "sort -o out", "sort -roout",
    "find . -exec sh", "cat x; echo $(date)", "rg -n 'x' > output", "cat 'a", "sed -i 's/a/b/' f", "ls && ls; python"]) {
    assert.equal((await tool.execute("legacy", {command})).details.sdk_requested, true, command);
  }
});

test("SDK shells bind bare Python before the first command without sharing a platform grant", async context => {
  const cwd = await realpath(await mkdtemp(join(tmpdir(), "terminal sdk ")));
  context.after(() => rm(cwd, { recursive: true, force: true }));
  const python = join(cwd, "sdk python");
  await writeFile(python, [
    "#!/bin/sh",
    'printf "sdk:%s:%s:%s\\n" "$1" "$2" "$PYROMIND_PROJECT_EXECUTIONS"',
    "cat",
  ].join("\n"), { mode: 0o700 });
  let offline = 0, platform = 0;
  const tool = createTerminalTool(cwd, {
    operations: createLocalBashOperations(),
    interpreterProvider: async () => {
      offline++;
      return { PYROMIND_SDK_PYTHON: python };
    },
    environmentProvider: async () => {
      platform++;
      return { PYROMIND_SDK_PYTHON: python, PYROMIND_API_KEY: "test-key", PYROMIND_PROJECT_EXECUTIONS: "bound" };
    },
  });
  for (const mode of ["sdk_local", "platform", undefined] as const) {
    const result = await tool.execute("import", { mode, command: [
      "python - 'two words' <<'PY'",
      "from pyromind_common.platform.workflows import project_task_out_id",
      "# literal python3 and $HOME",
      "PY",
      "python3 -c 'import pyromind_sdk' </dev/null",
    ].join("\n") });
    const grant = mode === "sdk_local" ? "" : "bound";
    assert.equal(result.details.exitCode, 0);
    assert.deepEqual(result.content, [{ type: "text", text: [
      "sdk:-:two words:" + grant, "from pyromind_common.platform.workflows import project_task_out_id",
      "# literal python3 and $HOME", "sdk:-c:import pyromind_sdk:" + grant, "",
    ].join("\n") }]);
  }
  for (const mode of ["local", undefined] as const) {
    const result = await tool.execute("ordinary", { mode, command: "python3 -c 'print(42)' # pyromind_sdk" });
    assert.equal(result.details.exitCode, 0);
    assert.deepEqual(result.content, [{ type: "text", text: "42\n" }]);
  }
  assert.equal(offline, 1);
  assert.equal(platform, 3);
});

test("explicit SDK modes never fall through to the default interpreter when SDK access is unavailable", async () => {
  let executions = 0;
  const tool = createTerminalTool(".", {
    environmentProvider: async () => ({}),
    interpreterProvider: async () => ({}),
    operations: { async exec() { executions++; return { exitCode: 0 }; } },
  });
  for (const mode of ["sdk_local", "platform"] as const) {
    const result = await tool.execute(mode, { mode, command: "python submit.py" });
    assert.equal(result.details.resultCategory, "failure");
    assert.match(JSON.stringify(result.content), /SDK interpreter unavailable/);
  }
  assert.equal(executions, 0);
});

test("local SDK invocation fails before any writes without acquiring an SDK or matching script text", async () => {
  let executions = 0;
  const tool = createTerminalTool(".", {
    interpreterProvider: async () => { throw new Error("unexpected interpreter"); },
    environmentProvider: async () => { throw new Error("unexpected grant"); },
    operations: { async exec() { executions++; return { exitCode: 0 }; } },
  });
  for (const command of [
    'mkdir -p public_data/m && cp a b && sha256sum a b && "$PYROMIND_SDK_PYTHON" -B - <<\'PY\'\npass\nPY',
    '$PYROMIND_SDK_PYTHON script.py',
  ]) {
    const result = await tool.execute("local", { mode: "local", command });
    assert.equal(result.details.error_code, "interpreter_mode_mismatch");
    assert.equal(result.details.exitCode, undefined);
    assert.match(result.content[0].text, /not started.*python3/);
  }
  assert.equal(executions, 0);
  for (const command of [
    "python3 - <<'PY'\nprint('&& $PYROMIND_SDK_PYTHON x')\nPY",
    "printf '%s' '$PYROMIND_SDK_PYTHON'",
    'PYROMIND_SDK_PYTHON=python3; "$PYROMIND_SDK_PYTHON" check.py',
    'cp a b && python3 -B check.py',
  ]) await tool.execute("local", { mode: "local", command });
  assert.equal(executions, 4);
});

test("a broken heredoc after a completed write reports partial execution without replay", async t => {
  const root = await realpath(await mkdtemp(join(tmpdir(), "partial-heredoc-")));
  t.after(() => rm(root, { recursive: true, force: true }));
  const tool = createTerminalTool(root, { operations: createLocalBashOperations() });
  const result = await tool.execute("partial", { command: "echo saved >> result.txt\npython3 - <<'PY\nprint(1)\nPY" });
  assert.equal(result.details.error_code, "unclosed_heredoc_quote");
  assert.equal(result.details.resultCategory, "failure");
  assert.equal(result.details.exitCode, 2);
  assert.match(result.content.at(-1)?.text ?? "", /Do not replay/);
  assert.equal(await readFile(join(root, "result.txt"), "utf8"), "saved\n");
  const other = await tool.execute("other", { command: "printf 'other" });
  assert.equal(other.details.error_code, "command_exit_nonzero");
});

test("misplaced SDK exports are rejected before the shell opens shared output files", async () => {
  let executions = 0;
  const tool = createTerminalTool(".", {
    interpreterProvider: async () => ({ PYROMIND_SDK_PYTHON: "/sdk/bin/python" }),
    operations: { async exec() { executions++; return { exitCode: 0 }; } },
  });
  const scan = "-m pyromind_common.platform.dataset_scan /workspace/datasets/train.jsonl";
  for (const command of [
    'cd /workspace && D=/workspace/datasets; "$PYROMIND_SDK_PYTHON" -B ' + scan + " | tee public_data/log",
    'cd "/workspace/" && python ' + scan,
  ]) {
    const result = await tool.execute("blocked", { mode: "sdk_local", command });
    assert.equal(result.details.error_code, "dataset_scan_cwd");
    assert.equal(result.details.exitCode, undefined);
  }
  assert.equal(executions, 0);
  for (const command of [
    "python " + scan,
    "cd /workspace && test -d /workspace/models",
    "python - <<'PY'\n# cd /workspace && python " + scan + "\nPY",
  ]) await tool.execute("allowed", { mode: "sdk_local", command });
  assert.equal(executions, 3);
});
