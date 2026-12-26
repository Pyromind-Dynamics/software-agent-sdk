import { realpath } from "node:fs/promises";
import { basename, dirname } from "node:path";
import { execFile } from "node:child_process";
import { promisify } from "node:util";
import type { AgentTool } from "@earendil-works/pi-agent-core";
import type { TSchema } from "@earendil-works/pi-ai";
import type { ExecutionAccess } from "./workflow-execution.js";
import type { SandboxReadMirror } from "./sandbox-paths.js";
import { isRecord } from "./protocol.js";
import { safeShellEnvironment } from "./tools.js";

const execFileAsync = promisify(execFile);
const quote = (value: string): string => "'" + value.replaceAll("'", "'\"'\"'") + "'";

// Fixed read-only program. All model input is JSON data, never shell source.
// Refuse symlinks escaping the selected root, including symlinked directories.
export const RETRIEVAL_SCRIPT = String.raw`
import os, sys, json, re, fnmatch
q=json.loads(sys.argv[1]); root=os.path.realpath(q['root']); out=[]; count=0; truncated=False
if not any(os.path.commonpath([os.path.realpath(r),root]) == os.path.realpath(r) for r in q['allowedRoots']): raise PermissionError('search path is outside authorized roots')
catalog=q.get('catalog')
def allowed(p):
    boundary=root
    if catalog is not None:
        # An enabled directory must not reach a sibling via a symlink.
        name=os.path.relpath(p,root).split(os.sep,1)[0]
        if name not in catalog: return False
        boundary=os.path.join(root,name)
    return os.path.commonpath([boundary,os.path.realpath(p)]) == boundary
def emit(s):
    global truncated
    if len(out) >= q['limit'] or sum(map(len,out))+len(s)>24000:
        truncated=True; return False
    out.append(s); return True
pattern=q.get('pattern','')
call_prefix='literal' not in q and bool(re.fullmatch(r'[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*\(',pattern))
try:
    regex=re.compile(re.escape(pattern) if q.get('literal') or call_prefix else pattern, re.I if q.get('ignoreCase') else 0)
except (re.error,OverflowError):
    print(json.dumps({'invalidRegex':True})); sys.exit(0)
if not os.path.exists(root): raise FileNotFoundError(q['label'])
if q['kind']=='verify':
    print(json.dumps({'lines':[],'truncated':False})); sys.exit(0)
if q['kind']=='ls':
    if not os.path.isdir(root): raise NotADirectoryError(q['label'])
    for name in sorted(catalog if catalog is not None else os.listdir(root)):
        p=os.path.join(root,name)
        if allowed(p) and not emit(name+('/' if os.path.isdir(p) else '')): break
else:
    if os.path.isfile(root): files=[root]
    else:
        files=[]
        for base,dirs,names in os.walk(root,followlinks=False):
            if base==root and catalog is not None:
                dirs[:]=[d for d in dirs if d in catalog]; names=[]
            dirs[:]=sorted(d for d in dirs if not d.startswith('.') and allowed(os.path.join(base,d)) and not os.path.islink(os.path.join(base,d)))
            if os.path.relpath(base,root).count(os.sep)>=20: dirs[:]=[]
            for name in sorted(names):
                p=os.path.join(base,name)
                if allowed(p): files.append(p)
                if len(files)>=5000: truncated=True; dirs[:]=[]; break
            if len(files)>=5000: break
    for p in files:
        rel=os.path.relpath(p,root) if os.path.isdir(root) else os.path.basename(p)
        if not fnmatch.fnmatch(rel,q.get('glob','*')) and not fnmatch.fnmatch(os.path.basename(p),q.get('glob','*')): continue
        label=q['label'].rstrip('/')+'/'+rel if os.path.isdir(root) else q['label']
        if q['kind']=='find':
            if not emit(label): break
        else:
            try:
                if os.path.getsize(p)>1048576: truncated=True; continue
                with open(p,encoding='utf-8') as f:
                    for n,line in enumerate(f,1):
                        if regex.search(line) and not emit(label+':'+str(n)+':'+line.rstrip()[:2000]): break
            except (UnicodeError,PermissionError,OSError): continue
            if len(out)>=q['limit']:
                truncated=truncated or p!=files[-1]; break
print(json.dumps({'lines':out,'truncated':truncated,'callPrefix':call_prefix}))
`;

type SearchResult = { lines: string[]; truncated: boolean; callPrefix?: boolean; invalidRegex?: boolean };

function asToolResult(result: SearchResult) {
  if (result.invalidRegex) throw new Error("Invalid regular expression. Use literal=true for plain text or correct the expression.");
  const note = result.callPrefix ? "[Matched as a literal function prefix.]\n" : "";
  const text = note + result.lines.join("\n") + (result.truncated ? "\n[Truncated: narrow the path or query.]" : "");
  return { content: [{ type: "text" as const, text }], details: { truncated: result.truncated } };
}

function searchQuery(
  args: Record<string, unknown>, kind: string, label: string, root: string,
  allowedRoots: readonly string[], catalog?: string[],
) {
  return JSON.stringify({ ...args, kind, label, root, allowedRoots, catalog,
    limit: Math.min(200, Math.max(1, Number(args.limit ?? 100))) });
}

async function searchMirror(query: string, signal?: AbortSignal): Promise<SearchResult> {
  const { stdout } = await execFileAsync("python3", ["-c", RETRIEVAL_SCRIPT, query], {
    signal, timeout: 30_000, maxBuffer: 256 * 1024, env: safeShellEnvironment(),
  });
  return JSON.parse(stdout.trim());
}

// The catalog is a read-only projection of the same skill copies as the
// sandbox mirror. Apply the tool's glob, byte and result limits once globally.
export async function searchEnabledSkills(
  kind: string, args: Record<string, unknown>, root: string,
  allowed: string[], names: string[] | undefined, signal?: AbortSignal,
) {
  const catalog = allowed.flatMap((dir, index) => {
    const name = basename(dir);
    return dirname(dir) === root && (!names || names[index] === name) ? [name] : [];
  });
  const query = searchQuery(args, kind, ".agents/skills", root, [root], [...new Set(catalog)]);
  return asToolResult(await searchMirror(query, signal));
}

export function createRetrievalTools(access: ExecutionAccess, mirror?: SandboxReadMirror): AgentTool[] {
  const descriptions = {
    grep: "Search UTF-8 files up to 1 MiB for matching lines. Returns paths, 1-based line numbers and matching text.",
    find: "Find files by name or relative path using a glob. Returns matching file paths.",
    ls: "List the entries in one directory.",
  };
  return (["grep", "find", "ls"] as const).map((kind): AgentTool => ({
    name: kind, label: kind,
    description: `${descriptions[kind]} Use an authorized Storage, resource or conversation path. Narrow the path when results are truncated.`,
    parameters: { type: "object", properties: {
      path: { type: "string", description: "Path to search. Defaults to public_data/. Resources include knowledge/ and enabled .agents/skills/." },
      ...(kind === "grep" ? {
        pattern: { type: "string", description: "Python regular expression. Use literal=true for code such as func(. Bare call prefixes default to literal search." },
        literal: { type: "boolean", description: "Treat pattern as plain text. Set false to require a valid Python regular expression." },
        ignoreCase: { type: "boolean", description: "Match case-insensitively. Defaults to false." },
      } : {}),
      ...(kind !== "ls" ? {
        glob: { type: "string", description: "Match a filename or relative path, such as *.jsonl. Defaults to *." },
      } : {}),
      limit: { type: "integer", minimum: 1, maximum: 200, description: "Maximum number of results. Defaults to 100." },
    }, required: kind === "grep" ? ["pattern"] : [], additionalProperties: false } as TSchema,
    async execute(_id, args, signal) {
      if (!isRecord(args)) throw new Error("invalid search arguments");
      const result = await runRetrieval(access, mirror, args, kind, signal);
      return asToolResult(result);
    },
  }));
}


/** The Storage mount a conversation workspace sits inside, when it has one. */
function storageMount(cwd: string | undefined): string | undefined {
  const marker = "/.pyromind-agent/";
  const index = cwd ? cwd.indexOf(marker) : -1;
  return index > 0 && cwd ? cwd.slice(0, index) : undefined;
}

async function runRetrieval(access: ExecutionAccess, mirror: SandboxReadMirror | undefined, args: Record<string, unknown>, kind: string, signal?: AbortSignal): Promise<SearchResult> {
  const label = typeof args.path === "string" ? args.path : "public_data";
  const host = mirror?.resolveAlias(label);
  const root = host ? await realpath(host) : await access.resolvePath(label, "read", signal);
  if (host && !await mirror!.containsCanonical(root)) throw new Error("search resource symlink escapes its configured root");
  // The conversation workspace and the Storage mount it sits inside, plus the
  // read-only resource roots. The removed `storage/` alias is not a scope.
  const scopes = ["public_data", "knowledge", ".agents/skills", storageMount(access.cwd)]
    .filter((path): path is string => typeof path === "string");
  const allowedRoots = host ? [root] : access.allowedReadRoots ?? (
    await Promise.all(scopes.map(async (path) => {
      try { return await access.resolvePath(path, "read", signal); } catch { return undefined; }
    }))
  ).filter((path): path is string => path !== undefined);
  const query = searchQuery(args, kind, label, root, allowedRoots);
  if (host) return searchMirror(query, signal);
  let stdout = "";
  const result = await access.operations.exec(`python3 -c ${quote(RETRIEVAL_SCRIPT)} ${quote(query)}`, access.cwd, {
    signal, timeout: 30, env: access.env,
    onData: (data) => { stdout += Buffer.from(data).toString("utf8"); if (stdout.length > 256 * 1024) throw new Error("search output exceeds limit"); },
  });
  if (result.exitCode !== 0) throw new Error(`search failed: ${stdout.slice(-2000)}`);
  return JSON.parse(stdout.trim());

}


/** Canonical checks happen in the execution plane before a child reads bytes. */
export async function verifyReadScope(access: ExecutionAccess, mirror: SandboxReadMirror | undefined, path: string, signal?: AbortSignal): Promise<void> {
  const host = mirror?.resolveAlias(path);
  if (host) {
    if (!await mirror!.containsCanonical(await realpath(host))) throw new Error("PATH_SCOPE_ERROR: resource symlink escapes its configured root");
    return;
  }
  await runRetrieval(access, mirror, { path }, "verify", signal);
}
