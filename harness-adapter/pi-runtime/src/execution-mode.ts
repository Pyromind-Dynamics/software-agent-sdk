// Recognize a small, non-expanding subset of Bash. Unknown syntax keeps legacy routing.
function inspection(words: string[]): boolean {
  const [name, ...args] = words;
  if (name === "fi") return !args.length;
  if (name === "if") return args[0] === "test" && inspection(args);
  if (name === "then") return inspection(args);
  if (!name || args.some(a => a.includes("\0"))) return false;
  switch (name) {
    case "sed":
      return args[0] === "-n" && /^\d+(?:,\d+)?p$/.test(args[1] ?? "") &&
        args.slice(2).every(a => !a.startsWith("-"));
    case "find":
      return args.length > 0 && args.every(a => !a.startsWith("-") ||
        /^-(?:type|maxdepth|mindepth|name|iname|path|print|print0)$/.test(a));
    case "sort":
      return args.every(a => !a.startsWith("-") || /^-[nruVfh]+$/.test(a));
    case "rg":
      return args.every(a => !a.startsWith("-") ||
        /^(-[niIlLwFHhscvSuoUax0]+|--(?:glob|type|files|hidden|no-ignore|line-number|no-heading|fixed-strings|ignore-case|files-with-matches)(?:=.*)?)$/.test(a));
    case "file":
      return args.every(a => !a.startsWith("-") || /^-[biL]+$/.test(a));
    default:
      return /^(test|pwd|ls|du|df|stat|cat|head|tail|wc|grep|realpath|readlink|ps|cut|sha256sum|md5sum|cksum|basename|dirname)$/.test(name);
  }
}

export function localInspection(input: string): boolean {
  if (/[$`<\r\n]/.test(input)) return false;
  const token = /[ \t]+|2>\/dev\/null(?=\s|[;|]|$)|&&|\|\||[;|]|'[^']*'|"(?:[^"\\]|\\[^"])*"|[\w./*?:=,+@%!-]+/gy;
  const command = input.trim().replace(/;$/, "").trimEnd();
  let words: string[] = [], separated = true;
  while (token.lastIndex < command.length) {
    const part = token.exec(command)?.[0];
    if (!part) return false;
    if (/^\s/.test(part)) { separated = true; continue; }
    if ([";", "|", "&&", "||"].includes(part)) {
      if (!inspection(words)) return false;
      words = [];
      separated = true;
      continue;
    }
    if (!separated) return false;
    separated = false;
    if (part === "2>/dev/null") continue;
    if (/^['"]/.test(part)) {
      if (!words.length) return false;
      words.push(part.slice(1, -1));
    } else words.push(part);
  }
  return inspection(words);
}

// Bind only this shell's Python entry points. Do not rewrite heredoc content,
// shadow other binaries on PATH, or change an explicitly selected interpreter.
export function sdkPythonCommand(command: string, explicit: boolean): string {
  // Default routing also covers unrelated legacy scripts. Only opt these in
  // for direct Python commands with an inline SDK import.
  if (!explicit && (!/^\s*python3?\s/.test(command) ||
      !/\b(?:import|from)\s+(?:pyromind_common|pyromind_sdk)\b/.test(command))) return command;
  return 'python() { "$PYROMIND_SDK_PYTHON" "$@"; }\n' +
    'python3() { "$PYROMIND_SDK_PYTHON" "$@"; }\n' + command;
}

export function isolatedCommand(command: string, sdk: boolean): string {
  const quoted = "'" + command.replaceAll("'", "'\\''") + "'";
  const python = sdk ? ' PYROMIND_SDK_PYTHON="$PYROMIND_SDK_PYTHON" PYROMIND_SESSION_ROOT="$PWD"' : "";
  return '/usr/bin/env -i PATH="$PATH" HOME="$HOME" LANG=C.UTF-8 PYTHONDONTWRITEBYTECODE=1' +
    python + " /bin/bash --noprofile --norc -c " + quoted;
}
