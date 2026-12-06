// File-mutation inference from shell / edit tool calls.
// Adapted from ATIF-trajectory-viewer src/lib/stage.ts (Apache-2.0, Lin Shi).
// Rewritten for our EpisodeDocument extensions.fs — not a UI port.
(function () {
  function stripQuotes(s) {
    const t = String(s || "");
    if ((t[0] === "'" || t[0] === '"') && t[t.length - 1] === t[0]) {
      return t.slice(1, -1);
    }
    return t;
  }

  function splitShellStatements(command) {
    // Keep heredoc bodies intact: split on ; or && / || outside of heredocs is hard;
    // use a light split on newlines that look like new statements.
    const lines = String(command || "").split(/\n/);
    const stmts = [];
    let buf = [];
    let heredocTag = null;
    lines.forEach((line) => {
      if (heredocTag) {
        buf.push(line);
        if (line.trim() === heredocTag) {
          stmts.push(buf.join("\n"));
          buf = [];
          heredocTag = null;
        }
        return;
      }
      const hd = line.match(/<<\s*-?\s*['"]?(\w+)['"]?\s*/);
      if (hd) {
        heredocTag = hd[1];
        buf.push(line);
        return;
      }
      if (/^\s*$/.test(line) && buf.length) {
        stmts.push(buf.join("\n"));
        buf = [];
        return;
      }
      buf.push(line);
    });
    if (buf.length) stmts.push(buf.join("\n"));
    return stmts.length ? stmts : [String(command || "")];
  }

  /**
   * Best-effort shell write detection (heredoc / echo / tee / cp / mv / rm / sed -i).
   * @returns {{path:string, op:string, content?:string, summary:string}[]}
   */
  function parseShellWrites(command) {
    if (!command) return [];
    const out = [];
    splitShellStatements(command).forEach((stmt) => {
      const s = stmt.trim();
      if (!s) return;

      const hd1 = s.match(/^(?:\w+\s+)*?(?:cat|tee)\s+(>>?)\s*(\S+)\s*<<\s*(-?)\s*(['"]?)(\w+)\4\s*\n([\s\S]*?)\n\5\s*$/);
      if (hd1) {
        let body = hd1[6];
        if (hd1[3] === "-") body = body.split("\n").map((l) => l.replace(/^\t+/, "")).join("\n");
        out.push({
          path: stripQuotes(hd1[2]),
          op: hd1[1] === ">>" ? "append" : "create",
          content: body,
          summary: "shell heredoc write",
        });
        return;
      }
      const hd2 = s.match(/^(?:\w+\s+)*?(?:cat|tee)\s*<<\s*(-?)\s*(['"]?)(\w+)\2\s*(>>?)\s*(\S+)\s*\n([\s\S]*?)\n\3\s*$/);
      if (hd2) {
        let body = hd2[6];
        if (hd2[1] === "-") body = body.split("\n").map((l) => l.replace(/^\t+/, "")).join("\n");
        out.push({
          path: stripQuotes(hd2[5]),
          op: hd2[4] === ">>" ? "append" : "create",
          content: body,
          summary: "shell heredoc write",
        });
        return;
      }
      const ep = s.match(/^(echo|printf)(?:\s+-\w+)?\s+(.+?)\s*(>>?)\s*(\S+)\s*$/);
      if (ep) {
        let body = stripQuotes(ep[2].trim());
        if (ep[1] === "echo") body += "\n";
        else body = body.replace(/\\n/g, "\n");
        out.push({
          path: stripQuotes(ep[4]),
          op: ep[3] === ">>" ? "append" : "create",
          content: body,
          summary: ep[1] + " redirect",
        });
        return;
      }
      const tee = s.match(/\|\s*tee(\s+-a)?\s+(\S.*)$/);
      if (tee) {
        tee[2].split(/\s+/).filter(Boolean).forEach((p) => {
          out.push({
            path: stripQuotes(p),
            op: tee[1] ? "append" : "create",
            summary: "tee",
          });
        });
        return;
      }
      const cp = s.match(/^cp(?:\s+-\w+)*\s+(\S+)\s+(\S+)\s*$/);
      if (cp) {
        out.push({ path: stripQuotes(cp[2]), op: "create", summary: "cp" });
        return;
      }
      const mv = s.match(/^mv(?:\s+-\w+)*\s+(\S+)\s+(\S+)\s*$/);
      if (mv) {
        out.push({ path: stripQuotes(mv[1]), op: "delete", summary: "mv src" });
        out.push({ path: stripQuotes(mv[2]), op: "create", summary: "mv dst" });
        return;
      }
      const rm = s.match(/^rm(?:\s+-\w+)*\s+(\S.*)$/);
      if (rm) {
        rm[1].split(/\s+/).filter(Boolean).forEach((p) => {
          out.push({ path: stripQuotes(p), op: "delete", summary: "rm" });
        });
        return;
      }
      const mk = s.match(/^mkdir(?:\s+-\w+)*\s+(\S.*)$/);
      if (mk) {
        mk[1].split(/\s+/).filter(Boolean).forEach((p) => {
          out.push({ path: stripQuotes(p), op: "mkdir", summary: "mkdir" });
        });
        return;
      }
      const sed = s.match(/^sed\s+(-i(?:\.\w+)?)\s+.*?\s+(\S+)\s*$/);
      if (sed) {
        out.push({ path: stripQuotes(sed[2]), op: "edit", summary: "sed -i" });
      }
    });
    return out;
  }

  const BASH_RE = /(^|_)(bash|shell|terminal|run_command|run_shell_command|exec|execute)(_|$)/i;
  const EDIT_RE = /(^|_)(edit|write|replace|str_replace|write_file|create_file|edit_file|replace_file|apply_patch|insert)(_|$)/i;

  function mutationsFromToolCall(call) {
    const name = String(call.name || "");
    const args = call.args || {};
    const out = [];
    if (BASH_RE.test(name)) {
      const cmd = args.command || args.cmd || args.script || args.code || "";
      return parseShellWrites(String(cmd));
    }
    if (EDIT_RE.test(name)) {
      const path = args.path || args.file_path || args.file || args.target || args.filename;
      if (path) {
        const op = /write|create/i.test(name) ? "create" : "edit";
        out.push({
          path: String(path),
          op: op,
          content: args.content || args.new_str || args.new_string || undefined,
          summary: name,
        });
      }
    }
    return out;
  }

  function collectFromMessages(messages) {
    const nodes = new Map();
    (messages || []).forEach((m) => {
      (m.parts || []).forEach((p) => {
        if (!p || p.type !== "tool_call") return;
        (p.calls || []).forEach((c) => {
          mutationsFromToolCall(c).forEach((w) => {
            const prev = nodes.get(w.path);
            nodes.set(w.path, {
              path: w.path,
              op: w.op,
              status: w.op === "delete" ? "deleted" : (prev ? "modified" : "created"),
              summary: w.summary || w.op,
              content: w.content != null ? w.content : (prev && prev.content),
            });
          });
        });
      });
    });
    return Array.from(nodes.values());
  }

  function enrichEpisode(doc, _opts) {
    const episode = Object.assign({}, doc || {});
    const nodes = collectFromMessages(episode.messages);
    if (!nodes.length) return episode;
    episode.extensions = Object.assign({}, episode.extensions || {}, {
      fs: { nodes: nodes },
    });
    // Attach a file_tree part on a trailing system-less annotation message
    // only when none exists — chat layout renders it at the end via extensions.
    return episode;
  }

  window.TrajStage = {
    parseShellWrites,
    mutationsFromToolCall,
    collectFromMessages,
    enrichEpisode,
  };
})();
