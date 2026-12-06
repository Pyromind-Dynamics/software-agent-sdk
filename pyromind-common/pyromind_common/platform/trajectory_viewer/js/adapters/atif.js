// Adapter: Harbor ATIF trajectory JSON → EpisodeDocument (canonical path).
// Wire / dump payloads are coerced to ATIF first via TrajAtif.coerce.
// Inspired by ATIF-trajectory-viewer (Apache-2.0); not a React UI port.
(function () {
  function contentParts(message, assets) {
    if (message == null) return { parts: [], text: "" };
    if (typeof message === "string") {
      return TrajNormalize.contentToParts(message, assets);
    }
    if (Array.isArray(message)) {
      const asBlocks = message.map((p) => {
        if (!p || typeof p !== "object") return p;
        if (p.type === "image" || p.type === "image_url") {
          const src = p.source || p.image_url || p;
          const url = (typeof src === "string")
            ? src
            : (src.url || src.path || src.image || src.src || src.data || null);
          return { type: "image_url", image_url: { url: url, mime: src.media_type || src.mime_type || src.mime } };
        }
        if (p.type === "text" || p.text != null) {
          return { type: "text", text: String(p.text || "") };
        }
        return p;
      });
      return TrajNormalize.contentToParts(asBlocks, assets);
    }
    return TrajNormalize.contentToParts(String(message), assets);
  }

  function mapSource(source) {
    const s = String(source || "").toLowerCase();
    if (s === "agent") return "assistant";
    if (s === "user" || s === "system" || s === "tool") return s;
    return s || "assistant";
  }

  function liftExtraMeta(extra) {
    if (!extra || typeof extra !== "object") return {};
    const keys = (window.TrajAtif && TrajAtif.ROOT_EXTRA_KEYS) || [];
    const out = {};
    keys.forEach((k) => {
      if (extra[k] !== undefined) out[k] = extra[k];
    });
    return out;
  }

  function stepParts(step, assets) {
    const extra = (step && step.extra) || {};
    if (Array.isArray(extra.parts) && extra.parts.length) return extra.parts.slice();
    const parts = [];
    if (step.reasoning_content) {
      parts.push({ type: "reasoning", text: String(step.reasoning_content) });
    }
    const cp = contentParts(step.message, assets);
    parts.push.apply(parts, cp.parts);
    const toolCalls = step.tool_calls || [];
    if (toolCalls.length) {
      parts.push({
        type: "tool_call",
        calls: toolCalls.map((tc) => {
          let args = tc.arguments != null ? tc.arguments : tc.args;
          if (typeof args === "string") {
            try { args = JSON.parse(args); } catch (_e) { args = { raw: args }; }
          }
          if (!args || typeof args !== "object" || Array.isArray(args)) args = { value: args };
          const call = { name: String(tc.function_name || tc.name || "?"), args: args };
          if (tc.tool_call_id) call.id = String(tc.tool_call_id);
          return call;
        }),
      });
    }
    return parts;
  }

  function pushObservations(step, turn, messages, assets) {
    const obs = step.observation;
    if (!obs) return;
    const results = obs.results || (obs.content != null ? [{ content: obs.content }] : []);
    (Array.isArray(results) ? results : [results]).forEach((r) => {
      const extra = (r && r.extra) || {};
      const toolTurn = extra.turn != null ? extra.turn : turn;
      if (Array.isArray(extra.parts) && extra.parts.length) {
        const text = extra.parts.map((p) => (p && p.type === "text") ? String(p.text || "") : "").join("");
        messages.push({
          role: "tool",
          turn: toolTurn,
          content: text || (r.content != null && typeof r.content !== "object" ? String(r.content) : ""),
          parts: extra.parts,
        });
        return;
      }
      const body = (r && typeof r === "object")
        ? (r.content != null ? r.content : r)
        : r;
      const op = contentParts(body, assets);
      messages.push({
        role: "tool",
        turn: toolTurn,
        content: op.text,
        parts: op.parts,
      });
    });
  }

  /**
   * @param {object} input ATIF root, or wire/dump payload (auto-coerced)
   */
  function atifAdapter(input, opts) {
    const root = (window.TrajAtif && TrajAtif.coerce)
      ? TrajAtif.coerce(input)
      : (input || {});
    const steps = root.steps || [];
    const assets = [];
    const messages = [];
    let turn = 0;

    steps.forEach((step) => {
      if (!step || typeof step !== "object") return;
      const extra = step.extra || {};
      const role = extra.role ? String(extra.role) : mapSource(step.source);
      const parts = stepParts(step, assets);

      // Tool output with no agent inference (orphan tool row, or a repaired source:"tool").
      if (extra.orphan_tool || (step.llm_call_count === 0 && step.observation)) {
        pushObservations(step, turn || 1, messages, assets);
        return;
      }

      if (role === "assistant") {
        if (extra.rejected) {
          messages.push({
            role: "assistant",
            turn: null,
            rejected: true,
            finish_reason: extra.finish_reason,
            parts: parts,
          });
          pushObservations(step, null, messages, assets);
          return;
        }
        // 1-based by agent-step order. Chips use the same ordinal (i+1);
        // dump arrays stay 0-indexed and are not copied onto the message.
        turn += 1;
        messages.push({ role: "assistant", turn: turn, parts: parts });
        pushObservations(step, turn, messages, assets);
        return;
      }

      const cp = contentParts(step.message, assets);
      const msg = {
        role: role,
        content: cp.text,
        parts: parts.length ? parts : cp.parts,
      };
      if (extra.kind) msg.kind = extra.kind;
      if (extra.interrupt) msg.interrupt = extra.interrupt;
      messages.push(msg);
    });

    const agent = root.agent || {};
    const fromExtra = liftExtraMeta(root.extra);
    const meta = Object.assign({
      n_segments: 1,
    }, fromExtra, {
      n_assistant_turns: turn,
      has_system: messages.some((m) => m.role === "system"),
      n_messages: messages.length,
      n_segments: fromExtra.n_segments != null ? fromExtra.n_segments : 1,
      atif_schema: root.schema_version,
      agent_name: agent.name,
      agent_version: agent.version,
      session_id: root.session_id,
      trajectory_id: root.trajectory_id,
      agent: agent.name,
    }, (opts && opts.meta) || {});
    if (root.notes && meta.note == null) meta.note = root.notes;

    let doc = TrajSchema.emptyEpisode({
      id: String((opts && opts.id) || root.trajectory_id || root.session_id || meta.rollout_id || ""),
      layout: "chat",
      adapters_used: ["atif"],
      meta: meta,
      messages: messages,
      assets: assets,
      extensions: { atif: root },
    });

    if (window.TrajStage && typeof TrajStage.enrichEpisode === "function") {
      doc = TrajStage.enrichEpisode(doc, { fromAtif: root });
    }

    return TrajSchema.toApi(doc);
  }

  window.TrajAdapters = window.TrajAdapters || {};
  window.TrajAdapters.atif = atifAdapter;
})();
