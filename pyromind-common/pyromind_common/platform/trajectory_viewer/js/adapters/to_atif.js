// OpenAI wire / rollout conversation → valid ATIF-v1.7.
// Domain fields that the spec does not model live in extra (root, step, observation).
(function () {
  const SOURCES = { system: 1, user: 1, agent: 1 };

  const ROOT_EXTRA_KEYS = [
    "run", "instance_id", "live", "task", "exit_status", "model_stats",
    "updated_at", "idle_sec", "rollout_id", "label", "prompt_variant",
    "prompt_lang", "problem_statement", "note", "problems", "n_segments",
    "has_system", "mini_version", "sid",
    "group_index", "sample_index", "forks", "iteration", "row",
    "total_reward", "a_e", "turn_adv", "turn_as", "turn_resid", "gigpo",
    "turn_rewards", "turn_labels", "turn_protocol",
    "offload_count", "offload_outside_think_count", "offload_turn_adv_cap",
    "small_prompt_tokens", "small_output_tokens",
    "glm_input_tokens", "glm_output_tokens", "glm_error_count",
    "timeout", "truncated", "empty_patch", "success",
    "response_length", "num_turns", "status", "protocol",
    "n_assistant_turns", "n_messages", "replay_steps",
  ];

  function isAtif(doc) {
    if (!doc || typeof doc !== "object" || Array.isArray(doc)) return false;
    const sv = String(doc.schema_version || "").toUpperCase();
    if (sv.startsWith("ATIF") && Array.isArray(doc.steps)) return true;
    const steps = doc.steps;
    if (!Array.isArray(steps) || !steps.length) return false;
    const first = steps[0];
    return !!(first && (
      ((first.step_id != null || first.message != null) && SOURCES[first.source]) ||
      (doc.trajectory_id && typeof first.role === "string" && first.content != null)
    ));
  }

  function defined(obj) {
    const out = {};
    Object.keys(obj || {}).forEach((k) => {
      if (obj[k] !== undefined) out[k] = obj[k];
    });
    return out;
  }

  function pick(flat, keys) {
    const out = {};
    keys.forEach((k) => {
      if (flat && flat[k] !== undefined) out[k] = flat[k];
    });
    return out;
  }

  function asArgs(value) {
    if (value && typeof value === "object" && !Array.isArray(value)) return value;
    if (typeof value === "string") {
      try {
        const parsed = JSON.parse(value);
        if (parsed && typeof parsed === "object" && !Array.isArray(parsed)) return parsed;
        return { value: parsed };
      } catch (_e) {
        return { raw: value };
      }
    }
    if (value == null) return {};
    return { value: value };
  }

  function imagePart(url, mime) {
    return {
      type: "image",
      source: {
        media_type: mime || "image/png",
        path: url || "",
      },
    };
  }

  /**
   * Viewer parts → ATIF message + reasoning.
   * Text and images become the message. Labels, json, video, and multi-block
   * reasoning stay in extra.parts so the viewer can round-trip them.
   */
  function projectParts(parts, fallbackContent) {
    const reasoning = [];
    const texts = [];
    const images = [];
    let lossless = false;
    let reasoningBlocks = 0;
    (parts || []).forEach((p) => {
      if (!p || typeof p !== "object") return;
      if (p.type === "reasoning") {
        reasoningBlocks += 1;
        if (p.label) lossless = true;
        reasoning.push(String(p.text || ""));
        return;
      }
      if (p.type === "text") {
        if (p.label) lossless = true;
        texts.push(String(p.text || ""));
        return;
      }
      if (p.type === "tool_call") return;
      if (p.type === "media" || p.type === "image" || p.type === "image_url") {
        const mime = String(p.mime || (p.source && p.source.media_type) || "image/png");
        const url = p.url || p.data_uri || (p.source && (p.source.path || p.source.url)) || "";
        if (mime.indexOf("image/") !== 0) {
          lossless = true;
          return;
        }
        images.push(imagePart(url, mime));
        return;
      }
      lossless = true;
    });
    if (reasoningBlocks > 1) lossless = true;
    let message;
    if (images.length) {
      message = texts.map((t) => ({ type: "text", text: t })).concat(images);
    } else if (texts.length) {
      message = texts.join("");
    } else if (typeof fallbackContent === "string") {
      message = fallbackContent;
    } else {
      message = "";
    }
    return {
      message: message,
      reasoning_content: reasoning.join("\n\n") || undefined,
      lossless: lossless,
    };
  }

  function toolCallsFromParts(parts, stepId) {
    const calls = [];
    (parts || []).forEach((p) => {
      if (!p || p.type !== "tool_call") return;
      (p.calls || []).forEach((c) => {
        calls.push({
          tool_call_id: String(c.id || c.tool_call_id || ("call_" + stepId + "_" + calls.length)),
          function_name: String((c && c.name) || "?"),
          arguments: asArgs(c && c.args),
        });
      });
    });
    return calls;
  }

  function sideLabels(parts) {
    const sides = {};
    (parts || []).forEach((p) => {
      const label = String((p && p.label) || "");
      if (label.indexOf("slm") === 0) sides.slm = 1;
      if (label.indexOf("llm") === 0) sides.llm = 1;
    });
    return Object.keys(sides).length;
  }

  function observationResult(toolMsg, callId) {
    const parts = toolMsg.parts || [];
    const projected = projectParts(parts, toolMsg.content);
    const result = { content: projected.message === undefined ? "" : projected.message };
    if (callId) result.source_call_id = callId;
    const extra = {};
    if (projected.lossless && parts.length) extra.parts = parts;
    if (toolMsg.turn != null) extra.turn = toolMsg.turn;
    if (Object.keys(extra).length) result.extra = extra;
    return result;
  }

  function userOrSystemStep(m, stepId) {
    const role = m.role === "system" ? "system" : "user";
    const projected = projectParts(m.parts, m.content);
    const step = {
      step_id: stepId,
      source: role,
      message: projected.message,
    };
    const extra = {};
    if (m.kind) extra.kind = m.kind;
    if (m.interrupt) extra.interrupt = m.interrupt;
    if (role === "user" && m.role && m.role !== "user") extra.role = m.role;
    if ((projected.lossless || projected.reasoning_content) && (m.parts || []).length) {
      extra.parts = m.parts;
    }
    if (Object.keys(extra).length) step.extra = extra;
    return step;
  }

  function agentStep(m, stepId, toolMsgs) {
    const parts = m.parts || [];
    const projected = projectParts(parts, m.content);
    const toolCalls = toolCallsFromParts(parts, stepId);
    const results = toolMsgs.map((tm, idx) => {
      const id = toolCalls[idx] ? toolCalls[idx].tool_call_id : undefined;
      return observationResult(tm, id);
    });
    const step = {
      step_id: stepId,
      source: "agent",
      message: projected.message,
    };
    if (projected.reasoning_content) step.reasoning_content = projected.reasoning_content;
    if (toolCalls.length) step.tool_calls = toolCalls;
    if (results.length) step.observation = { results: results };
    const sides = sideLabels(parts);
    step.llm_call_count = sides > 1 ? sides : 1;
    const extra = {};
    if (m.rejected) {
      extra.rejected = true;
      if (m.finish_reason) extra.finish_reason = m.finish_reason;
    } else if (m.turn != null) {
      extra.turn = m.turn;
    }
    if (projected.lossless && parts.length) extra.parts = parts;
    if (Object.keys(extra).length) step.extra = extra;
    return step;
  }

  function orphanToolStep(m, stepId) {
    return {
      step_id: stepId,
      source: "agent",
      message: "",
      llm_call_count: 0,
      observation: { results: [observationResult(m)] },
      extra: defined({
        orphan_tool: true,
        turn: m.turn,
        parts: (m.parts && m.parts.length) ? m.parts : undefined,
      }),
    };
  }

  function stepsFromMessages(messages) {
    const steps = [];
    let stepId = 0;
    let i = 0;
    const list = messages || [];
    while (i < list.length) {
      const m = list[i];
      if (!m || typeof m !== "object") { i += 1; continue; }
      const role = String(m.role || "");
      if (role === "assistant") {
        const tools = [];
        let j = i + 1;
        if (!m.rejected) {
          while (j < list.length && list[j] && list[j].role === "tool") {
            const tm = list[j];
            if (m.turn != null && tm.turn != null && Number(tm.turn) !== Number(m.turn)) break;
            tools.push(tm);
            j += 1;
          }
        }
        stepId += 1;
        steps.push(agentStep(m, stepId, tools));
        i = tools.length ? j : i + 1;
        continue;
      }
      if (role === "tool") {
        stepId += 1;
        steps.push(orphanToolStep(m, stepId));
        i += 1;
        continue;
      }
      stepId += 1;
      steps.push(userOrSystemStep(m, stepId));
      i += 1;
    }
    return steps;
  }

  function replaySteps(flat) {
    if (Array.isArray(flat.replay_steps)) return flat.replay_steps;
    if (!Array.isArray(flat.steps) || !flat.steps.length) return undefined;
    const first = flat.steps[0];
    if (first && first.step_id != null && SOURCES[first.source]) return undefined;
    return flat.steps;
  }

  function build(flat, messages, opts) {
    const o = opts || {};
    const replay = replaySteps(flat);
    const extra = defined(Object.assign(
      { source: o.source || "openai_wire" },
      pick(flat, ROOT_EXTRA_KEYS),
      replay ? { replay_steps: replay } : {},
    ));
    const agentName = flat.agent || o.agent || "rsi-agent";
    const doc = {
      schema_version: "ATIF-v1.7",
      agent: {
        name: String(agentName),
        version: String(flat.mini_version || "0"),
      },
      steps: stepsFromMessages(messages),
      extra: extra,
    };
    const sessionId = flat.sid || flat.session_id;
    if (sessionId) doc.session_id = String(sessionId);
    const trajId = flat.id || flat.rollout_id
      || (flat.run && flat.instance_id ? flat.run + "/" + flat.instance_id : "");
    if (trajId) doc.trajectory_id = String(trajId);
    if (flat.note) doc.notes = String(flat.note);
    return doc;
  }

  function normalizedMessages(flat) {
    const list = flat.messages || [];
    if (window.TrajNormalize && typeof TrajNormalize.normalizeWireMessages === "function") {
      return TrajNormalize.normalizeWireMessages(list);
    }
    return { messages: list, has_system: list.some((m) => m && m.role === "system") };
  }

  function ensureValid(root) {
    const src = root || {};
    const agent = (src.agent && typeof src.agent === "object")
      ? src.agent
      : { name: String(src.agent || "agent") };
    const steps = (src.steps || []).map((step, idx) => {
      const s = Object.assign({}, step || {});
      if (s.step_id == null) s.step_id = idx + 1;
      const source = s.source ?? s.role;
      s.source = source === "assistant" ? "agent" : source;
      s.message = s.message ?? s.content ?? "";
      if (!SOURCES[s.source]) {
        if (s.source === "tool") {
          return {
            step_id: s.step_id,
            source: "agent",
            message: "",
            llm_call_count: 0,
            observation: { results: [{ content: s.message || "" }] },
            extra: Object.assign({ orphan_tool: true }, s.extra || {}),
          };
        }
        s.extra = Object.assign({ role: s.source || "user" }, s.extra || {});
        s.source = "user";
      }
      if (Array.isArray(s.tool_calls)) {
        s.tool_calls = s.tool_calls.map((tc, i) => {
          const call = tc || {};
          const out = {
            tool_call_id: String(call.tool_call_id || call.id || ("call_" + s.step_id + "_" + i)),
            function_name: String(call.function_name || call.name || "?"),
            arguments: asArgs(call.arguments != null ? call.arguments : call.args),
          };
          if (call.extra) out.extra = call.extra;
          return out;
        });
      }
      if (s.llm_call_count === 0) {
        delete s.reasoning_content;
        delete s.metrics;
      }
      return s;
    });
    const doc = Object.assign({}, src, {
      schema_version: String(src.schema_version || "ATIF-v1.7").indexOf("ATIF") === 0
        ? src.schema_version
        : "ATIF-v1.7",
      agent: {
        name: String(agent.name || "agent"),
        version: String(agent.version || "0"),
      },
      steps: steps,
    });
    if (agent.model_name) doc.agent.model_name = agent.model_name;
    if (agent.tool_definitions) doc.agent.tool_definitions = agent.tool_definitions;
    if (agent.extra) doc.agent.extra = agent.extra;
    return doc;
  }

  function fromOpenAIWire(payload, opts) {
    const flat = Array.isArray(payload) ? { messages: payload } : (payload || {});
    if (isAtif(flat)) return ensureValid(flat);
    const norm = normalizedMessages(flat);
    const merged = Object.assign({}, flat);
    if (merged.has_system == null) merged.has_system = !!norm.has_system;
    return build(merged, norm.messages, opts);
  }

  function fromRolloutDump(payload) {
    return fromOpenAIWire(payload || {}, { source: "rollout_dump", agent: (payload || {}).agent });
  }

  function coerce(payload) {
    if (isAtif(payload)) return ensureValid(payload);
    const p = payload || {};
    if (p.rollout_id != null || p.prompt_variant != null || p.problem_statement != null) {
      return fromRolloutDump(p);
    }
    return fromOpenAIWire(p, { source: "openai_wire" });
  }

  window.TrajAtif = {
    isAtif,
    fromOpenAIWire,
    fromRolloutDump,
    coerce,
    ROOT_EXTRA_KEYS,
  };
})();
