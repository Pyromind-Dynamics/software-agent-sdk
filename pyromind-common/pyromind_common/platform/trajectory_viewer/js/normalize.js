// OpenAI-style wire → multimodal parts (preserves image_url / media).
(function () {
  function flattenText(content) {
    if (typeof content === "string") return content;
    if (Array.isArray(content)) {
      return content.map((b) => {
        if (typeof b === "string") return b;
        if (b && typeof b === "object" && b.text) return String(b.text);
        return "";
      }).join("");
    }
    return content == null ? "" : String(content);
  }

  function mediaFromBlock(block, assets) {
    const btype = String(block.type || "");
    let url = null;
    let mime = null;
    let label = null;

    if (["image_url", "input_image", "image"].indexOf(btype) >= 0) {
      let raw = block.image_url || block.image || block.source || block;
      if (typeof raw === "string") {
        url = raw;
      } else if (raw && typeof raw === "object") {
        url = raw.url || raw.path || raw.src || raw.data || null;
        if (!url && raw.source && typeof raw.source === "object") url = raw.source.url;
        if (!url && raw.data && raw.media_type) {
          url = "data:" + raw.media_type + ";base64," + raw.data;
          mime = String(raw.media_type);
        }
        mime = mime || (raw.mime || raw.media_type || null);
      }
      label = block.detail || block.label || null;
    } else if (btype === "media" || block.url || block.asset_id) {
      if (block.asset_id) {
        return {
          type: "media",
          asset_id: String(block.asset_id),
          url: block.url || null,
          mime: block.mime || null,
          label: block.label || null,
        };
      }
      url = block.url || null;
      mime = block.mime || null;
      label = block.label || null;
    } else {
      return null;
    }
    if (!url) return null;
    url = String(url);
    const assetId = "a" + assets.length;
    assets.push({
      id: assetId,
      mime: mime || null,
      url: url.indexOf("data:") === 0 ? null : url,
      data_uri: url.indexOf("data:") === 0 ? url : null,
      label: label || null,
      tags: [],
    });
    return { type: "media", asset_id: assetId, url: url, mime: mime, label: label };
  }

  function contentToParts(content, assets) {
    const bag = assets || [];
    if (content == null) return { parts: [], text: "" };
    if (typeof content === "string") {
      return {
        parts: content.trim() ? [{ type: "text", text: content }] : [],
        text: content,
      };
    }
    if (!Array.isArray(content)) {
      const text = String(content);
      return {
        parts: text.trim() ? [{ type: "text", text: text }] : [],
        text: text,
      };
    }
    const parts = [];
    const texts = [];
    content.forEach((block) => {
      if (typeof block === "string") {
        if (block.trim()) {
          parts.push({ type: "text", text: block });
          texts.push(block);
        }
        return;
      }
      if (!block || typeof block !== "object") return;
      const btype = String(block.type || "");
      const isTextish = btype === "text" || btype === "input_text"
        || ("text" in block && ["image_url", "image", "input_image", "media"].indexOf(btype) < 0);
      if (isTextish) {
        const t = String(block.text || "");
        if (t) {
          parts.push({ type: "text", text: t });
          texts.push(t);
        }
        return;
      }
      const media = mediaFromBlock(block, bag);
      if (media) {
        parts.push(media);
        return;
      }
      if (btype === "json" || "json" in block) {
        parts.push({ type: "json", value: block.json !== undefined ? block.json : (block.value !== undefined ? block.value : block) });
        return;
      }
      parts.push({ type: "json", value: block, label: btype || "block" });
    });
    return { parts: parts, text: texts.join("") };
  }

  function toolCallParts(toolCalls) {
    const calls = [];
    (toolCalls || []).forEach((tc) => {
      if (!tc || typeof tc !== "object") return;
      const fn = (tc.function && typeof tc.function === "object") ? tc.function : {};
      let args = fn.arguments;
      if (typeof args === "string") {
        try { args = JSON.parse(args); } catch (_e) { args = { raw: args }; }
      }
      if (!args || typeof args !== "object") args = { value: args };
      calls.push({ name: String(fn.name || "?"), args: args });
    });
    return calls.length ? [{ type: "tool_call", calls: calls }] : [];
  }

  function sideParts(side, label, assets) {
    const parts = [];
    const raw = side.raw_output;
    const reasoning = (typeof raw === "string" && raw.trim())
      ? raw
      : side.reasoning_content;
    if (reasoning) {
      parts.push({ type: "reasoning", label: label + " · thinking", text: String(reasoning) });
    }
    const cp = contentToParts(side.content, assets);
    cp.parts.forEach((p) => {
      if (p.type === "text" && label) {
        parts.push(Object.assign({}, p, { label: label + " · answer" }));
      } else {
        parts.push(p);
      }
    });
    return parts.concat(toolCallParts(side.tool_calls));
  }

  function assistantParts(m, assets) {
    const slm = (m.slm && typeof m.slm === "object") ? m.slm : null;
    const llm = (m.llm && typeof m.llm === "object") ? m.llm : null;
    if (slm || llm) {
      const parts = [];
      if (slm) parts.push.apply(parts, sideParts(slm, "slm", assets));
      if (llm) parts.push.apply(parts, sideParts(llm, "llm", assets));
      if (parts.length) return parts;
    }
    const parts = [];
    if (m.reasoning_content) {
      parts.push({ type: "reasoning", text: String(m.reasoning_content) });
    }
    parts.push.apply(parts, contentToParts(m.content, assets).parts);
    parts.push.apply(parts, toolCallParts(m.tool_calls));
    return parts;
  }

  function rejectedAssistant(m, assets) {
    const extra = m.extra;
    const response = (extra && typeof extra === "object") ? extra.response : null;
    if (!response || typeof response !== "object") return null;
    const choices = response.choices || [];
    for (let i = 0; i < choices.length; i++) {
      const choice = choices[i];
      if (!choice || typeof choice !== "object") continue;
      const wire = choice.message;
      if (!wire || typeof wire !== "object") continue;
      const parts = assistantParts(wire, assets);
      if (parts.length) {
        return { parts: parts, finish_reason: choice.finish_reason };
      }
    }
    return null;
  }

  function normalizeWireMessages(raw) {
    const messages = [];
    const assets = [];
    let turn = 0;
    let hasSystem = false;
    (raw || []).forEach((m) => {
      if (!m || typeof m !== "object") return;
      const role = String(m.role || "?");
      const content = m.content;
      if (role === "system") {
        hasSystem = true;
        const cp = contentToParts(content, assets);
        messages.push({ role: "system", content: cp.text, parts: cp.parts });
        return;
      }
      if (role === "user") {
        const extra = m.extra;
        const interrupt = (extra && typeof extra === "object") ? extra.interrupt_type : null;
        if (!interrupt) {
          const cp = contentToParts(content, assets);
          const msg = { role: "user", content: cp.text, parts: cp.parts };
          if (m.kind) msg.kind = m.kind;
          messages.push(msg);
          return;
        }
        const rejected = rejectedAssistant(m, assets);
        if (rejected) {
          messages.push({
            role: "assistant",
            turn: null,
            rejected: true,
            finish_reason: rejected.finish_reason,
            parts: rejected.parts,
          });
        }
        const cp = contentToParts(content, assets);
        messages.push({
          role: "user",
          content: cp.text,
          parts: cp.parts,
          interrupt: String(interrupt),
        });
        return;
      }
      if (role === "assistant") {
        if (Array.isArray(m.parts) && m.parts.length && m.turn != null) {
          let parts = m.parts.slice();
          if (content && !parts.some((p) => p && p.type === "media")) {
            contentToParts(content, assets).parts.forEach((p) => {
              if (p.type === "media") parts.push(p);
            });
          }
          // m.turn is 1-based; ``turn`` tracks max id (= count when contiguous).
          turn = Math.max(turn, Number(m.turn));
          messages.push({ role: "assistant", turn: Number(m.turn), parts: parts });
          return;
        }
        // 1-based when source omitted turn (ATIF / Episode convention).
        turn += 1;
        messages.push({
          role: "assistant",
          turn: turn,
          parts: assistantParts(m, assets),
        });
        return;
      }
      if (role === "tool") {
        const cp = contentToParts(content, assets);
        messages.push({
          role: "tool",
          turn: (typeof m.turn === "number" && m.turn >= 1) ? m.turn : Math.max(1, turn),
          content: cp.text,
          parts: cp.parts,
        });
        return;
      }
      const cp = contentToParts(content, assets);
      messages.push({ role: role, content: cp.text, parts: cp.parts });
    });
    return { messages: messages, assets: assets, has_system: hasSystem, n_assistant_turns: turn };
  }

  window.TrajNormalize = {
    flattenText,
    contentToParts,
    toolCallParts,
    assistantParts,
    normalizeWireMessages,
  };
})();
