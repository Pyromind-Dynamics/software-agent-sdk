// Built-in multimodal chat layout + part renderers (text / reasoning / tool_call / media / json).
(function () {
  const reg = window.TrajRegistry;
  if (!reg) return;

  function resolveUrl(part, ctx) {
    if (part.url) return String(part.url);
    if (part.data_uri) return String(part.data_uri);
    const id = part.asset_id;
    if (!id) return "";
    const assets = (ctx && ctx.assets) || {};
    const a = assets[id];
    if (!a) return "";
    return String(a.url || a.data_uri || "");
  }

  function mimeOf(part, ctx) {
    if (part.mime) return String(part.mime);
    const id = part.asset_id;
    const assets = (ctx && ctx.assets) || {};
    const a = id ? assets[id] : null;
    return a && a.mime ? String(a.mime) : "";
  }

  function isVideo(mime, url) {
    if (mime && mime.indexOf("video/") === 0) return true;
    return /\.(mp4|webm|ogg)(\?|$)/i.test(url || "");
  }

  function mediaPartHtml(part, ctx) {
    const url = resolveUrl(part, ctx);
    if (!url) {
      return `<div class="conv-media conv-media-missing hint">media unavailable</div>`;
    }
    const mime = mimeOf(part, ctx);
    const label = part.label ? `<div class="conv-side-label">${RSI.esc(String(part.label))}</div>` : "";
    if (isVideo(mime, url)) {
      return `${label}<div class="conv-media">`
        + `<video class="conv-media-el" controls preload="metadata" src="${RSI.esc(url)}"></video></div>`;
    }
    return `${label}<div class="conv-media">`
      + `<a class="conv-media-link" href="${RSI.esc(url)}" target="_blank" rel="noopener">`
      + `<img class="conv-media-el" src="${RSI.esc(url)}" alt="${RSI.esc(part.label || "image")}" loading="lazy" />`
      + `</a></div>`;
  }

  function jsonPartHtml(part) {
    let body = "";
    try {
      body = typeof part.value === "string"
        ? part.value
        : JSON.stringify(part.value !== undefined ? part.value : part, null, 2);
    } catch (_e) {
      body = String(part.value);
    }
    const label = part.label || "json";
    const open = body.length < 800 ? " open" : "";
    return `<details class="conv-fold"${open}>`
      + `<summary>${RSI.esc(String(label))} · ${body.length} chars</summary>`
      + `<pre class="conv-text">${RSI.esc(body)}</pre></details>`;
  }

  function textPartHtml(part) {
    const body = `<pre class="conv-text conv-answer">${RSI.esc(String(part.text || ""))}</pre>`;
    if (part.label) {
      return `<div class="conv-side-label">${RSI.esc(String(part.label))}</div>${body}`;
    }
    return body;
  }

  function reasoningPartHtml(part, ctx) {
    const s = String(part.text || "");
    const label = String(part.label || "reasoning");
    const liveOpen = !!(ctx && ctx.reasoningOpen);
    return `<details class="conv-fold"${liveOpen ? " open" : ""}>`
      + `<summary>${RSI.esc(label)} · ${s.length} chars</summary>`
      + `<pre class="conv-text">${RSI.esc(s)}</pre></details>`;
  }

  function toolCallBlock(c) {
    const keys = Object.keys(c.args || {});
    const args = keys.length
      ? keys.map((k) => {
        const v = String((c.args || {})[k]);
        return `<div class="tc-arg"><span class="tc-key">${RSI.esc(k)}</span>`
          + `<pre class="conv-text tc-val">${RSI.esc(v)}</pre></div>`;
      }).join("")
      : `<div class="tc-noargs">no arguments</div>`;
    return `<div class="tc-call"><span class="tc-name">${RSI.esc(c.name || "?")}</span>${args}</div>`;
  }

  function toolResultFold(msg, ctx) {
    const parts = (msg && msg.parts) || [];
    const mediaBits = parts
      .filter((p) => p && p.type === "media")
      .map((p) => mediaPartHtml(p, ctx))
      .join("");
    const c = String((msg && msg.content) || "");
    const failed = /^\s*(error|traceback|exception)\b/i.test(c.slice(0, 200))
      || /\bisError\b|exit[_ ]?code\s*[:=]\s*[1-9]/i.test(c.slice(0, 400));
    const open = failed || c.length < 1200;
    const textFold = c
      ? `<details class="conv-fold"${open ? " open" : ""}>`
        + `<summary>${failed ? "output · failed · " : "output · "}${c.length} chars</summary>`
        + `<pre class="conv-text">${RSI.esc(c)}</pre></details>`
      : "";
    return mediaBits + textFold;
  }

  function toolStepHtml(calls, results, ctx) {
    const names = (calls || []).map((c) => c.name || "?").filter(Boolean);
    const uniq = [];
    names.forEach((n) => { if (uniq.indexOf(n) < 0) uniq.push(n); });
    const label = uniq.length <= 1
      ? (uniq[0] || "tool")
      : `${uniq.length} tools · ${uniq.slice(0, 3).join(", ")}${uniq.length > 3 ? "…" : ""}`;
    const failed = (results || []).some((r) => {
      const c = String(r.content || "");
      return /^\s*(error|traceback|exception)\b/i.test(c.slice(0, 200));
    });
    const callBlocks = (calls || []).map(toolCallBlock).join("");
    const outBlocks = (results || []).map((r) => toolResultFold(r, ctx)).join("");
    const collapsed = !failed && (results || []).every((r) => String(r.content || "").length >= 400);
    return `<div class="conv-step${failed ? " is-failed" : ""}${collapsed ? " is-collapsed" : ""}">`
      + `<div class="conv-step-head" role="button" tabindex="0">`
      + `<span class="conv-step-chevron" aria-hidden="true">▸</span>`
      + `<span class="conv-step-summary">${RSI.esc(label)}</span>`
      + `<span class="conv-step-state">${failed ? "failed" : "done"}</span>`
      + `</div>`
      + `<div class="conv-step-body">${callBlocks}${outBlocks}</div>`
      + `</div>`;
  }

  function partHtml(p, ctx) {
    return reg.renderPart(p, ctx);
  }

  function assistantShell(m, inner, opts) {
    const turn = m.turn;
    const byTurn = opts && opts.byTurn;
    const evs = byTurn ? byTurn.get(Number(turn)) : null;
    const replay = (opts && opts.evChip && evs && evs.length)
      ? `<div class="ev-row">${evs.map(opts.evChip).join("")}</div>`
      : "";
    if (m.rejected) {
      const fr = m.finish_reason ? ` · finish_reason ${RSI.esc(m.finish_reason)}` : "";
      return `<div class="conv-msg role-assistant conv-rejected" data-turn="">`
        + `<div class="conv-role">assistant · rejected${fr} · never returned to the model</div>${inner}</div>`;
    }
    const turnAttr = (turn === null || turn === undefined) ? "" : ` data-turn="${RSI.esc(turn)}"`;
    return `<div class="conv-msg role-assistant"${turnAttr} id="conv-turn-${RSI.esc(turn)}">`
      + `<div class="conv-role">assistant · turn ${RSI.esc(turn)}</div>${replay}${inner}</div>`;
  }

  function userHtml(m, ctx) {
    const parts = m.parts || [];
    const partsHtml = parts.length
      ? parts.map((p) => partHtml(p, ctx)).join("")
      : `<pre class="conv-text">${RSI.esc(String(m.content || ""))}</pre>`;
    if (m.interrupt) {
      return `<div class="conv-msg role-user conv-injected">`
        + `<div class="conv-role">harness · ${RSI.esc(m.interrupt)} · injected as a user message</div>`
        + `${partsHtml}</div>`;
    }
    const role = String(m.role || "user");
    const roleLabel = m.kind === "task_prompt" ? "user · task prompt" : role;
    return `<div class="conv-msg role-${RSI.esc(role)}"><div class="conv-role">${RSI.esc(roleLabel)}</div>`
      + `${partsHtml}</div>`;
  }

  function messagesHtml(messages, opts) {
    const list = Array.isArray(messages) ? messages : [];
    const o = opts || {};
    const ctxBase = {
      assets: o.assets || {},
      live: !!o.live,
    };
    const lastAsstIdx = (() => {
      for (let i = list.length - 1; i >= 0; i--) {
        if (list[i] && list[i].role === "assistant" && !list[i].rejected) return i;
      }
      return -1;
    })();
    const chunks = [];
    let i = 0;
    while (i < list.length) {
      const m = list[i];
      if (!m) { i++; continue; }
      const role = String(m.role || "?");
      if (role !== "assistant") {
        if (role === "tool") {
          const turn = (m.turn === null || m.turn === undefined) ? "" : ` · result of turn ${RSI.esc(m.turn)}`;
          chunks.push(`<div class="conv-msg role-tool"><div class="conv-role">tool${turn}</div>${toolResultFold(m, ctxBase)}</div>`);
          i++;
          continue;
        }
        chunks.push(userHtml(m, ctxBase));
        i++;
        continue;
      }

      const reasoningOpen = !!(o.live && i === lastAsstIdx);
      const parts = m.parts || [];
      const calls = [];
      const other = [];
      parts.forEach((p) => {
        if (p && p.type === "tool_call") {
          (p.calls || []).forEach((c) => calls.push(c));
        } else if (p) {
          other.push(partHtml(p, Object.assign({}, ctxBase, { reasoningOpen })));
        }
      });

      const results = [];
      let j = i + 1;
      while (j < list.length && list[j] && list[j].role === "tool") {
        const tm = list[j];
        if (m.turn != null && tm.turn != null && Number(tm.turn) !== Number(m.turn)) break;
        results.push(tm);
        j++;
      }

      let inner = other.join("");
      if (calls.length) {
        inner += toolStepHtml(calls, results, ctxBase);
        i = j;
      } else {
        i += 1;
      }
      chunks.push(assistantShell(m, inner, o));
    }
    return chunks.join("");
  }

  function bindStepToggles(root) {
    if (!root) return;
    root.querySelectorAll(".conv-step-head").forEach((head) => {
      if (head.dataset.bound) return;
      head.dataset.bound = "1";
      const toggle = () => {
        const step = head.closest(".conv-step");
        if (step) step.classList.toggle("is-collapsed");
      };
      head.addEventListener("click", toggle);
      head.addEventListener("keydown", (e) => {
        if (e.key === "Enter" || e.key === " ") {
          e.preventDefault();
          toggle();
        }
      });
    });
    // Lightweight click-to-enlarge for media.
    root.querySelectorAll(".conv-media-el").forEach((el) => {
      if (el.dataset.bound) return;
      el.dataset.bound = "1";
      if (el.tagName === "IMG") {
        el.addEventListener("click", (e) => {
          e.preventDefault();
          openLightbox(el.getAttribute("src"));
        });
      }
    });
  }

  function openLightbox(src) {
    if (!src) return;
    let overlay = document.getElementById("traj-lightbox");
    if (!overlay) {
      overlay = document.createElement("div");
      overlay.id = "traj-lightbox";
      overlay.className = "traj-lightbox";
      overlay.innerHTML = `<button type="button" class="traj-lightbox-close" aria-label="close">×</button>`
        + `<img class="traj-lightbox-img" alt="" />`;
      document.body.appendChild(overlay);
      overlay.addEventListener("click", (e) => {
        if (e.target === overlay || e.target.classList.contains("traj-lightbox-close")) {
          overlay.classList.remove("is-open");
        }
      });
    }
    const img = overlay.querySelector(".traj-lightbox-img");
    if (img) img.src = src;
    overlay.classList.add("is-open");
  }

  function cssEscape(s) {
    if (window.CSS && typeof CSS.escape === "function") return CSS.escape(String(s));
    return String(s).replace(/[^a-zA-Z0-9_-]/g, "\\$&");
  }

  function focusTurn(root, turn) {
    if (!root || turn === null || turn === undefined) return false;
    const key = cssEscape(String(turn));
    const el = root.querySelector(`#conv-turn-${key}`)
      || root.querySelector(`.conv-msg.role-assistant[data-turn="${key}"]`);
    if (!el) return false;
    el.scrollIntoView({ behavior: "smooth", block: "center" });
    el.classList.add("conv-turn-flash");
    setTimeout(() => el.classList.remove("conv-turn-flash"), 1200);
    return true;
  }

  function fsStripHtml(doc) {
    const nodes = (((doc || {}).extensions || {}).fs || {}).nodes;
    if (!nodes || !nodes.length) return "";
    if (window.TrajFileTree && typeof TrajFileTree.render === "function") {
      return TrajFileTree.render({ type: "file_tree", nodes: nodes }, {});
    }
    // Fallback before file_tree plugin loads: compact count only.
    return `<div class="hint traj-file-tree">workspace files · ${nodes.length}</div>`;
  }

  /** Layout: bubble stream into root (innerHTML replace of .conv or whole root). */
  function renderChat(doc, root, ctx) {
    const msgs = (doc && doc.messages) || [];
    const opts = Object.assign({}, ctx || {}, {
      assets: (ctx && ctx.assets) || {},
      live: !!(ctx && (ctx.live || (doc.meta && doc.meta.live) || doc.live)),
    });
    const html = messagesHtml(msgs, opts);
    const fsHtml = fsStripHtml(doc);
    const existing = root.querySelector(".conv");
    if (existing && ctx && ctx.replaceConvOnly) {
      existing.innerHTML = html;
      bindStepToggles(existing);
    } else if (ctx && ctx.innerHtmlPrefix != null) {
      root.innerHTML = ctx.innerHtmlPrefix + fsHtml + `<div class="conv">${html}</div>`;
      bindStepToggles(root);
    } else {
      root.innerHTML = fsHtml + `<div class="conv">${html}</div>`;
      bindStepToggles(root);
    }
    return root;
  }

  reg.registerPart("text", (p) => textPartHtml(p), { builtin: true });
  reg.registerPart("reasoning", (p, ctx) => reasoningPartHtml(p, ctx), { builtin: true });
  reg.registerPart("tool_call", (p) => {
    const calls = (p.calls || []).map((c) => toolCallBlock(c)).join("");
    return `<div class="conv-call">${calls}</div>`;
  }, { builtin: true });
  reg.registerPart("media", (p, ctx) => mediaPartHtml(p, ctx), { builtin: true });
  reg.registerPart("json", (p) => jsonPartHtml(p), { builtin: true });
  reg.registerLayout("chat", renderChat, { builtin: true, multimodal: true });

  window.TrajChat = {
    messagesHtml,
    partHtml,
    bindStepToggles,
    focusTurn,
    render: renderChat,
  };
})();
