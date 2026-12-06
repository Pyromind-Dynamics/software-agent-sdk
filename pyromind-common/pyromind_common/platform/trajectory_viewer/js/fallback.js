// Kernel fallbacks for unknown layout / part types.
(function () {
  function unknownPart(part, _ctx) {
    const p = part || {};
    const label = RSI.esc(String(p.type || "part"));
    let body = "";
    try {
      body = JSON.stringify(p, null, 2);
    } catch (_e) {
      body = String(p);
    }
    return `<details class="conv-fold traj-unknown-part">`
      + `<summary>unknown part · ${label}</summary>`
      + `<pre class="conv-text">${RSI.esc(body)}</pre></details>`;
  }

  function unknownLayout(doc, root) {
    const layout = RSI.esc(String((doc && doc.layout) || "?"));
    const n = ((doc && doc.messages) || []).length;
    const html = `<div class="empty">No layout plugin for <code>${layout}</code>`
      + ` · ${n} messages — falling back to chat.</div>`;
    if (root) root.insertAdjacentHTML("afterbegin", html);
    const chat = window.TrajRegistry && TrajRegistry.getLayout("chat");
    if (chat) return chat.render(doc, root, {});
    if (root) {
      root.innerHTML = html + `<pre class="conv-text">${RSI.esc(JSON.stringify(doc, null, 2).slice(0, 4000))}</pre>`;
    }
    return root;
  }

  window.TrajFallback = { unknownPart, unknownLayout };
})();
