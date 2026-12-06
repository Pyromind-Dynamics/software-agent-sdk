// Shared helpers for per-scene example pages (loaded before boot).
window.RSI = window.RSI || {
  esc(s) {
    return String(s == null ? "" : s).replace(/[&<>"']/g, (c) => (
      { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]
    ));
  },
  fmt(n, d) {
    if (n === null || n === undefined || Number.isNaN(Number(n))) return "–";
    return Number(n).toFixed(d == null ? 3 : d);
  },
  kv(container, obj) {
    if (!container) return;
    container.innerHTML = "";
    Object.entries(obj || {}).forEach(([k, v]) => {
      const row = document.createElement("div");
      row.className = "kv";
      row.innerHTML = `<span class="k">${RSI.esc(k)}</span><span class="v">${RSI.esc(v)}</span>`;
      container.appendChild(row);
    });
  },
};
