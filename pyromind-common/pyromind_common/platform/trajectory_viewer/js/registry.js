// Traj plugin registry — layouts, parts, and dynamic script mounts.
(function () {
  const layouts = Object.create(null);
  const parts = Object.create(null);
  const mounted = new Set();
  let catalogPromise = null;

  function registerLayout(id, fn, meta) {
    if (!id || typeof fn !== "function") return;
    layouts[String(id)] = { render: fn, meta: meta || {} };
  }

  function registerPart(id, fn, meta) {
    if (!id || typeof fn !== "function") return;
    parts[String(id)] = { render: fn, meta: meta || {} };
  }

  function getLayout(id) {
    return layouts[String(id || "chat")] || layouts.chat || null;
  }

  function getPart(id) {
    return parts[String(id)] || null;
  }

  function renderPart(part, ctx) {
    const p = part || {};
    const entry = getPart(p.type);
    if (entry) return entry.render(p, ctx || {});
    if (window.TrajFallback && typeof TrajFallback.unknownPart === "function") {
      return TrajFallback.unknownPart(p, ctx || {});
    }
    return "";
  }

  function list() {
    return {
      layouts: Object.keys(layouts).sort(),
      parts: Object.keys(parts).sort(),
      mounted: Array.from(mounted),
    };
  }

  function loadScript(url) {
    const src = String(url || "").trim();
    if (!src || mounted.has(src)) return Promise.resolve();
    // Already on the page (template-included kernel or prior mount).
    const existing = Array.from(document.scripts || []).some((s) => {
      const u = s.getAttribute("src") || "";
      return u === src || u.indexOf(src) !== -1 || src.indexOf(u.split("?")[0]) !== -1;
    });
    if (existing) {
      mounted.add(src);
      return Promise.resolve();
    }
    mounted.add(src);
    return new Promise((resolve, reject) => {
      const s = document.createElement("script");
      s.src = src;
      s.async = false;
      s.onload = () => resolve();
      s.onerror = () => {
        mounted.delete(src);
        reject(new Error("failed to load " + src));
      };
      document.head.appendChild(s);
    });
  }

  /** Fetch /api/traj/plugins and mount any extra frontend_plugins URLs. */
  function ensureMounted() {
    if (catalogPromise) return catalogPromise;
    catalogPromise = (window.RSI && RSI.api
      ? RSI.api("/api/traj/plugins")
      : fetch((window.RSI && RSI.root ? RSI.root : "") + "/api/traj/plugins").then((r) => r.json())
    )
      .then((cat) => {
        const urls = (cat && cat.frontend_plugins) || [];
        return urls.reduce(
          (chain, url) => chain.then(() => loadScript(url).catch(() => null)),
          Promise.resolve(),
        );
      })
      .catch(() => null);
    return catalogPromise;
  }

  window.TrajRegistry = {
    registerLayout,
    registerPart,
    getLayout,
    getPart,
    renderPart,
    list,
    loadScript,
    ensureMounted,
  };
})();
