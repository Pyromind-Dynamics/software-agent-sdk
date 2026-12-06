// Traj shell — adapt raw payloads + pick layout from EpisodeDocument.
(function () {
  function assetMap(doc) {
    const map = Object.create(null);
    ((doc && doc.assets) || []).forEach((a) => {
      if (a && a.id) map[a.id] = a;
    });
    return map;
  }

  /**
   * Normalize a fetch payload into EpisodeDocument via a named adapter.
   * @param {object} payload
   * @param {string} [adapterId] openai_wire | rollout_dump | atif
   */
  function adapt(payload, adapterId) {
    // Canonical path is ATIF; wire/dump aliases coerce then call atif.
    const id = String(adapterId || "atif");
    const adapters = window.TrajAdapters || {};
    const fn = adapters[id];
    if (typeof fn === "function") return fn(payload);
    // Already an episode?
    if (payload && payload.layout && Array.isArray(payload.messages)) {
      return TrajSchema ? TrajSchema.toApi(payload) : payload;
    }
    if (adapters.atif) return adapters.atif(payload);
    return payload;
  }

  /**
   * Render into ``root``.
   * @param {HTMLElement} root
   * @param {object} docOrPayload EpisodeDocument or raw API payload
   * @param {object} [opts] { adapter, live, byTurn, evChip, innerHtmlPrefix, … }
   */
  function showEpisode(root, docOrPayload, opts) {
    if (!root) return null;
    const o = opts || {};
    let episode = docOrPayload || {};
    if (o.adapter || !(episode.layout && episode.adapters_used)) {
      episode = adapt(episode, o.adapter || inferAdapter(episode));
    } else if (window.TrajSchema) {
      episode = TrajSchema.toApi(episode);
    }

    // Optional FS enrich for any adapter that left tool_calls.
    if (o.enrichFs !== false && window.TrajStage && TrajStage.enrichEpisode) {
      episode = TrajStage.enrichEpisode(episode);
    }

    const layoutId = String(episode.layout || "chat");
    const ctx = Object.assign({ assets: assetMap(episode), doc: episode }, o);

    const paint = () => {
      const reg = window.TrajRegistry;
      const entry = reg ? reg.getLayout(layoutId) : null;
      if (entry) {
        entry.render(episode, root, ctx);
        return root;
      }
      if (window.TrajFallback && typeof TrajFallback.unknownLayout === "function") {
        return TrajFallback.unknownLayout(episode, root);
      }
      root.innerHTML = `<div class="empty">traj layout unavailable</div>`;
      return root;
    };

    const mountHint = (((episode.extensions || {}).mount) || []);
    const mountUrls = Array.isArray(mountHint) ? mountHint : [];

    const afterCatalog = () => {
      const reg = window.TrajRegistry;
      if (!reg || !mountUrls.length) return Promise.resolve();
      return mountUrls.reduce(
        (chain, url) => chain.then(() => reg.loadScript(url).catch(() => null)),
        Promise.resolve(),
      );
    };

    if (window.TrajRegistry && typeof TrajRegistry.ensureMounted === "function") {
      return TrajRegistry.ensureMounted().then(afterCatalog).then(paint);
    }
    return afterCatalog().then(paint);
  }

  function inferAdapter(_payload) {
    // All transcript sources unify through the ATIF adapter.
    return "atif";
  }

  function focusTurn(root, turn) {
    if (window.TrajChat && typeof TrajChat.focusTurn === "function") {
      return TrajChat.focusTurn(root, turn);
    }
    return false;
  }

  function bindStepToggles(root) {
    if (window.TrajChat && typeof TrajChat.bindStepToggles === "function") {
      TrajChat.bindStepToggles(root);
    }
  }

  window.TrajShell = {
    showEpisode,
    adapt,
    inferAdapter,
    focusTurn,
    bindStepToggles,
    assetMap,
  };
})();
