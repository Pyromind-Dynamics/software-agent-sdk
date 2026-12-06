// Shared example registry: publish adapter + layout under one id.
(function () {
  window.TrajScenes = window.TrajScenes || [];

  function defaultEval(partial) {
    const e = partial && typeof partial === "object" ? Object.assign({}, partial) : {};
    if (e.higher_is_better == null) e.higher_is_better = true;
    if (!e.state) e.state = e.score == null ? "pending" : "scored";
    return e;
  }

  function joinDir(dir, name) {
    const d = String(dir || "").replace(/\/?$/, "/");
    return d + String(name || "").replace(/^\//, "");
  }

  /**
   * @param {object} spec
   * @param {string} spec.id
   * @param {string} spec.label
   * @param {string} [spec.atifDir] directory under the scene with *.atif.json
   * @param {string[]} [spec.atifs] optional basename list (else boot lists atifDir)
   * @param {string} [spec.atif] single-file shortcut when only one ATIF
   * @param {string[]} [spec.styles] scene CSS paths (under examples/)
   * @param {function} spec.adapt
   */
  function publish(spec) {
    const s = spec || {};
    const id = String(s.id || "");
    if (!id || typeof s.adapt !== "function") return;

    function wrapped(payload, opts) {
      const episode = s.adapt(payload, opts) || {};
      episode.layout = id;
      episode.adapters_used = [id];
      const ext = Object.assign({}, episode.extensions || {});
      let atif = ext.atif;
      if (window.TrajAtif && TrajAtif.coerce && atif) {
        atif = TrajAtif.coerce(atif);
        ext.atif = atif;
      }
      if (atif) {
        atif.extra = atif.extra || {};
        atif.extra.eval = defaultEval(atif.extra.eval || ext.eval);
        ext.eval = Object.assign({}, atif.extra.eval);
      } else {
        ext.eval = defaultEval(ext.eval);
      }
      episode.extensions = ext;
      return window.TrajSchema ? TrajSchema.toApi(episode) : episode;
    }

    window.TrajAdapters = window.TrajAdapters || {};
    window.TrajAdapters[id] = wrapped;

    let atifDir = s.atifDir ? String(s.atifDir).replace(/\/?$/, "/") : "";
    let atifs = Array.isArray(s.atifs) ? s.atifs.slice() : null;
    let atif = s.atif ? String(s.atif) : "";
    if (!atifDir && atif) {
      const i = atif.lastIndexOf("/");
      if (i >= 0) {
        atifDir = atif.slice(0, i + 1);
        if (!atifs) atifs = [atif.slice(i + 1)];
      }
    }

    const entry = {
      id: id,
      key: String(s.key || "").trim() || id,
      label: s.label || id,
      atifDir: atifDir,
      atifs: atifs,
      atif: atif,
      styles: Array.isArray(s.styles) ? s.styles.slice() : [],
    };
    const idx = window.TrajScenes.findIndex((x) => x.id === id);
    if (idx >= 0) window.TrajScenes[idx] = entry;
    else window.TrajScenes.push(entry);
  }

  function registerLayout(id, render, meta) {
    if (window.TrajRegistry) {
      TrajRegistry.registerLayout(id, render, meta || { example: true });
    }
  }

  window.TrajScene = {
    publish: publish,
    registerLayout: registerLayout,
    defaultEval: defaultEval,
    joinDir: joinDir,
  };
})();
