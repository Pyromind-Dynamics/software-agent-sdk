// Each report uses a bundled layout. All trajectory values are read as JSON.
(() => {
  const config = JSON.parse(document.querySelector("#config").textContent);
  const embedded = () => JSON.parse(document.querySelector("#records").textContent);
  const records = config.placeholder ? [] : config.evidence?.baseline ? embedded() :
    window.__PYROMIND_EVALUATION__?.atifs ?? embedded();
  const reports = records.filter(record => Array.isArray(record?.atif?.steps));
  const pending = new Map();
  const urls = new Set();
  const assetCache = new Map();
  let nextAssetRequest = 0;
  const storagePath = path => path.startsWith("/workspace/");
  const allowed = path => {
    const relative = storagePath(path) ? path.slice("/workspace/".length) : path;
    return relative && !/[:\\]/.test(relative) &&
      !relative.split("/").some(part => part === "" || part === ".." || part === ".");
  };
  const hostedPath = (asset, recordPath) => {
    if (storagePath(asset) || !recordPath || !allowed(recordPath)) return asset;
    const run = recordPath.match(/^\/workspace\/evaluations\/output\/runs\/\d+\//);
    if (run && /^assets\/asset_[0-9a-f]{32}(?:\.\w+)?$/.test(asset)) return run[0] + asset;
    const lastSlash = recordPath.lastIndexOf("/");
    return lastSlash < 0 ? asset : recordPath.slice(0, lastSlash + 1) + asset;
  };
  if (!window.pyromindAsset) {
    window.pyromindAsset = path => {
      if (!allowed(path)) return Promise.reject(new Error("Invalid asset path"));
      if (!config.hosted) {
        const local = storagePath(path) ? config.storageAssets[path] : path;
        if (!local) return Promise.reject(new Error("Asset unavailable"));
        return Promise.resolve(local.split("/").map(encodeURIComponent).join("/"));
      }
      const id = `eval-asset-${++nextAssetRequest}`;
      return new Promise((resolve, reject) => {
        const timer = setTimeout(() => { pending.delete(id); reject(new Error("Asset timed out")); }, 30000);
        pending.set(id, {resolve, reject, timer});
        parent.postMessage({type: "pyromind-asset-request", id, path}, "*");
      });
    };
    window.addEventListener("message", event => {
      const data = event.data;
      if (event.source !== parent || data?.type !== "pyromind-asset-response") return;
      const waiter = pending.get(data.id);
      if (!waiter) return;
      clearTimeout(waiter.timer);
      pending.delete(data.id);
      if (data.error || !data.buffer) return waiter.reject(new Error("Asset unavailable"));
      const url = URL.createObjectURL(new Blob([data.buffer], {type: data.mime}));
      urls.add(url);
      waiter.resolve(url);
    });
  }
  window.addEventListener("pagehide", () => urls.forEach(url => URL.revokeObjectURL(url)));
  const mediaKeys = new Set(["image", "url", "src", "path", "image_url", "screenshot"]);
  const imageKeys = new Set(["image", "image_url", "screenshot"]);
  async function media(value, key, recordPath, image = false) {
    image = image || imageKeys.has(key);
    if (typeof value === "string") {
      if (!mediaKeys.has(key) ||
          !(image || /\.(png|jpe?g|gif|webp|bmp|mp4|webm)$/i.test(value))) return value;
      const scoped = config.storageAssets[`${recordPath}:${value}`];
      if (!scoped && !allowed(value)) return value;
      const path = scoped || (config.hosted ? hostedPath(value, recordPath) : value);
      if (!assetCache.has(path)) {
        const entry = {};
        entry.pending = window.pyromindAsset(path).then(url => {
          entry.url = url;
          return url;
        }, () => {
          assetCache.delete(path);
          return "";
        });
        assetCache.set(path, entry);
      }
      return assetCache.get(path).pending;
    }
    if (Array.isArray(value)) return Promise.all(value.map(item => media(item, key, recordPath, image)));
    if (value && typeof value === "object") {
      image = image || ["image", "image_url", "input_image"].includes(value.type);
      const fields = await Promise.all(Object.entries(value).map(async ([name, item]) => [name,
        await media(item, name, recordPath, image && (mediaKeys.has(name) || name === "source"))]));
      return Object.fromEntries(fields);
    }
    return value;
  }
  const view = document.querySelector("#view");
  function forgetImage(image) {
    const src = image.getAttribute("src");
    if (!src) return;
    for (const [path, entry] of assetCache) {
      if (entry.url === src) assetCache.delete(path);
    }
    if (urls.delete(src)) URL.revokeObjectURL(src);
  }
  view.addEventListener("error", event => {
    if (event.target instanceof HTMLImageElement) forgetImage(event.target);
  }, true);
  const summary = document.querySelector(".eval-summary");
  const task = document.querySelector(".eval-task");
  const metrics = document.querySelector(".eval-metrics");
  const raw = document.querySelector(".eval-raw");
  const select = document.querySelector("#eval-sample");
  const presentation = config.evidence && window.TrajPresentation;

  function showSummary(evaluation) {
    const fields = evaluation && typeof evaluation === "object" ? evaluation : {};
    task.hidden = typeof fields.task !== "string" || !fields.task.trim();
    task.querySelector("span").textContent = task.hidden ? "" : fields.task;
    raw.hidden = !Object.keys(fields).length;
    raw.querySelector("pre").textContent = raw.hidden ? "" : JSON.stringify(fields, null, 2);

    const label = typeof fields.score_label === "string" ? fields.score_label.trim() : "";
    const scoreLabel = label.toLowerCase() === "json exact match" ? "JSON 完全匹配" : label || "评测得分";
    const entries = [];
    if (Number.isFinite(fields.score)) {
      entries.push([scoreLabel, fields.score]);
    }
    const validJson = fields.valid_json ?? fields.json_valid;
    if (typeof validJson === "boolean") {
      entries.push(["JSON 格式", validJson ? "有效" : "无效", validJson ? "valid" : "invalid"]);
    }
    if (Number.isFinite(fields.n)) entries.push(["样本数", fields.n]);

    metrics.replaceChildren();
    for (const [label, value, state] of entries) {
      const field = document.createElement("div");
      const term = document.createElement("dt");
      const detail = document.createElement("dd");
      term.textContent = label;
      detail.textContent = value;
      if (state) detail.dataset.state = state;
      field.append(term, detail);
      metrics.append(field);
    }
    metrics.hidden = !entries.length;
  }

  let revision = 0;
  async function draw() {
    const current = ++revision;
    // decode() can reject without an error event. A refresh of this same
    // sample must not keep handing back the rejected object URL.
    if (view.dataset.renderedSample === String(select.selectedIndex)) {
      view.querySelectorAll("img").forEach(forgetImage);
    }
    delete view.dataset.renderedSample;
    delete view.dataset.renderError;
    const {atif: source, path: recordPath} = reports[select.selectedIndex];
    if (presentation) view.textContent = "正在读取样本…";
    else showSummary(source?.extra?.eval);
    try {
      const input = !presentation && config.layout === "pcb" ? window.TrajPcbPrediction.adaptEvaluation(source) : source;
      const atif = config.evidence?.baseline ? input : await media(input, "", recordPath);
      if (current !== revision) return;
      if (presentation) {
        presentation.draw(view, atif, config.evidence, config.storageAssets);
        view.dataset.renderedSample = String(select.selectedIndex);
        return;
      }
      const id = "example_" + config.layout.replaceAll("-", "_");
      const prediction = input === source ? window.TrajPcbPrediction.prepare(atif) : null;
      const episode = TrajAdapters[id](atif);
      const assets = TrajShell.assetMap(episode);
      TrajRegistry.getLayout(id).render(episode, view, {assets});
      if (prediction) window.TrajPcbPrediction.render(view, prediction);
      view.dataset.renderedSample = String(select.selectedIndex);
    } catch (error) {
      if (current === revision) {
        view.dataset.renderError = "true";
        view.textContent = String(error);
      }
    }
  }
  reports.forEach((record, index) => {
    const name = record.name;
    const title = !name || name === "trajectory.atif.json" ? `样本 ${index + 1}` : name;
    select.add(new Option(title, index));
  });
  select.onchange = draw;
  summary.hidden = !reports.length;
  select.disabled = reports.length < 2;
  if (presentation && reports.length) presentation.start(config.evidence, reports, select);
  if (reports.length) draw(); else view.textContent = "等待评测结果";
})();
