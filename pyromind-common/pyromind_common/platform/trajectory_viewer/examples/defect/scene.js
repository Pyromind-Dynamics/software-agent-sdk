// example_defect: ATIF → fail-判错 page (adapt + layout).
(function () {
  function viewCase(atif) {
    const user = (atif.steps || []).find((s) => s.source === "user") || {};
    const agent = (atif.steps || []).find((s) => s.source === "agent") || {};
    const imgs = (Array.isArray(user.message) ? user.message : [])
      .filter((p) => p && p.type === "image")
      .map((p, i) => ({
        label: ((user.extra || {}).image_roles || [])[i] || "image",
        url: (p.source && p.source.path) || "",
      }));
    let verdict = {};
    try { verdict = JSON.parse(agent.message || "{}"); } catch (_e) { verdict = {}; }
    const gt = (agent.extra || {}).ground_truth || {};
    const extra = atif.extra || {};
    return {
      id: atif.trajectory_id,
      gt_result: (agent.extra || {}).gt_result || "fail",
      pred_result: (agent.extra || {}).pred_result || verdict.result,
      gt_reason: extra.gt_reason,
      pred_reason: extra.pred_reason,
      box_iou: extra.box_iou,
      reward: extra.reward,
      images: imgs,
      completion: {
        reasoning: agent.reasoning_content || "",
        result: verdict.result,
        confidence: verdict.confidence,
        reason: verdict.reason,
        boxes: verdict.boxes || [],
      },
      ground_truth: gt,
    };
  }

  function trajectoriesOf(atif) {
    const x = (atif && atif.extra) || {};
    if (Array.isArray(x.cases) && x.cases.length) {
      return x.cases.map((c) => (TrajAtif.isAtif(c) ? TrajAtif.coerce(c) : c));
    }
    if ((atif.steps || []).some((s) => s.source === "user" && Array.isArray(s.message))) {
      return [atif];
    }
    return [];
  }

  function adapt(payload) {
    const atif = TrajAtif.coerce(payload);
    const x = atif.extra || {};
    const trajectories = trajectoriesOf(atif);
    return TrajSchema.emptyEpisode({
      id: atif.trajectory_id || x.file || "defect",
      layout: "example_defect",
      adapters_used: ["example_defect"],
      meta: { model: x.model, file: x.file },
      extensions: {
        atif: atif,
        eval: x.eval || null,
        trajectories: trajectories,
        defect: {
          model: x.model,
          step: x.step,
          file: x.file,
          stats: x.stats || {},
          cases: trajectories.map(viewCase),
        },
      },
    });
  }

  function pct(n) {
    return Number.isFinite(n) ? (n * 100).toFixed(1) + "%" : "–";
  }

  function bodyHtml(side) {
    const boxes = JSON.stringify(side.boxes || []);
    return `<pre class="df-think">&lt;think&gt;\n${RSI.esc(side.reasoning || "")}\n&lt;/think&gt;\n\n${RSI.esc(JSON.stringify({
      result: side.result,
      confidence: side.confidence,
      reason: side.reason,
      boxes: side.boxes || [],
    }, null, 2))}</pre>`;
  }

  function cardHtml(row) {
    const pred = row.pred_result || "";
    const imgs = (row.images || []).map((img) =>
      `<figure><figcaption>${RSI.esc(img.label)}.jpg</figcaption><img src="${RSI.esc(img.url)}" alt="${RSI.esc(img.label)}" /></figure>`
    ).join("");
    return `<article class="df-card" data-pred="${RSI.esc(pred)}">
      <div class="df-head">
        <span class="df-badge fail">GT ${RSI.esc(row.gt_result)}</span>
        <span class="df-arrow">→</span>
        <span class="df-badge ${RSI.esc(pred)}">pred ${RSI.esc(pred)}</span>
        <strong>${RSI.esc(row.gt_reason)}</strong>
      </div>
      <div class="df-id">id: ${RSI.esc(row.id)}</div>
      <div class="df-meta">GT reason: ${RSI.esc(row.gt_reason)} | Pred reason: ${RSI.esc(row.pred_reason)} | box IoU: ${Number.isFinite(row.box_iou) ? row.box_iou.toFixed(3) : "–"} | reward: ${row.reward == null ? "-" : RSI.esc(row.reward)}</div>
      <div class="df-imgs">${imgs}</div>
      <div class="df-switch">
        <button type="button" data-side="completion" class="on">completion</button>
        <button type="button" data-side="gt">gt</button>
      </div>
      <div class="df-body" data-show="completion">${bodyHtml(row.completion || {})}</div>
      <div class="df-body" data-show="gt" hidden>${bodyHtml(row.ground_truth || {})}</div>
    </article>`;
  }

  function render(doc, root) {
    const page = ((doc.extensions || {}).defect) || {};
    const stats = page.stats || {};
    const cases = page.cases || [];
    const count = value => Number.isFinite(value) ? value : "–";
    let filter = "all";

    function paint() {
      const shown = cases.filter((row) => filter === "all" || row.pred_result === filter);
      root.innerHTML = `<div class="df-app">
        <h1>fail 判错 · ${RSI.esc(page.model || "")} · step ${RSI.esc(page.step)}</h1>
        <p class="df-stats">${RSI.esc(page.file)} · n=${count(stats.n)} · result acc ${pct(stats.result_acc)} · defect ${pct(stats.defect_acc)} / fail ${pct(stats.fail_acc)} / pass ${pct(stats.pass_acc)} · fail→P/D ${count(stats.fail_to_other)}（→pass ${count(stats.fail_to_pass)} · →defect ${count(stats.fail_to_defect)}）</p>
        <div class="df-filters">
          <button type="button" data-filter="all" class="${filter === "all" ? "on" : ""}">全部 (${cases.length})</button>
          <button type="button" data-filter="pass" class="${filter === "pass" ? "on" : ""}">→pass (${count(stats.fail_to_pass)})</button>
          <button type="button" data-filter="defect" class="${filter === "defect" ? "on" : ""}">→defect (${count(stats.fail_to_defect)})</button>
        </div>
        ${shown.map(cardHtml).join("")}
      </div>`;
      root.querySelectorAll("[data-filter]").forEach((btn) => {
        btn.addEventListener("click", () => { filter = btn.dataset.filter; paint(); });
      });
      root.querySelectorAll(".df-card").forEach((card) => {
        card.querySelectorAll("[data-side]").forEach((btn) => {
          btn.addEventListener("click", () => {
            card.querySelectorAll("[data-side]").forEach((b) => b.classList.toggle("on", b === btn));
            card.querySelectorAll(".df-body").forEach((body) => {
              body.hidden = body.dataset.show !== btn.dataset.side;
            });
          });
        });
      });
    }

    paint();
    return root;
  }


  TrajScene.publish({
    id: "example_defect",
    key: "defect",
    label: "fail 判错",
    atifDir: "defect/atif/",
    styles: ["defect/style.css"],
    adapt: adapt,
  });
  TrajScene.registerLayout("example_defect", render);
})();
