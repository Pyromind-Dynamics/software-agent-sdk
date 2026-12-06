// example_pcb: ATIF → prediction page (adapt + layout).
(function () {
  const STATUS = {
    idle: "idle",
    uploaded: "待phase1",
    detecting: "phase1…",
    ready: "待phase2",
    solving: "phase2…",
    review: "待完成",
    done: "完成",
    error: "失败",
  };

  function projectPcb(atif) {
    const x = (atif && atif.extra) || {};
    const agentStep = (atif.steps || []).find((s) => s.source === "agent") || {};
    const obs = ((((agentStep.observation || {}).results) || [])[0] || {}).extra || {};
    const sample = obs.sample || {
      dimension_result_annotate: obs.dimension_result_annotate || [],
      pad_hole_result_annotate: obs.pad_hole_result_annotate || [],
      coord_mode: "norm1000",
    };
    const status = x.status || "idle";
    return {
      meta: x.meta || { model_name: (atif.agent && atif.agent.model_name) || "", workers: x.workers || {} },
      jobs: x.jobs || [],
      selected_job_id: x.selected_job_id,
      status: status,
      status_label: STATUS[status] || status,
      image: x.image || "",
      job_dir: x.job_dir || "",
      sample: sample,
      stage: (status === "review" || status === "done") ? "phase2" : "phase1",
    };
  }

  function adapt(payload) {
    const atif = TrajAtif.coerce(payload);
    return TrajSchema.emptyEpisode({
      id: atif.trajectory_id,
      layout: "example_pcb",
      adapters_used: ["example_pcb"],
      extensions: {
        atif: atif,
        eval: (atif.extra && atif.extra.eval) || null,
        pcb: projectPcb(atif),
      },
    });
  }

  const DIM_COLOR = {
    horizontal: "#00b050",
    vertical: "#0070c0",
    size_value: "#c000c0",
    arbitrary: "#e67e22",
    grid: "#6366f1",
  };

  function statusClass(status) {
    if (status === "done") return "done";
    if (status === "error") return "bad";
    return "pending";
  }

  function svgOverlay(sample, mode) {
    const dims = sample.dimension_result_annotate || [];
    const pads = sample.pad_hole_result_annotate || [];
    const parts = [];
    if (mode !== "pad") {
      dims.forEach((m) => {
        const color = DIM_COLOR[m.orientation] || "#fff";
        const box = m.value_bbox;
        if (box) {
          parts.push(`<rect x="${box[0]}" y="${box[1]}" width="${box[2] - box[0]}" height="${box[3] - box[1]}" fill="none" stroke="${color}" stroke-width="8"/>`);
        }
        const line = m.line_xyxy;
        if (line) {
          parts.push(`<line x1="${line[0]}" y1="${line[1]}" x2="${line[2]}" y2="${line[3]}" stroke="${color}" stroke-width="6"/>`);
        }
        const pt = m.target_point;
        if (pt) {
          parts.push(`<circle cx="${pt[0]}" cy="${pt[1]}" r="14" fill="${color}"/>`);
        }
      });
    }
    if (mode !== "dim") {
      pads.forEach((p) => {
        const box = p.bbox || [];
        const color = p.type === "hole" ? "#14b8a6" : "#f59e0b";
        parts.push(`<rect x="${box[0]}" y="${box[1]}" width="${box[2] - box[0]}" height="${box[3] - box[1]}" fill="none" stroke="${color}" stroke-width="8"/>`);
      });
    }
    return `<svg viewBox="0 0 1000 1000" preserveAspectRatio="none">${parts.join("")}</svg>`;
  }

  function render(doc, root) {
    const pcb = ((doc.extensions || {}).pcb) || {};
    const state = {
      mode: "dim",
      stage: pcb.stage || "phase1",
      selected: pcb.selected_job_id,
      mark: 0,
    };

    function paint() {
      const jobs = pcb.jobs || [];
      const sample = pcb.sample || {};
      const dims = sample.dimension_result_annotate || [];
      const pads = sample.pad_hole_result_annotate || [];
      const selected = jobs.find((j) => j.job_id === state.selected) || {};
      const loaded = state.selected === pcb.selected_job_id;
      const workers = (pcb.meta && pcb.meta.workers) || {};
      const list = jobs.map((job) => {
        const active = job.job_id === state.selected ? " active" : "";
        return `<li class="pcb-sample${active}" data-job="${RSI.esc(job.job_id)}">
          <span class="pcb-sample-name">${RSI.esc(job.name)}</span>
          <span class="pcb-tag ${statusClass(job.status)}">${RSI.esc(STATUS[job.status] || job.status)}</span>
        </li>`;
      }).join("");
      const marks = state.mode === "pad" ? pads : dims;
      if (state.mark >= marks.length) state.mark = 0;
      const markList = marks.map((m, i) => {
        const label = state.mode === "pad"
          ? (m.type || "pad")
          : ((m.orientation || "") + "  " + (m.value_text || ""));
        return `<li class="pcb-mark${i === state.mark ? " active" : ""}" data-mark="${i}">${RSI.esc(label)}</li>`;
      }).join("") || `<li class="pcb-mark">这一单没有${state.mode === "pad" ? "焊盘" : "尺寸"}标注</li>`;
      const editor = state.mode === "pad"
        ? `<label>类型 pad hole<select class="pcb-select"><option>pad</option><option>hole</option></select></label>
           <button type="button" class="pcb-btn accent">+ 画新框</button>`
        : `<label>尺寸<select class="pcb-select"><option>horizontal</option><option>vertical</option><option>size_value</option><option>arbitrary</option><option>grid</option></select></label>
           <button type="button" class="pcb-btn accent">+ 画新标注</button>`;
      const first = marks[state.mark] || {};
      const fields = state.mode === "pad"
        ? `<p>bbox (norm1000)</p><pre>${RSI.esc(JSON.stringify(first.bbox || []))}</pre>`
        : `<p>数值文本</p><pre>${RSI.esc(first.value_text || "")}</pre>
           <p>类型 ${RSI.esc(first.orientation || "")}</p>
           <p>value_bbox (norm1000)</p><pre>${RSI.esc(JSON.stringify(first.value_bbox || []))}</pre>
           <p>line_xyxy (norm1000)</p><pre>${RSI.esc(JSON.stringify(first.line_xyxy || null))}</pre>
           <p>target_point (norm1000)</p><pre>${RSI.esc(JSON.stringify(first.target_point || null))}</pre>`;
      const legend = state.mode === "pad"
        ? `<div><i style="background:#f59e0b"></i> pad</div><div><i style="background:#14b8a6"></i> hole</div>`
        : Object.keys(DIM_COLOR).map((name) => `<div><i style="background:${DIM_COLOR[name]}"></i> ${name}</div>`).join("");
      const canvas = !loaded
        ? `<div class="pcb-phase2"><p>${RSI.esc(selected.name || "")} · ${RSI.esc(STATUS[selected.status] || "")}。这份示例只带了当前单的标注和板图。</p></div>`
        : (state.stage === "phase2"
          ? `<div class="pcb-phase2"><p>phase2：A7_0 规则求解。这一单还是 ${RSI.esc(STATUS[selected.status] || "")}，毫米表要等 review。</p></div>`
          : `<div class="pcb-canvas">
             ${pcb.image ? `<img src="${RSI.esc(pcb.image)}" alt="board" />` : "<p>未找到原图</p>"}
             ${svgOverlay(sample, state.mode)}
           </div>`);
      root.innerHTML = `<div class="pcb-app">
        <header class="pcb-top">
          <div class="pcb-brand"><strong>PCB Prediction</strong><span>prediction</span></div>
          <div class="pcb-modes">
            <button type="button" data-mode="dim" class="${state.mode === "dim" ? "on" : ""}">尺寸</button>
            <button type="button" data-mode="pad" class="${state.mode === "pad" ? "on" : ""}">Pad/Hole</button>
          </div>
          <div class="pcb-model">model=${RSI.esc((pcb.meta && pcb.meta.model_name) || "")} | ${RSI.esc(state.selected || "")}</div>
        </header>
        <div class="pcb-tools">
          <button type="button" class="pcb-btn">添加图片</button>
          <button type="button" data-stage="phase1" class="pcb-btn ${state.stage === "phase1" ? "on" : ""}">phase1</button>
          <button type="button" class="pcb-btn" disabled>重跑phase1</button>
          <button type="button" data-stage="phase2" class="pcb-btn ${state.stage === "phase2" ? "on" : ""}">phase2</button>
          <button type="button" class="pcb-btn" disabled>重跑phase2</button>
          <button type="button" class="pcb-btn" disabled>完成</button>
          <button type="button" class="pcb-btn" disabled>下载</button>
          <span class="pcb-status">${RSI.esc(STATUS[selected.status] || "")}</span>
          <span class="pcb-workers">LocAny ${RSI.esc(workers.locany || "")} · YOLO ${RSI.esc(workers.yolo || "")}</span>
          <span class="pcb-model">${RSI.esc(loaded ? pcb.job_dir : "")}</span>
        </div>
        <div class="pcb-main">
          <aside>
            <h3>样本列表</h3>
            <ul class="pcb-samples">${list}</ul>
            <h3>标注列表 <span>${state.mode === "pad" ? "Pad/Hole" : "尺寸"}</span></h3>
            <ul class="pcb-marks">${markList}</ul>
            <div class="pcb-editor-tools">${editor}</div>
            <h3>编辑 #${state.mark}</h3>
            <div class="pcb-fields">${fields}</div>
            <h3>图例</h3>
            <div class="pcb-legend">${legend}</div>
          </aside>
          <div class="pcb-stage">${canvas}</div>
        </div>
      </div>`;
      root.querySelectorAll("[data-mode]").forEach((btn) => {
        btn.addEventListener("click", () => { state.mode = btn.dataset.mode; state.mark = 0; paint(); });
      });
      root.querySelectorAll("[data-mark]").forEach((li) => {
        li.addEventListener("click", () => { state.mark = Number(li.dataset.mark); paint(); });
      });
      root.querySelectorAll("[data-stage]").forEach((btn) => {
        btn.addEventListener("click", () => { state.stage = btn.dataset.stage; paint(); });
      });
      root.querySelectorAll(".pcb-sample").forEach((li) => {
        li.addEventListener("click", () => { state.selected = li.dataset.job; paint(); });
      });
    }

    paint();
    return root;
  }


  TrajScene.publish({
    id: "example_pcb",
    key: "pcb",
    label: "PCB Prediction",
    atifDir: "pcb/atif/",
    styles: ["pcb/style.css"],
    adapt: adapt,
  });
  TrajScene.registerLayout("example_pcb", render);
})();
