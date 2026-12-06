// example_web_agent: WebArena / WebRL trajectory with per-step screenshots.
(function () {
  function project(atif) {
    const x = (atif && atif.extra) || {};
    const view = Array.isArray(x.view_steps) ? x.view_steps : [];
    const steps = view.length
      ? view
      : (atif.steps || [])
        .filter((s) => s.source === "agent")
        .map((s, i) => {
          const obs = ((((s.observation || {}).results) || [])[0] || {}).extra || {};
          const tc = ((s.tool_calls || [])[0]) || {};
          return {
            index: i,
            screenshot: (s.extra && s.extra.screenshot) || obs.screenshot || "",
            reasoning: s.reasoning_content || "",
            answer: typeof s.message === "string" ? s.message : "",
            tool_name: tc.function_name || "",
            tool_args: tc.arguments || {},
            html_snippet: obs.html_snippet || "",
          };
        });
    return {
      task_id: x.task_id,
      intent: x.intent || "",
      score: x.score,
      success: !!x.success,
      num_steps: x.num_steps != null ? x.num_steps : steps.length,
      model: (atif.agent && atif.agent.model_name) || "",
      viewport: x.viewport || {},
      token_usage: x.token_usage || {},
      source: x.source || "",
      steps: steps,
    };
  }

  function adapt(payload) {
    const atif = TrajAtif.coerce(payload);
    return TrajSchema.emptyEpisode({
      id: atif.trajectory_id,
      layout: "example_web_agent",
      adapters_used: ["example_web_agent"],
      extensions: {
        atif: atif,
        eval: (atif.extra && atif.extra.eval) || null,
        webAgent: project(atif),
      },
    });
  }

  function argsHtml(args) {
    if (!args || typeof args !== "object") return "";
    const keys = Object.keys(args);
    if (!keys.length) return "";
    return keys.map((k) =>
      `<span class="wa-arg"><em>${RSI.esc(k)}</em>=${RSI.esc(String(args[k]))}</span>`
    ).join(" ");
  }

  function render(doc, root) {
    const wa = ((doc.extensions || {}).webAgent) || {};
    const steps = wa.steps || [];
    let active = 0;
    const vp = wa.viewport || {};
    const tok = wa.token_usage || {};

    function paint() {
      const s = steps[active] || {};
      const toolLine = s.tool_name
        ? `<div class="wa-tool"><code>${RSI.esc(s.tool_name)}</code> ${argsHtml(s.tool_args)}</div>`
        : "";
      root.innerHTML = `<div class="wa-app">
        <header class="wa-top">
          <div class="wa-intent">
            <span class="wa-badge ${wa.success ? "ok" : "fail"}">${wa.success ? "pass" : "fail"} · ${RSI.esc(wa.score)}</span>
            <h2>${RSI.esc(wa.intent || "Web agent task")}</h2>
            <p class="wa-meta">task ${RSI.esc(wa.task_id)} · ${RSI.esc(wa.model || "?")} · ${RSI.esc(wa.num_steps)} steps
              · ${RSI.esc(vp.width || "?")}×${RSI.esc(vp.height || "?")}
              · tok ${RSI.esc(tok.total_tokens != null ? tok.total_tokens : "–")}
              · ${RSI.esc(wa.source || "")}</p>
          </div>
        </header>
        <div class="wa-body">
          <aside class="wa-rail">
            <div class="wa-rail-head">Steps</div>
            <ol class="wa-steps">
              ${steps.map((st, i) => `
                <li class="${i === active ? "on" : ""}" data-i="${i}">
                  <span class="n">${i + 1}</span>
                  <span class="t">${RSI.esc(st.tool_name || "action")}</span>
                </li>`).join("")}
            </ol>
          </aside>
          <section class="wa-main">
            <div class="wa-shot">
              ${s.screenshot
                ? `<img src="${RSI.esc(s.screenshot)}" alt="step ${active} screenshot" />`
                : `<div class="wa-empty">no screenshot</div>`}
            </div>
            <div class="wa-panel">
              <div class="wa-panel-head">Step ${active + 1} / ${steps.length}</div>
              ${toolLine}
              ${s.reasoning ? `<pre class="wa-think">${RSI.esc(s.reasoning)}</pre>` : ""}
              <pre class="wa-answer">${RSI.esc(s.answer || "")}</pre>
              ${s.html_snippet ? `<details class="wa-html"><summary>Simplified HTML (snippet)</summary><pre>${RSI.esc(s.html_snippet)}</pre></details>` : ""}
            </div>
          </section>
        </div>
      </div>`;

      root.querySelectorAll(".wa-steps li").forEach((li) => {
        li.addEventListener("click", () => {
          active = Number(li.dataset.i) || 0;
          paint();
        });
      });
    }

    paint();
    return root;
  }

  TrajScene.publish({
    id: "example_web_agent",
    key: "web-agent",
    label: "Web Agent",
    atifDir: "web-agent/atif/",
    styles: ["web-agent/style.css"],
    adapt: adapt,
  });
  TrajScene.registerLayout("example_web_agent", render);
})();
