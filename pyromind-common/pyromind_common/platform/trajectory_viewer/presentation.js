// The report layout is validated at Watch registration. Evidence is always text or media.
(() => {
  const finite = Number.isFinite;
  const percent = value => finite(value) ? (value * 100).toFixed(2) + "%" : "—";
  const points = value => finite(value) ? (value * 100).toFixed(2) : "—";
  const show = value => value == null ? "未提供" :
    typeof value === "string" ? value : JSON.stringify(value, null, 2);
  const read = (obj, key) => obj && Object.hasOwn(obj, key) ? obj[key] : undefined;
  function add(parent, tag, text, css) {
    const node = document.createElement(tag);
    if (css) node.className = css;
    if (text != null) node.textContent = text;
    parent.append(node);
    return node;
  }

  function start(data, reports, select) {
    document.body.classList.add("ev-report");
    const summary = document.querySelector(".eval-summary");
    const heading = summary.querySelector(".eval-summary-heading");
    if (data.baseline) add(heading, "b", data.unscored ? "基模 · 待评分" : "基模", "ev-step");
    else if (finite(data.step)) add(heading, "b", "Checkpoint " + data.step, "ev-step");
    const tools = add(summary, "div", "", "ev-tools");
    tools.append(summary.querySelector("label"));
    const metrics = summary.querySelector(".eval-metrics");
    const summaryValues = data.metrics || {};
    for (const [key, label, formatter] of [
      ["num_samples", "全量评测样本", String],
      ...(data.baseline ? [
        ["successful_predictions", "预测成功", String],
        ["failed_predictions", "预测失败", String]
      ] : []),
      ["mean_overall_score", "综合得分 / 100", points],
      ["pass_rate", "通过率", percent]
    ]) {
      if (!finite(summaryValues[key])) continue;
      const cell = add(metrics, "div");
      add(cell, "dt", label);
      add(cell, "dd", formatter(summaryValues[key]));
    }
    metrics.hidden = !metrics.childElementCount;
    const cases = reports.map(({atif}, index) => {
      const score = atif.extra?.eval ?? {};
      const value = score.overall_score ?? score.score;
      const label = finite(score.overall_score) ? points(score.overall_score) + " / 100" :
        finite(value) ? String(value) : data.baseline ? (score.error ? "执行失败" : "待评分") : "";
      select.options[index].textContent = (index + 1) + " / " + reports.length +
        "　" + (atif.trajectory_id || "") + "　" + label;
      return {index, value, failed: score.passed === false};
    });
    function next(n) {
      return (select.selectedIndex + n + cases.length) % cases.length;
    }
    function button(label, choose) {
      const btn = add(tools, "button", label);
      btn.onclick = () => {
        const index = choose();
        if (index === select.selectedIndex) return;
        select.selectedIndex = index;
        select.dispatchEvent(new Event("change"));
      };
    }
    if (reports.length > 1) {
      button("上一条", () => next(-1));
      button("下一条", () => next(1));
      const ranked = cases.filter(row => finite(row.value)).sort((a,b) => a.value - b.value);
      if (ranked.length) {
        button("最低分", () => ranked[0].index);
        button("最高分", () => ranked.at(-1).index);
      }
      if (cases.some(row => row.failed)) button("下一条未通过", () => {
        for (let i = 1; i <= cases.length; i++) if (cases[next(i)].failed) return next(i);
      });
    }
    add(tools, "small", "当前可查看 " + cases.length + " 条抽样轨迹");
  }

  function breakdown(parent, values, criteria) {
    const bars = add(parent, "div", "", "ev-bars");
    for (const [key, value] of Object.entries(values || {})) {
      if (!finite(value)) continue;
      const criterion = read(criteria, key);
      const line = add(bars, "div");
      const name = criterion?.label || key;
      add(line, "span", name);
      const max = criterion?.max;
      if (finite(max) && max > 0) {
        const progress = add(line, "progress");
        progress.max = max;
        progress.value = value;
        progress.setAttribute("aria-label", name);
      }
      const label = add(line, "b", value.toFixed(2) + (finite(max) ? " / " + max : ""));
      label.style.gridColumn = "3";
    }
  }

  function textContent(message) {
    const value = message?.content ?? message?.message;
    if (!Array.isArray(value) || !value.some(p => p?.type === "text")) return value;
    return value.filter(p => p?.type === "text").map(p => p.text).join("\n");
  }

  let dispose;
  function draw(view, atif, data, assets) {
    dispose?.();
    dispose = null;
    const score = atif.extra?.eval || {};
    const reference = read(data.references, atif.trajectory_id);
    const messages = atif.steps.filter(Boolean);
    const prediction = textContent(messages.findLast(m => ["assistant", "agent"].includes(m.role ?? m.source)));
    const inputs = messages.filter(m => (m.role ?? m.source) === "user");
    const images = inputs.flatMap(m => m.content ?? m.message)
      .filter(p => ["image", "image_url", "input_image"].includes(p?.type) ||
        (data.baseline && p?.type === "missing_image"))
      .map(p => p.path ?? p.image_url?.url ?? p.image_url ?? p.url ?? p.source?.url)
      .filter(url => typeof url === "string");
    if (data.baseline) {
      for (const [i, id] of images.entries()) {
        const src = read(assets, id);
        images[i] = typeof src === "string" && src.startsWith("data:image/") ? src : "";
      }
    } else if (!images.length && typeof atif.extra?.image === "string") {
      images.push(atif.extra.image);
    }
    const layout = document.querySelector("#eval-layout").content.cloneNode(true);
    const slots = [...layout.querySelectorAll("[data-eval]")];
    const fields = new Set(slots.map(slot => slot.dataset.eval));
    view.replaceChildren(layout);
    const showPoints = (parent, values) => breakdown(parent, values, data.criteria);
    function media(slot) {
      if (images.length) dispose = window.TrajAnnotations.media(slot, images);
      else add(slot, "p", "本条样本没有原图。", "ev-note");
    }
    function compare(slot) {
      dispose = window.TrajAnnotations.draw(slot, {
        images, reference, prediction, pairs: Array.isArray(score.pairs) ? score.pairs : [],
        lineTypes: (slot.dataset.lines || "").split(/[,\s]+/).filter(Boolean),
        scale: Number(slot.dataset.scale), showPoints,
      });
      if (dispose) return;
      const stack = add(slot, "section", "", "stack");
      const answers = add(stack, "section", "", "columns");
      for (const [key, title, value] of [
        ["reference", "参考答案", reference], ["prediction", "模型预测", prediction],
      ]) {
        if (fields.has(key)) continue;
        const panel = add(answers, "div", "", "panel");
        add(panel, "h3", title);
        add(panel, "div", show(value)).dataset.eval = key;
      }
      if (!answers.childElementCount) answers.remove();
      if (images.length) media(stack);
    }
    if (images.length && !fields.has("comparison") && !fields.has("media")) {
      const original = document.createElement("div");
      view.prepend(original);
      media(original);
    }
    for (const slot of slots) {
      const key = slot.dataset.eval;
      switch (key) {
        case "media": media(slot); break;
        case "comparison": compare(slot); break;
        case "prediction": slot.textContent = show(prediction); break;
        case "reference": slot.textContent = show(reference); break;
        case "input": slot.textContent = inputs.map(textContent).filter(Boolean).join("\n") || "未提供"; break;
        case "scores": {
          const title = add(slot, "div", "", "ev-title");
          add(title, "b", "本条得分");
          const pending = data.baseline && !finite(score.overall_score) && typeof score.passed !== "boolean";
          add(title, "strong", pending ? (score.error ? "执行失败" : "待评分") :
            finite(score.overall_score) ? points(score.overall_score) + " / 100" : show(score.score));
          if (typeof score.passed === "boolean") {
            add(title, "span", score.passed ? "通过" : "未通过", score.passed ? "ev-positive" : "ev-negative");
          }
          showPoints(slot, score.components);
          if (data.baseline && !score.components) {
            for (const item of score.rubric_results || []) {
              if (item?.name && finite(item.score)) breakdown(slot, {[item.name]: item.score});
            }
          }
          break;
        }
        case "criteria": {
          if (data.baseline && !Object.keys(data.criteria || {}).length) {
            for (const item of score.rubric_results || []) {
              if (!item?.name) continue;
              const weight = finite(item.weight) ? " · 权重 " + item.weight : "";
              add(slot, "p", item.name + weight + (item.required ? " · 必须满足" : ""));
              if (item.criterion) add(slot, "small", item.criterion);
            }
            if (data.aggregation) add(slot, "small", data.aggregation);
            if (!slot.textContent) add(slot, "small", data.unscored ? "待评分" : "未提供评分项");
            break;
          }
          for (const rule of Object.values(data.criteria || {})) {
            add(slot, "p", rule.label + (finite(rule.max) ? " · " + rule.max + " 分" : " · 必须满足"));
          }
          add(slot, "small", data.aggregation || "未提供汇总规则");
          break;
        }
        case "metrics":
          breakdown(slot, score.metrics ?? Object.fromEntries(
            Object.entries(score).filter(([k, v]) => finite(v) && !["score", "overall_score"].includes(k))
          ));
          if (!slot.textContent) slot.textContent = "未提供分项指标";
          break;
        default: {
          const field = key.slice(key.indexOf(".") + 1);
          const value = key.startsWith("aggregate.") ? read(data.metrics, field) :
            read(score, field) ?? read(score.metrics, field);
          slot.textContent = finite(value) || typeof value === "boolean" ? String(value) : "—";
        }
      }
    }
    const detail = add(view, "details", "", "ev-raw");
    add(detail, "summary", "查看评分明细");
    add(detail, "pre", show(score));
  }
  window.TrajPresentation = {start, draw};
})();
