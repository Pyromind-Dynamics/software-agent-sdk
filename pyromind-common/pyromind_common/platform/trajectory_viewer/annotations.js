(() => {
  const names = {rect: "框", circle: "点", line: "线"};

  function add(parent, tag, cls, text) {
    const node = document.createElement(tag);
    if (cls) node.className = cls;
    if (text != null) node.textContent = text;
    parent.append(node);
    return node;
  }

  function button(parent, text, action) {
    const node = add(parent, "button", "", text);
    node.type = "button";
    node.onclick = action;
    return node;
  }

  function tagged(text, lineTypes) {
    const coordinates = part => {
      if (!/^(?:\s*<\s*\d+(?:\.\d+)?\s*>){2,4}\s*$/.test(part)) return [];
      return part.match(/\d+(?:\.\d+)?/g).map(Number);
    };
    return text.split("<ref>").slice(1).map(chunk => {
      const match = chunk.match(/^([^<>:]+):([^<>]+)<\/ref>\s*<box>(.*?)<\/box>(?:\s*<box>(.*?)<\/box>)?/s);
      if (!match) return null;
      const label = match[1].trim();
      const first = coordinates(match[3]);
      const second = coordinates(match[4]);
      return {
        label, value: match[2].trim(),
        [first.length === 2 ? "point" : "bbox"]: first,
        [second.length === 2 ? "target" : lineTypes.includes(label) ? "line" : "region"]: second,
      };
    });
  }

  // Raw pixel coordinates are ambiguous without an explicit comparison scale.
  // Preserve invalid line positions and draw on the inspection image only.
  function numbered(text) {
    return text.trim().split(/\r?\n/).map(line => {
      const match = line.trim().match(/^\d+\.\s+([\w-]+)\s+(?:xyxy=\s*)?\[([^\[\]]+)\]$/);
      if (!match) return null;
      const values = match[2].split(",").map(s => s.trim());
      if (values.length !== 4 || !values.every(s => /^\d+(?:\.0+)?$/.test(s))) return null;
      return {label: match[1], bbox: values.map(Number)};
    });
  }

  function parse(raw, lineTypes, scale, boxes) {
    let data = raw;
    if (typeof raw === "string") {
      try { data = JSON.parse(raw); }
      catch { data = boxes ? numbered(raw) : tagged(raw, lineTypes); }
    }
    const rows = Array.isArray(data) ? data : data?.objects ?? data?.annotations ?? [data];
    const items = new Map();
    if (!Array.isArray(rows)) return items;
    rows.forEach((row, index) => {
      const image = row?.image_index ?? 0;
      if (!row || typeof row !== "object" || !Number.isSafeInteger(image) || image < 0) return;
      const shapes = [];
      for (const [kind, coords] of [
        ["rect", row.bbox], ["rect", row.region], ["line", row.line],
        ["circle", row.point], ["circle", row.target],
      ]) {
        if (!Array.isArray(coords) || coords.length !== (kind === "circle" ? 2 : 4) ||
            !coords.every(n => Number.isFinite(n) && n >= 0 && n <= scale)) continue;
        const [x, y, x2, y2] = coords;
        if (kind === "rect" && (x >= x2 || y >= y2)) continue;
        if (kind === "line" && x === x2 && y === y2) continue;
        shapes.push({kind, coords});
      }
      if (!shapes.length) return;
      const label = [row.label ?? row.type, row.value ?? row.text]
        .filter(v => typeof v === "string" || typeof v === "number").join(" · ");
      // Evaluator pair IDs refer to the original 1-based positions, including invalid rows.
      items.set(index + 1, {label: label || "标记", shapes, image});
    });
    return items;
  }

  function safeImage(src) {
    if (typeof src !== "string" || !src) return false;
    if (/^blob:\S+$/i.test(src) || /^data:image\/(?:png|jpeg|webp|gif);base64,[a-z0-9+/]+=*$/i.test(src)) return true;
    try {
      return src.split("/").every(segment => {
        const name = decodeURIComponent(segment);
        return name && name !== "." && name !== ".." && !/[:/\\?#\x00-\x1f]/.test(name);
      });
    } catch { return false; }
  }

  function overlay(parent, tag, attrs) {
    const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
    for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, value);
    parent.append(node);
    return node;
  }

  function diagram(parent, src, index, columns = [], scale = 1000) {
    const tools = add(parent, "div", "ev-tools");
    const panel = add(parent, "div", "ev-scroll");
    const board = add(panel, "div", "ev-board");
    const image = add(board, "img");
    image.alt = "原图 " + (index + 1);
    const svg = columns.length && overlay(board, "svg", {
      viewBox: "0 0 " + scale + " " + scale, preserveAspectRatio: "none", "aria-hidden": "true",
    });
    const layers = columns.map(col => {
      const layer = overlay(svg, "g", {class: col.cls});
      for (const item of col.items.values()) {
        if (item.image !== index) continue;
        item.group = overlay(layer, "g", {});
        for (const {kind, coords: [x, y, x2, y2]} of item.shapes) {
          if (kind === "rect") overlay(item.group, kind, {x, y, width: x2 - x, height: y2 - y});
          if (kind === "circle") overlay(item.group, kind, {cx: x, cy: y, r: scale * 0.007});
          if (kind === "line") overlay(item.group, kind, {x1: x, y1: y, x2, y2});
        }
      }
      return layer;
    });
    const modes = columns.length ? ["原图", "标注 GT", "模型预测", "叠加"] : [];
    const controls = modes.map((label, i) => button(tools, label, () => mode(i)));
    function mode(mask) {
      controls.forEach((btn, i) => btn.setAttribute("aria-pressed", i === mask));
      layers.forEach((layer, i) => layer.style.display = mask & (1 << i) ? "" : "none");
    }
    mode(3);
    let zoom = 1;
    function fit(level, x = scale / 2, y = scale / 2) {
      zoom = Math.min(8, Math.max(1, level));
      zoomLabel.textContent = Math.round(zoom * 100) + "%";
      if (!image.naturalWidth) return;
      const width = Math.min(panel.clientWidth, panel.clientHeight * image.naturalWidth / image.naturalHeight);
      board.style.width = Math.max(1, width * zoom) + "px";
      panel.scrollLeft = board.offsetWidth * x / scale - panel.clientWidth / 2;
      panel.scrollTop = board.offsetHeight * y / scale - panel.clientHeight / 2;
    }
    function resize(factor) {
      const center = (scroll, client, size) => size > client ? scale * (scroll + client / 2) / size : scale / 2;
      fit(zoom * factor, center(panel.scrollLeft, panel.clientWidth, board.offsetWidth),
        center(panel.scrollTop, panel.clientHeight, board.offsetHeight));
    }
    const zoomTools = add(tools, "div", "ev-zoom");
    button(zoomTools, "−", () => resize(1 / 1.5)).title = "缩小";
    const zoomLabel = add(zoomTools, "span", "", "100%");
    button(zoomTools, "+", () => resize(1.5)).title = "放大";
    button(zoomTools, "适应", () => fit(1));
    image.onerror = () => {
      tools.remove();
      panel.replaceChildren();
      add(panel, "p", "", "原图不可用。");
    };
    image.onload = () => fit(zoom);
    if (safeImage(src)) image.src = src;
    else image.onerror();
    const observer = new ResizeObserver(() => resize(1));
    observer.observe(panel);
    return {
      dispose: () => observer.disconnect(),
      focus(selected) {
        mode(3);
        const xs = [], ys = [];
        for (const item of selected) {
          if (item.image !== index) continue;
          for (const {coords} of item.shapes) coords.forEach((n, i) => (i % 2 ? ys : xs).push(n));
        }
        if (!xs.length) return fit(1);
        const left = Math.min(...xs), right = Math.max(...xs);
        const top = Math.min(...ys), bottom = Math.max(...ys);
        const extent = Math.max(right - left, bottom - top);
        fit(extent ? Math.min(6, scale * 0.76 / extent) : 6, (left + right) / 2, (top + bottom) / 2);
      },
    };
  }

  function media(parent, images) {
    const grid = add(parent, "section", "columns");
    const views = images.map((src, i) => {
      const pane = add(grid, "div", "ev-pane");
      if (images.length > 1) add(pane, "h3", "ev-note", "原图 " + (i + 1));
      return diagram(pane, src, i);
    });
    return () => views.forEach(view => view.dispose());
  }

  function draw(parent, {images = [], reference, prediction, pairs, lineTypes = [], scale, showPoints}) {
    const explicitScale = Number.isFinite(scale) && scale > 0;
    const boxes = explicitScale && typeof reference === "string" &&
      /^\s*\d+\.\s+[\w-]+\s+xyxy=\s*\[/.test(reference);
    if (!explicitScale) scale = 1000;
    const columns = [reference, prediction].map((raw, i) => ({
      label: i ? "模型预测" : "标注 GT", cls: i ? "ev-pred" : "ev-gt",
      raw, items: parse(raw, lineTypes, scale, boxes),
    }));
    if (!explicitScale && !lineTypes.length && !columns.some(col => col.items.size)) return null;
    const grid = add(parent, "section", "ev-grid");
    const left = add(grid, "section", "ev-pane");
    const right = add(grid, "section", "ev-pane");
    if (!images.length) add(left, "p", "ev-note", "本条样本没有原图。");
    const diagrams = images.map((src, index) => {
      if (images.length > 1) add(left, "h3", "ev-note", "原图 " + (index + 1));
      return diagram(left, src, index, columns, scale);
    });
    const legend = add(left, "div", "ev-legend");
    add(legend, "span", "ev-gt", "标注 GT · 实线");
    add(legend, "span", "ev-pred", "模型预测 · 虚线");

    const links = new Map();
    for (const pair of Array.isArray(pairs) ? pairs : []) {
      const gt = columns[0].items.get(pair?.reference);
      const pred = columns[1].items.get(pair?.prediction);
      if (!gt || !pred || links.has(gt) || links.has(pred)) continue;
      const link = {pair, selected: [gt, pred]};
      links.set(gt, link);
      links.set(pred, link);
    }
    const controls = add(right, "div", "ev-tools ev-focus");
    const help = links.size ? "点击标记，高亮匹配项" : "点击标记单独查看，两列顺序独立";
    const status = add(controls, "span", "", help);
    const detail = add(right, "div", "ev-detail");
    function focus(item, label) {
      const {pair, selected} = links.get(item) ?? {selected: item ? [item] : []};
      detail.replaceChildren();
      for (const col of columns) {
        for (const entry of col.items.values()) {
          const active = selected.includes(entry);
          if (entry.group) entry.group.style.display = !item || active ? "" : "none";
          entry.button.setAttribute("aria-pressed", active);
          if (active) {
            const shapes = entry.shapes.map(s => names[s.kind] + " (" + s.coords.join(", ") + ")");
            add(detail, "p", "ev-note", col.label + " · " + shapes.join("　"));
          }
        }
      }
      diagrams.forEach(view => view.focus(selected));
      status.textContent = pair ? "GT " + pair.reference + " ↔ 预测 " + pair.prediction : label;
      if (pair?.points && showPoints) {
        add(detail, "small", "", "该配对的原始得分");
        showPoints(detail, pair.points);
      }
    }
    button(controls, "显示全部", () => focus(null, help));
    const compare = add(right, "div", "ev-columns");
    const raw = add(parent, "details", "ev-raw");
    add(raw, "summary", "", "核对标注与预测原文");
    columns.forEach((col, i) => {
      const list = add(compare, "div", col.cls);
      add(list, "b", "", col.label + " · " + col.items.size);
      if (!col.items.size) {
        add(list, "p", "ev-note", col.raw == null ? "没有原文" : "无可绘制标记，请查看原文");
        if (col.raw != null) raw.open = true;
      }
      for (const [id, item] of col.items) {
        const pair = links.get(item)?.pair;
        item.button = button(list, "", () => focus(item, col.label + " " + id));
        add(item.button, "b", "", id + "　" + item.label);
        const match = pair ? " ↔ " + (i ? pair.reference : pair.prediction) : "";
        const origin = images.length > 1 ? "原图 " + (item.image + 1) + " · " : "";
        add(item.button, "small", "", origin + item.shapes.map(s => names[s.kind]).join("、") + match);
      }
      add(raw, "h3", "", col.label);
      add(raw, "pre", "", col.raw == null ? "未提供" :
        typeof col.raw === "string" ? col.raw : JSON.stringify(col.raw, null, 2));
    });
    return () => diagrams.forEach(view => view.dispose());
  }

  window.TrajAnnotations = {draw, media};
})();
