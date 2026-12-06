// Render the PCB detection result alongside the original, still inspectable reply.
(() => {
  function adaptEvaluation(atif) {
    if (!atif || atif.extra?.image) return atif;
    const load = atif.steps?.find(step => step?.name === "load_sample");
    const images = load?.output?.images_loaded;
    if (!Array.isArray(images)) return atif;
    const image = images.find(item => typeof item?.source === "string" && item.source);
    if (!image) return atif;
    const id = String(atif.sample_id || atif.trajectory_id || "sample");
    const steps = [{
      step_id: 1,
      source: "user",
      message: [{type: "image", source: {path: image.source, media_type: image.mime}}],
    }];
    return {
      ...atif,
      schema_version: "ATIF-v1.7",
      trajectory_id: id,
      steps,
      extra: {
        ...atif.extra,
        image: image.source,
        jobs: [{job_id: id, name: id, status: "done"}],
        selected_job_id: id,
      },
    };
  }

  function prepare(atif) {
    const steps = atif.steps || [];
    const reply = steps.findLast(step =>
      ["agent", "assistant"].includes(step.source) && typeof step.message === "string");
    if (!reply) return null;

    const tagged = reply.message.match(/^\s*<analysis>([\s\S]*?)<\/analysis>\s*/);
    const answer = tagged ? reply.message.slice(tagged[0].length).trim() : reply.message.trim();
    const json = answer.match(/^```(?:json)?[ \t]*\n([\s\S]*?)\n?```$/i)?.[1] ?? answer;
    if (!/^pcb\b|^pcb_/i.test(atif.extra?.eval?.task || "") &&
        !(json.includes('"image_width"') && json.includes('"defects"'))) return null;

    if (tagged) {
      reply.reasoning_content ||= tagged[1].trim();
      reply.message = answer;
    }
    try {
      const result = JSON.parse(json);
      if (!(result.image_width > 0 && result.image_height > 0) ||
          !Array.isArray(result.defects)) return { error: "预测缺少图像尺寸或缺陷列表" };
      return result;
    } catch {
      return { error: "模型返回的缺陷 JSON 不完整，无法绘制标注" };
    }
  }

  function render(root, prediction) {
    const panel = document.createElement("section");
    panel.setAttribute("aria-label", "PCB 缺陷标注");
    const title = document.createElement("h3");
    title.textContent = "PCB 缺陷标注";
    panel.append(title);
    if (prediction.error) {
      const status = document.createElement("p");
      status.textContent = prediction.error;
      panel.append(status);
      root.prepend(panel);
      return;
    }

    const image = root.querySelector("img");
    if (!image) return;
    const canvas = document.createElement("canvas");
    canvas.style.maxWidth = "100%";
    canvas.style.height = "auto";
    canvas.setAttribute("aria-label", "原图上的缺陷框和分割轮廓");
    panel.append(canvas);
    root.prepend(panel);
    const ctx = canvas.getContext("2d");
    const palette = ["#ef4444", "#f59e0b", "#38bdf8", "#a78bfa"];
    const finite = coordinates => Array.isArray(coordinates) && coordinates.every(Number.isFinite);

    function draw() {
      if (!canvas.isConnected || !image.naturalWidth || !ctx) return;
      const scale = Math.min(1, 2048 / Math.max(image.naturalWidth, image.naturalHeight));
      canvas.width = Math.max(1, Math.round(image.naturalWidth * scale));
      canvas.height = Math.max(1, Math.round(image.naturalHeight * scale));
      ctx.drawImage(image, 0, 0, canvas.width, canvas.height);
      ctx.lineWidth = 2;
      ctx.font = "14px sans-serif";
      const x = coordinate => canvas.width * coordinate / prediction.image_width;
      const y = coordinate => canvas.height * coordinate / prediction.image_height;
      for (const [index, defect] of prediction.defects.entries()) {
        if (!defect || typeof defect !== "object") continue;
        const color = palette[index % palette.length];
        ctx.strokeStyle = color;
        ctx.fillStyle = color;
        const polygons = Array.isArray(defect.segmentation) ? defect.segmentation : [];
        for (const polygon of polygons) {
          if (!finite(polygon) || polygon.length < 6 || polygon.length % 2) continue;
          ctx.beginPath();
          ctx.moveTo(x(polygon[0]), y(polygon[1]));
          for (let i = 2; i < polygon.length; i += 2) ctx.lineTo(x(polygon[i]), y(polygon[i + 1]));
          ctx.closePath();
          ctx.stroke();
        }
        if (finite(defect.bbox) && defect.bbox.length === 4) {
          const [left, top, width, height] = defect.bbox;
          if (!(width > 0 && height > 0)) continue;
          ctx.strokeRect(x(left), y(top), x(width), y(height));
          if (typeof defect.category === "string") {
            ctx.fillText(defect.category, x(left), Math.max(14, y(top) - 4));
          }
        }
      }
    }

    if (image.complete) draw();
    else image.addEventListener("load", draw, { once: true });
  }

  window.TrajPcbPrediction = { adaptEvaluation, prepare, render };
})();
