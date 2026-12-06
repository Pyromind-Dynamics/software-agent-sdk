// Lightweight file_tree part — paths + status badges (not a full EnvironmentStage).
(function () {
  const reg = window.TrajRegistry;
  if (!reg) return;

  function statusClass(st) {
    const s = String(st || "").toLowerCase();
    if (s === "created" || s === "create") return "traj-fs-created";
    if (s === "modified" || s === "edit" || s === "append") return "traj-fs-modified";
    if (s === "deleted" || s === "delete") return "traj-fs-deleted";
    if (s === "env") return "traj-fs-env";
    return "traj-fs-touched";
  }

  function renderFileTree(part) {
    const nodes = (part && part.nodes) || [];
    if (!nodes.length) {
      return `<div class="traj-file-tree hint">file_tree · empty</div>`;
    }
    const rows = nodes.map((n) => {
      const path = RSI.esc(String(n.path || "?"));
      const st = RSI.esc(String(n.status || n.op || "touched"));
      const tip = RSI.esc(String(n.summary || ""));
      return `<div class="traj-fs-row ${statusClass(n.status || n.op)}" title="${tip}">`
        + `<span class="traj-fs-badge">${st}</span>`
        + `<span class="traj-fs-path">${path}</span></div>`;
    }).join("");
    const open = nodes.length <= 12 ? " open" : "";
    return `<details class="conv-fold traj-file-tree"${open}>`
      + `<summary>workspace files · ${nodes.length}</summary>`
      + `<div class="traj-fs-list">${rows}</div></details>`;
  }

  reg.registerPart("file_tree", renderFileTree, { builtin: true });
  window.TrajFileTree = { render: renderFileTree };
})();
