// example_multi_turn: ATIF → rollout page (adapt + layout).
(function () {
  function projectDetail(atif) {
    const x = (atif && atif.extra) || {};
    return {
      rollout_id: atif.trajectory_id || x.rollout_id,
      iteration: x.iteration,
      label: x.label || atif.trajectory_id,
      agent: (atif.agent && atif.agent.name) || x.agent,
      prompt_variant: x.prompt_variant,
      prompt_lang: x.prompt_lang,
      status: x.status,
      success: x.success,
      total_reward: x.total_reward,
      a_e: x.a_e,
      num_turns: x.num_turns,
      num_steps: x.num_turns || x.num_steps,
      response_length: x.response_length,
      offload_count: x.offload_count,
      offload_outside_think_count: x.offload_outside_think_count,
      offload_turn_adv_cap: x.offload_turn_adv_cap,
      small_prompt_tokens: x.small_prompt_tokens,
      small_output_tokens: x.small_output_tokens,
      glm_input_tokens: x.glm_input_tokens,
      glm_output_tokens: x.glm_output_tokens,
      glm_error_count: x.glm_error_count,
      timeout: x.timeout,
      truncated: x.truncated,
      empty_patch: x.empty_patch,
      forks: x.forks,
      group_index: x.group_index,
      sample_index: x.sample_index,
      protocol: x.protocol,
      turn_rewards: x.turn_rewards,
      turn_labels: x.turn_labels,
      turn_adv: x.turn_adv,
      turn_as: x.turn_as,
      turn_resid: x.turn_resid,
      turn_protocol: x.turn_protocol,
      gigpo: x.gigpo,
    };
  }

  function adapt(payload, opts) {
    const atif = TrajAtif.coerce(payload);
    const episode = TrajAdapters.atif(atif, opts);
    episode.extensions = Object.assign({}, episode.extensions || {}, {
      atif: atif,
      eval: (atif.extra && atif.extra.eval) || null,
      agentic: { detail: projectDetail(atif), conversation: null },
    });
    return episode;
  }

  function flags(r) {
    const out = [];
    if (r.timeout) out.push("timeout");
    if (r.truncated) out.push("truncated");
    if (r.empty_patch) out.push("empty patch");
    return out;
  }

  function listHtml(r) {
    const f = flags(r);
    return `<li class="rollout-item active" data-id="${RSI.esc(r.rollout_id)}">
      <div class="ri-top">
        <span class="ri-label">${RSI.esc(r.label || r.rollout_id)}</span>
        <span class="pill ${r.success ? "ok" : "fail"}">${r.success ? "solved" : "fail"}</span>
      </div>
      <div class="ri-sub">
        <span>${RSI.esc(r.agent || "?")}</span>
        <span>r ${RSI.fmt(r.total_reward, 2)}</span>
        <span>A<sub>E</sub> ${RSI.fmt(r.a_e, 2)}</span>
        <span>${Number(r.num_steps) || 0} turns</span>
        <span>off ${Number(r.offload_count) || 0}</span>
        ${r.prompt_lang ? `<span class="vari">${RSI.esc(r.prompt_lang)}</span>` : ""}
        ${r.prompt_variant ? `<span class="vari">${RSI.esc(r.prompt_variant)}</span>` : ""}
        ${f.length ? `<span class="flag">${RSI.esc(f.join(" · "))}</span>` : ""}
      </div>
    </li>`;
  }

  // GiGPO A_t = A_E + w·A_S + w_r·(r_t − mean r); dump arrays are 0-indexed,
  // chips / conversation turns are 1-based (same as dashboard rollout.js).
  function advantageHtml(r) {
    const labels = r.turn_labels || [];
    const rewards = r.turn_rewards || [];
    const adv = r.turn_adv || [];
    const as = r.turn_as || [];
    const resid = r.turn_resid || [];
    const proto = r.turn_protocol || [];
    const n = Math.max(labels.length, rewards.length, adv.length);
    if (!n) return "";
    const hasAdv = adv.length > 0;
    const caption = hasAdv
      ? "turns · label · A_t = A_E + w·A_S + w_r·(r_t − mean r), delegated turns clipped to their offload cap — the GiGPO advantage training used"
      : "turns · label · turn reward (this ATIF has no advantage arrays)";

    function protoTip(i) {
      const p = proto[i];
      if (!p) return "";
      const bits = [];
      if (p.violation) bits.push("marker violation");
      if (p.outside_think) bits.push("outside think");
      if (p.offload) bits.push("delegated");
      if (p.marks) bits.push(`${p.marks} marker${p.marks > 1 ? "s" : ""}`);
      if (p.orphan_open) bits.push(`${p.orphan_open} orphan open`);
      if (p.malformed) bits.push(`${p.malformed} malformed`);
      return bits.join(" · ");
    }
    function protoMark(i) {
      const p = proto[i];
      if (!p) return "";
      const cls = (p.violation || p.outside_think) ? "bad" : "neutral";
      const label = p.violation ? "!" : (p.outside_think ? "×" : "◆");
      return `<span class="proto-mark ${cls}">${label}</span>`;
    }

    const chips = Array.from({ length: n }, (_, i) => {
      const a = hasAdv && adv[i] !== undefined && adv[i] !== null ? Number(adv[i]) : null;
      const val = a === null ? Number(rewards[i]) : a;
      const cls = val > 0 ? "ok" : (val < 0 ? "bad" : "");
      const turnId = i + 1;
      const pt = protoTip(i);
      const tip = (a === null
        ? `turn ${turnId} reward ${RSI.fmt(rewards[i], 4)}`
        : `turn ${turnId} · A_t ${RSI.fmt(a, 4)} · A_S ${RSI.fmt(as[i], 4)} · r_t ${RSI.fmt(rewards[i], 4)} · r_t−mean ${RSI.fmt(resid[i], 4)}`)
        + (pt ? ` · ${pt}` : "");
      return `<span class="turn-chip ${cls}" data-turn="${turnId}" role="button" tabindex="0" title="${RSI.esc(tip)}">${turnId}`
        + `${labels[i] ? " " + RSI.esc(labels[i]) : ""} · ${RSI.fmt(val, a === null ? 4 : 3)}${protoMark(i)}</span>`;
    }).join("");

    let table = "";
    if (hasAdv) {
      const rows = Array.from({ length: adv.length }, (_, i) => `
        <tr><td class="mono">${i + 1}</td><td class="lbl">${RSI.esc(labels[i] || "–")}</td>
        <td>${RSI.fmt(rewards[i], 4)}</td><td>${RSI.fmt(as[i], 4)}</td>
        <td>${RSI.fmt(resid[i], 4)}</td><td class="mono">${RSI.fmt(adv[i], 4)}</td>
        <td class="mono">${protoMark(i)} ${RSI.esc(protoTip(i))}</td></tr>`).join("");
      table = `<details class="payload"><summary>per-turn decomposition · ${adv.length} turns · A_t = A_E + w·A_S + w_r·(r_t − mean r)</summary>`
        + `<table class="adv-table"><thead><tr><th>#</th><th class="lbl">label</th><th>r_t</th><th>A_S</th><th>r_t − mean r</th><th>A_t</th><th>marker</th></tr></thead>`
        + `<tbody>${rows}</tbody></table></details>`;
    }
    return `<div class="spark-caption hint">${caption}</div><div class="turn-row">${chips}</div>${table}`;
  }

  function bindTurnChips(root, turnsEl) {
    if (!turnsEl) return;
    const convRoot = root.querySelector(".conv") || root;
    turnsEl.querySelectorAll(".turn-chip[data-turn]").forEach((chip) => {
      const go = () => {
        turnsEl.querySelectorAll(".turn-chip.is-active").forEach((c) => c.classList.remove("is-active"));
        chip.classList.add("is-active");
        if (window.TrajShell && typeof TrajShell.focusTurn === "function") {
          TrajShell.focusTurn(convRoot, chip.dataset.turn);
        } else if (window.TrajChat && typeof TrajChat.focusTurn === "function") {
          TrajChat.focusTurn(convRoot, chip.dataset.turn);
        }
      };
      chip.addEventListener("click", go);
      chip.addEventListener("keydown", (e) => {
        if (e.key === "Enter" || e.key === " ") {
          e.preventDefault();
          go();
        }
      });
    });
  }

  function render(doc, root) {
    const view = ((doc.extensions || {}).agentic) || {};
    const r = view.detail || {};
    const chat = window.TrajChat;
    const conv = chat ? chat.messagesHtml(doc.messages || [], { assets: {} }) : "";
    const g = r.gigpo || {};
    const hasAdv = Array.isArray(r.turn_adv) && r.turn_adv.length > 0;
    root.innerHTML = `<div class="rollout-layout ex-multi-turn">
      <div class="card rollout-list-card">
        <div class="card-head"><h3>Trajectories</h3><span class="hint">step ${RSI.esc(r.iteration)}</span></div>
        <ul class="rollout-list">${listHtml(r)}</ul>
      </div>
      <div class="card rollout-detail-card">
        <div class="card-head"><h3>${RSI.esc(r.label || "Trajectory")}</h3>
          <span class="hint">step ${RSI.esc(r.iteration)} · ${RSI.esc(r.agent || "?")} · ${RSI.esc(r.status || "?")} · ${r.success ? "solved" : "failed"}</span></div>
        <div class="kv-grid kv-2" id="ex-rollout-kv"></div>
        <div class="kv-grid kv-2" id="ex-rollout-gigpo"></div>
        <div id="ex-rollout-turns">${advantageHtml(r)}</div>
      </div>
      <div class="card rollout-conv-card">
        <div class="card-head"><h3>Conversation</h3><span class="hint">assistant left · user / tool right · click A_t chip to jump</span></div>
        <div class="conv">${conv}</div>
      </div>
    </div>`;
    RSI.kv(root.querySelector("#ex-rollout-kv"), {
      reward: RSI.fmt(r.total_reward, 4),
      "A_E": RSI.fmt(r.a_e, 4),
      turns: r.num_turns,
      episode: `g${r.group_index} / s${r.sample_index}`,
      "prompt variant": r.prompt_variant || "–",
      "prompt lang": r.prompt_lang || "–",
      response_length: r.response_length,
      offloaded_turns: r.offload_count,
      "A_t cap": r.offload_turn_adv_cap == null ? "–" : RSI.fmt(r.offload_turn_adv_cap, 4),
      small_model: `${r.small_prompt_tokens} in / ${r.small_output_tokens} out`,
      glm: `${r.glm_input_tokens} in / ${r.glm_output_tokens} out`,
      flags: flags(r).join(", ") || "–",
    });
    const gigpoEl = root.querySelector("#ex-rollout-gigpo");
    if (hasAdv) {
      RSI.kv(gigpoEl, {
        "A_E": RSI.fmt(r.a_e, 4),
        "w / w_r / gamma": `${RSI.fmt(g.w, 2)} / ${RSI.fmt(g.w_r, 2)} / ${RSI.fmt(g.gamma, 2)}`,
        "A_E normalization": g.ae_mode || "?",
        "reward mean / std": `${RSI.fmt(g.reward_mean, 4)} / ${RSI.fmt(g.reward_std, 4)}`,
        "episodes / groups": `${g.n_episodes != null ? g.n_episodes : "?"} / ${g.n_groups != null ? g.n_groups : "?"}`,
      });
    } else if (gigpoEl) {
      gigpoEl.innerHTML = "";
    }
    const turnsEl = root.querySelector("#ex-rollout-turns");
    bindTurnChips(root, turnsEl);
    if (chat) chat.bindStepToggles(root);
    return root;
  }


  TrajScene.publish({
    id: "example_multi_turn",
    key: "multi-turn",
    label: "多轮对话",
    atifDir: "multi-turn/atif/",
    styles: ["multi-turn/style.css"],
    adapt: adapt,
  });
  TrajScene.registerLayout("example_multi_turn", render);
})();
