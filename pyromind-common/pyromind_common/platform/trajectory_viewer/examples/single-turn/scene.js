// example_single_turn: one user → one agent turn (chat layout).
(function () {
  function adapt(payload, opts) {
    const atif = TrajAtif.coerce(payload);
    const episode = TrajAdapters.atif(atif, opts);
    episode.extensions = Object.assign({}, episode.extensions || {}, {
      atif: atif,
      eval: (atif.extra && atif.extra.eval) || null,
    });
    return episode;
  }

  function render(doc, root, ctx) {
    root.innerHTML = `<div class="ex-chat-wrap">
      <div class="card">
        <div class="card-head"><h3>单轮对话</h3><span class="hint">one user · one agent turn</span></div>
        <div class="conv" id="ex-chat-body"></div>
      </div>
    </div>`;
    const body = root.querySelector("#ex-chat-body");
    if (window.TrajChat) {
      body.innerHTML = TrajChat.messagesHtml(doc.messages || [], { assets: (ctx && ctx.assets) || {} });
      TrajChat.bindStepToggles(root);
    }
    return root;
  }

  TrajScene.publish({
    id: "example_single_turn",
    key: "single-turn",
    label: "单轮对话",
    atifDir: "single-turn/atif/",
    styles: ["single-turn/style.css"],
    adapt: adapt,
  });
  TrajScene.registerLayout("example_single_turn", render);
})();
