// example_multimodal: user message with local image + agent reply.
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
        <div class="card-head"><h3>多模态</h3><span class="hint">text + local image in ATIF</span></div>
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
    id: "example_multimodal",
    key: "multimodal",
    label: "多模态",
    atifDir: "multimodal/atif/",
    styles: ["multimodal/style.css"],
    adapt: adapt,
  });
  TrajScene.registerLayout("example_multimodal", render);
})();
