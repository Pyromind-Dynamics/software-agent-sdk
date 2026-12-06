// EpisodeDocument shape (JSDoc). Authoritative viewer document — built in-browser.
(function () {
  const SCHEMA_VERSION = "1";

  /**
   * @typedef {object} EpisodeDocument
   * @property {string} [id]
   * @property {string} [schema_version]
   * @property {string} [layout]
   * @property {string[]} [adapters_used]
   * @property {object} [meta]
   * @property {object[]} [messages]
   * @property {object[]} [assets]
   * @property {object[]} [slots]
   * @property {object[]} [events]
   * @property {object[]} [annotations]
   * @property {object[]} [phases]
   * @property {object} [extensions]
   */

  /** Flatten meta keys onto the document for caption back-compat. */
  function toApi(doc) {
    const data = Object.assign({}, doc || {});
    const meta = data.meta || {};
    [
      "n_assistant_turns", "has_system", "n_segments", "n_messages", "live",
      "idle_sec", "updated_at", "exit_status", "model_stats", "instance_id",
      "run", "sid", "task", "rollout_id", "label", "agent", "prompt_variant",
      "prompt_lang", "problem_statement", "note", "problems", "mini_version",
      "group_index", "sample_index", "forks", "iteration", "row",
      "total_reward", "a_e", "turn_adv", "turn_as", "turn_resid", "gigpo",
      "turn_rewards", "turn_labels", "turn_protocol",
      "offload_count", "offload_outside_think_count", "offload_turn_adv_cap",
      "small_prompt_tokens", "small_output_tokens",
      "glm_input_tokens", "glm_output_tokens", "glm_error_count",
      "timeout", "truncated", "empty_patch", "success",
      "response_length", "num_turns", "status", "protocol",
    ].forEach((key) => {
      if (key in meta) data[key] = meta[key];
    });
    return data;
  }

  function emptyEpisode(overrides) {
    return Object.assign({
      id: "",
      schema_version: SCHEMA_VERSION,
      layout: "chat",
      adapters_used: [],
      meta: {},
      messages: [],
      assets: [],
      slots: [],
      events: [],
      annotations: [],
      phases: [],
      extensions: {},
    }, overrides || {});
  }

  window.TrajSchema = { SCHEMA_VERSION, toApi, emptyEpisode };
})();
