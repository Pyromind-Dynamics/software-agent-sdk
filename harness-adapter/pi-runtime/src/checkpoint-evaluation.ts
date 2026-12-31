import type { Message } from "@earendil-works/pi-ai";
import { isRecord, type JsonObject } from "./protocol.js";
import type { JsonlRpcPeer } from "./rpc-peer.js";
import { stageModel } from "./stage-analysis.js";

// One literal replacement on the first CPU repair. Revalidate the entire
// reconstructed adapter through the same host path as a full generation.
const startEdit = "<<<<<<< SEARCH";
const separateEdit = "=======";
const endEdit = ">>>>>>> REPLACE";
const editInstructions = `
For a localized error on this first repair, prefer a single edit instead of repeating
the full adapter. Copy the shortest UNIQUE old block exactly, including indentation.
Use the following delimiters on their own lines without Markdown:
${startEdit}
old complete lines
${separateEdit}
new complete lines
${endEdit}
The replacement may be empty. For changes in multiple locations return the full
corrected Python adapter. Preserve all approved scoring and validation rules.`;

export function applyScoringEdit(previous: string, text: string): string | undefined {
  const lines = text.split("\n");
  const divider = lines.indexOf(separateEdit);
  if (lines[0] !== startEdit || lines.at(-1) !== endEdit ||
      divider < 2 || divider !== lines.lastIndexOf(separateEdit) ||
      lines.lastIndexOf(startEdit) !== 0 || lines.indexOf(endEdit) !== lines.length - 1) return;
  const before = lines.slice(1, divider).join("\n");
  const after = lines.slice(divider + 1, -1);
  if (!before.trim()) return;
  // Pad both sides to match whole lines, even at the first/last line.
  const source = "\n" + previous + "\n";
  const match = "\n" + before + "\n";
  const pos = source.indexOf(match);
  if (pos < 0 || pos !== source.lastIndexOf(match)) return;
  const updated = source.slice(0, pos + 1) + (after.length ? after.join("\n") + "\n" : "")
    + source.slice(pos + match.length);
  const result = updated.slice(1, -1);
  return result.trim() && result !== previous ? result : undefined;
}

// Only fixed labels cross the RPC boundary. Provider errors may contain
// request bodies and credentials. Busy providers must keep their backoff.
export function scoringStreamIssue(stop: "error" | "aborted", message = ""): string {
  if (/^Model stream idle timeout: no generation progress for [0-9]+ms$/.test(message)) return "model_idle";
  if (stop === "aborted") return "model_aborted";
  if (/\b(?:401|403|429|retry-after)\b|too many requests|rate.?limit|overload|unauthorized|forbidden/i.test(message)) {
    return "model_rejected";
  }
  if (/\b(?:ECONNRESET|ETIMEDOUT|EPIPE|UND_ERR_SOCKET)\b|connection (?:reset|closed)|premature close|stream ended unexpectedly/i.test(message)) {
    return "model_disconnected";
  }
  return "model_interrupted";
}

export async function evaluateCheckpoint(request: JsonObject, peer: JsonlRpcPeer): Promise<JsonObject> {
  const evidence = request.evidence;
  const submit = async (params: JsonObject): Promise<JsonObject> => {
    const result = await peer.request("submit_checkpoint", params);
    if (!isRecord(result)) throw new Error("Invalid platform receipt");
    return result;
  };
  if (isRecord(evidence) && evidence.script_exists === true) return await submit({});

  const preflight = isRecord(evidence) && evidence.preflight === true;
  const { modelRuntime, model, instruction } = await stageModel(
    preflight ? { ...request, role: "checkpoint_preflight" } : request,
  );
  // The host caps the rejected source at 128k. Never patch a partial source.
  const editable = preflight && evidence.repair_round === 1 &&
    typeof evidence.previous_script === "string" && evidence.previous_script.length < 128000
    ? evidence.previous_script : undefined;
  const systemPrompt = editable ? instruction + editInstructions : instruction;
  const messages: Message[] = [
    { role: "user", content: JSON.stringify(evidence), timestamp: Date.now() },
  ];
  let validationFailure: JsonObject | undefined;
  const rejected = new Set<string>();
  while (true) {
    const stream = modelRuntime.streamSimple(model, { systemPrompt, messages });
    const answer = await stream.result();
    if (answer.stopReason === "length") {
      // A truncated adapter cannot be validated. Waiting on the workspace
      // would retry the same request without a repair hint or a limit.
      if (preflight) return { phase: "failed", reason: "script_validation_failed",
        error: "Adapter truncated at the response limit. Return a shorter complete load_references and score_predictions without examples or commentary." };
      return { phase: "waiting_submission", reason: "Eval scorer exceeded its response budget" };
    }
    if (answer.stopReason === "error" || answer.stopReason === "aborted") {
      const issue = scoringStreamIssue(answer.stopReason, answer.errorMessage);
      return { phase: "waiting_submission", ...(preflight ? { generation_issue: issue } : {}),
        reason: issue === "model_idle"
        ? "Eval scorer timed out waiting for model output"
        : "Eval scorer generation was interrupted" };
    }
    const text = answer.content.filter(item => item.type === "text").map(item => item.text).join("").trim();
    if (preflight && text === "STOP") {
      return { phase: "failed", reason: "script_validation_failed",
        generation_issue: "model_stopped", error: "No complete adapter returned. Scorer generation stopped (STOP)." };
    }
    if (validationFailure && text === "STOP") {
      return { phase: "failed", reason: "script_validation_failed", error: validationFailure.error };
    }
    const fence = text.match(/^```(?:python|py)?\s*\n([\s\S]*?)\n```$/i);
    let script = fence?.[1] ?? text;
    const edit = preflight && script.startsWith("<<<<<<<");
    if (edit) {
      const fixed = editable && applyScoringEdit(editable, script);
      if (!fixed) return { phase: "failed", reason: "script_validation_failed", repair_mode: "edit_rejected",
        error: "No unique complete edit. Return a full corrected Python adapter for the original prior_validation_errors." };
      script = fixed;
    }
    const receipt = await submit({ script_content: script });
    if (preflight && evidence.repair_round) return { ...receipt, repair_mode: edit ? "edit" : "full" };
    // CPU preflight owns its repair budget in the durable host coordinator.
    // Return the first rejection immediately, even before any checkpoint exists.
    if (preflight || receipt.phase !== "script_validation_failed") return receipt;
    const signature = typeof receipt.failure_fingerprint === "string"
      ? receipt.failure_fingerprint : JSON.stringify([script.trim(), receipt.error]);
    if (rejected.has(signature) || rejected.size >= 3 || receipt.repeated_failure === true) {
      return { phase: "failed", reason: "script_validation_failed", error: receipt.error };
    }
    rejected.add(signature);
    validationFailure = receipt;
    messages.push(answer, {
      role: "user",
      content: "Decide if you can fix this validation error. Return the complete corrected Python script, " +
        "or exactly STOP if you cannot make progress. Validation error: " + String(receipt.error),
      timestamp: Date.now(),
    });
  }
}
