import type { Message } from "@earendil-works/pi-ai";
import { isRecord, type JsonObject } from "./protocol.js";
import type { JsonlRpcPeer } from "./rpc-peer.js";
import { stageModel } from "./stage-analysis.js";

export async function evaluateCheckpoint(request: JsonObject, peer: JsonlRpcPeer): Promise<JsonObject> {
  const evidence = request.evidence;
  const submit = async (params: JsonObject): Promise<JsonObject> => {
    const result = await peer.request("submit_checkpoint", params);
    if (!isRecord(result)) throw new Error("Invalid platform receipt");
    return result;
  };
  if (isRecord(evidence) && evidence.script_exists === true) return await submit({});

  const { modelRuntime, model, instruction } = await stageModel(request);
  const messages: Message[] = [
    { role: "user", content: JSON.stringify(evidence), timestamp: Date.now() },
  ];
  let validationFailure: JsonObject | undefined;
  const rejected = new Set<string>();
  while (true) {
    const stream = modelRuntime.streamSimple(model, { systemPrompt: instruction, messages });
    const answer = await stream.result();
    if (answer.stopReason === "length") {
      return { phase: "waiting_submission", reason: "Eval scorer exceeded its response budget" };
    }
    if (answer.stopReason === "error" || answer.stopReason === "aborted") {
      const idle = answer.errorMessage?.includes("Model stream idle timeout");
      return { phase: "waiting_submission", reason: idle
        ? "Eval scorer timed out waiting for model output"
        : "Eval scorer generation was interrupted" };
    }
    const text = answer.content.filter(item => item.type === "text").map(item => item.text).join("").trim();
    if (validationFailure && text === "STOP") {
      return { phase: "failed", reason: "script_validation_failed", error: validationFailure.error };
    }
    const fence = text.match(/^```(?:python|py)?\s*\n([\s\S]*?)\n```$/i);
    const script = fence?.[1] ?? text;
    const receipt = await submit({ script_content: script });
    if (receipt.phase !== "script_validation_failed") return receipt;
    const signature = JSON.stringify([script, receipt.error]);
    if (rejected.has(signature)) {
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
