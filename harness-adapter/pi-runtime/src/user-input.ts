import { randomUUID } from "node:crypto";
import type { AgentTool } from "@earendil-works/pi-agent-core";
import type { TSchema } from "@earendil-works/pi-ai";
import { decodeObjectArgument, isRecord, type JsonObject } from "./protocol.js";
import type { JsonlRpcPeer } from "./rpc-peer.js";

export interface AskUserToolSpec {
  description: string;
  inputSchema: JsonObject;
}

/**
 * Tracks live ask_user waits so prompt admission can reject new turns while a
 * question is being asked, and so a cancel that races the registration never
 * leaves a fresh wait hanging.
 */
export class InputWaitRegistry {
  private readonly active = new Set<string>();
  private readonly cancelled = new Set<string>();
  private admission: { runId: string; done: Promise<void>; release: () => void } | undefined;

  reservePrompt(runId: string): void {
    if (this.hasActive()) throw inputPendingError();
    if (this.admission) throw new Error("another prompt is being admitted");
    let release!: () => void;
    const done = new Promise<void>((resolve) => { release = resolve; });
    this.admission = { runId, done, release };
  }

  releasePrompt(runId: string): void {
    if (this.admission?.runId !== runId) return;
    this.admission.release();
    this.admission = undefined;
  }

  async beginAfterAdmission(requestId: string, signal?: AbortSignal): Promise<boolean> {
    while (this.admission) {
      signal?.throwIfAborted();
      let onAbort: (() => void) | undefined;
      try {
        await Promise.race([
          this.admission.done,
          new Promise<never>((_resolve, reject) => {
            onAbort = () => reject(signal?.reason ?? new Error("request aborted"));
            signal?.addEventListener("abort", onAbort, { once: true });
          }),
        ]);
      } finally {
        if (onAbort) signal?.removeEventListener("abort", onAbort);
      }
    }
    signal?.throwIfAborted();
    return this.begin(requestId);
  }

  hasActive(): boolean {
    return this.active.size > 0;
  }

  /** Returns false when the request was already cancelled before it began. */
  begin(requestId: string): boolean {
    if (this.cancelled.has(requestId)) {
      this.cancelled.delete(requestId);
      return false;
    }
    this.active.add(requestId);
    return true;
  }

  end(requestId: string): void {
    this.active.delete(requestId);
    this.cancelled.delete(requestId);
  }

  markCancelled(requestId: string): void {
    this.cancelled.add(requestId);
  }
}

// Preserve all choice text verbatim. Never infer a label from an identifier
// or replace an explicitly supplied (even invalid) label.
function withOptionLabels(question: unknown): unknown {
  if (!isRecord(question) || !Array.isArray(question.options)) return question;
  const options = question.options.map(option => {
    if (!isRecord(option) || "label" in option ||
        typeof option.description !== "string" || !option.description.trim()) return option;
    const { description, ...fields } = option;
    return { ...fields, label: description };
  });
  return { ...question, options };
}

// An option id is local to the question. Allocate by position only when
// every id was omitted. Mixed or invalid ids still require schema validation.
function withOptionIds(question: unknown): unknown {
  if (!isRecord(question) || !Array.isArray(question.options) || !question.options.length ||
      !question.options.every(option => isRecord(option) && !("id" in option) &&
        typeof option.label === "string" && option.label.trim())) return question;
  return { ...question, options: question.options.map((option, index) => ({
    ...option, id: `option_${index + 1}`,
  })) };
}

export function createAskUserTool(
  peer: JsonlRpcPeer,
  spec: AskUserToolSpec,
  waits: InputWaitRegistry,
  isAvailable: () => boolean,
  delegated?: { role: string; origin: JsonObject },
  preparationTool?: string,
): AgentTool<TSchema, unknown> {
  return {
    name: preparationTool ?? "ask_user",
    label: preparationTool ?? "ask_user",
    description: spec.description,
    parameters: spec.inputSchema as TSchema,
    prepareArguments(args: unknown) {
      if (preparationTool) return args;
      let parsed = decodeObjectArgument(args, "presentation");
      if (isRecord(parsed) && Array.isArray(parsed.questions) && parsed.questions.length) {
        const questions = parsed.questions.map(withOptionLabels).map(withOptionIds).map(q => {
          // Let schema validation reject ambiguous or malformed questions.
          if (!isRecord(q) || "prompt" in q || typeof q.question !== "string") return q;
          const { question, ...fields } = q;
          return { ...fields, prompt: question };
        });
        parsed = { ...parsed, questions };
      }
      if (!isRecord(parsed) || !isRecord(parsed.presentation)) return parsed;
      const presentation = parsed.presentation;
      if (!Array.isArray(presentation.content)) return parsed;
      // Normalize only the unambiguous shorthand. All other blocks must
      // pass the existing discriminator, payload and host authorization checks.
      const content = presentation.content.map(item =>
        isRecord(item) && Object.keys(item).length === 1 && typeof item.text === "string"
          ? { type: "text", text: item.text }
          : item);
      return { ...parsed, presentation: { ...presentation, content } };
    },
    // The human wait must serialize with the rest of the tool batch: no other
    // tool call may run while the question is open.
    executionMode: "sequential",
    async execute(callId, params: any, signal) {
      if (!isAvailable()) {
        throw new Error("ask_user is not available in this execution context");
      }
      if (!isRecord(params)) throw new Error("arguments must be an object");
      const questions = params.questions;
      if (!preparationTool && !Array.isArray(questions)) {
        throw new Error("questions must be an array");
      }
      const requestId = `input:${randomUUID()}`;
      if (!await waits.beginAfterAdmission(requestId, signal)) {
        return answeredResult({ status: "cancelled" });
      }
      try {
        const answer = await peer.request(
          "input.request",
          {
            request_id: requestId,
            tool_call_id: callId,
            ...(preparationTool
              ? { preparation_tool: preparationTool, arguments: params as JsonObject }
              : {
                  questions: questions as JsonObject[],
                  ...(params.presentation !== undefined ? { presentation: params.presentation as JsonObject } : {}),
                  ...(delegated ? { delegated } : {}),
                  ...(!delegated && params.checkpoint !== undefined ? { checkpoint: params.checkpoint as JsonObject } : {}),
                }),
          },
          signal,
        );
        if (!isRecord(answer) || typeof answer.status !== "string") {
          throw new Error("invalid input response");
        }
        if (Array.isArray(questions) && answer.status === "answered" && Array.isArray(answer.answers)) {
          const labeledAnswers = answer.answers.map((item) => {
            if (!isRecord(item) || typeof item.option_id !== "string") return item;
            const question = questions.find((question: unknown) =>
              isRecord(question) && question.id === item.question_id);
            const option = Array.isArray(question?.options)
              ? question.options.find((option: unknown) => isRecord(option) && option.id === item.option_id)
              : undefined;
            return isRecord(option) && typeof option.label === "string"
              ? { ...item, option_label: option.label }
              : item;
          });
          return answeredResult({ ...answer, answers: labeledAnswers });
        }
        return answeredResult(answer);
      } catch (error) {
        // Aborting the peer request only rejects the local promise; the
        // Python-side wait needs an explicit cleanup nudge.
        waits.markCancelled(requestId);
        void peer.request("input.cancel", { request_id: requestId }).catch(() => {});
        throw error;
      } finally {
        waits.end(requestId);
      }
    },
  };
}

export function createDelegatedAskUserTool(peer: JsonlRpcPeer, tool: AgentTool, role: string) {
  const parameters = structuredClone(tool.parameters) as JsonObject;
  if (isRecord(parameters.properties)) delete parameters.properties.checkpoint;
  const spec = { description: tool.description, inputSchema: parameters };
  const waits = new InputWaitRegistry();
  return {
    ...tool,
    parameters: parameters as TSchema,
    async executeChild(id: string, args: unknown, signal: AbortSignal | undefined, origin: JsonObject) {
      const ask = createAskUserTool(peer, spec, waits, () => true, { role, origin });
      return ask.execute(id, args, signal);
    },
  };
}

export function inputPendingError(): Error & { code: string } {
  return Object.assign(new Error("input_pending: Answer or cancel the pending question first."), {
    code: "input_pending",
  });
}

function answeredResult(answer: JsonObject): {
  content: Array<{ type: "text"; text: string }>;
  details: JsonObject;
} {
  return {
    content: [{ type: "text", text: JSON.stringify(answer) }],
    details: { user_input: answer },
  };
}
