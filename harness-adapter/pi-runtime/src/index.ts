import { PiAgentRuntime } from "./agent-runtime.js";
import { evaluateCheckpoint } from "./checkpoint-evaluation.js";
import { deliverPresentation, deliverStage } from "./stage-delivery.js";
import { analyzeStage, StageAnalysisStreamError } from "./stage-analysis.js";
import { JsonlRpcPeer } from "./rpc-peer.js";
import { exportStageReport, startStageObservation, type StageObservation, type StageOutcome } from "./observability/stage-observation.js";
import type { JsonObject } from "./protocol.js";

const peer = new JsonlRpcPeer(process.stdin, process.stdout);
const runtime = new PiAgentRuntime(peer);
let stageStarted = false;
let observation: StageObservation | undefined;
peer.listen(async (method, params) => {
  if (stageStarted) {
    if (method === "stage.observation.drain" && observation) {
      return await observation.drainExport();
    }
    if (method === "close") {
      await observation?.finish("cancelled");
      return {};
    }
    throw new Error("Stage analysis runner accepts only one request");
  }
  if (method === "start" && params.mode === "checkpoint_evaluation") {
    stageStarted = true;
    return await evaluateCheckpoint(params, peer);
  }
  if (method === "start" && params.mode === "checkpoint_report_validation") {
    stageStarted = true;
    return await peer.request("validate_report", {});
  }
  if (method === "start" && params.mode === "stage_report_observations") {
    stageStarted = true;
    return { flushed: await exportStageReport(params) };
  }
  if (method === "start" && params.mode === "stage_presentation") {
    stageStarted = true;
    const result = await deliverPresentation(params, peer);
    return { accepted: result.accepted, ...(result.errorCode ? { errorCode: result.errorCode } : {}) };
  }
  if (method === "start" && (params.mode === "stage_analysis" || params.mode === "stage_delivery")) {
    stageStarted = true;
    observation = await startStageObservation(params.mode, params, peer);
    let status: StageOutcome = "error";
    let errorCode: string | undefined;
    let result: JsonObject | undefined;
    try {
      if (params.mode === "stage_delivery") {
        const delivery = await deliverStage(params, peer, observation);
        status = delivery.outcome;
        errorCode = delivery.errorCode;
        result = { accepted: delivery.accepted, outcome: delivery.outcome };
        if (delivery.errorCode) result.errorCode = delivery.errorCode;
      } else {
        result = await analyzeStage(params, observation);
        status = "completed";
      }
      return result;
    } catch (error) {
      if (error instanceof StageAnalysisStreamError) {
        errorCode = String(error.failure.reason);
        result = { stage_analysis_failure: error.failure };
        return result;
      }
      errorCode = params.mode === "stage_analysis" ? "analysis_error" : "runner_error";
      result = { error: error instanceof Error ? error.message : "Stage runner failed" };
      if (params.role === "checkpoint_summary") {
        const safeReason = error instanceof SyntaxError ? "invalid JSON" : [
          "Stage analysis model deadline expired",
          "Stage analysis provider failed",
          "Stage analysis exhausted its response budget",
          "Invalid stage analysis response",
          "Invalid checkpoint selection",
          "Invalid approved checkpoint ranking",
        ].find(reason => reason === result?.error) ?? "runner failed";
        console.error(`[checkpoint-summary] ${safeReason}`);
      }
      throw error;
    } finally {
      await observation?.finish(status, result, errorCode);
    }
  }
  return runtime.handle(method, params);
}).catch((error: unknown) => {
  process.stderr.write(`${error instanceof Error ? error.message : "Pi runner failed"}\n`);
  process.exitCode = 1;
});
