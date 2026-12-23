import comparisons from "../../benchmarks/vllm.json";
import { engineSupport, estimate, GIB, kvSupport, weightSupport, type Estimate, type EstimateInput, type Issue } from "./calc";
import type { AppConfig } from "./config-schema";
import { tr } from "./i18n";
import { estimatePerf, type PerfEstimate } from "./perf";
import type { Scenario } from "./scenario";

/** Two independent sensitivity checks on the selected instance. Never fed back into sizing. */
function sensitivity(input: EstimateInput, est: Estimate, perf: PerfEstimate, settings: AppConfig["performance"]) {
  const ov = est.memory.overhead;
  const overlap = ov.overridden ? null : estimate({
    ...input, overheadGiBOverride: (ov.fixedBytes + ov.activationBytes + ov.samplerBytes) / GIB,
  });
  const memory = (e: Estimate) => {
    const fitsReserve = ov.inBudget || e.memory.overhead.totalBytes <= e.memory.reservePerGpuBytes;
    return {
      overheadGiBPerGpu: e.memory.overhead.totalBytes / GIB,
      kvBudgetGiBPerGpu: e.memory.freeForKvPerGpuBytes / GIB,
      activeSessions: fitsReserve ? e.activeSessions : null,
      fitsReserve,
      fitsOneRequest: fitsReserve && e.fitsOneRequest,
    };
  };
  const peak = estimatePerf(input, est, { ...settings, memoryEfficiency: 1, computeEfficiency: 1 });
  const speed = (p: PerfEstimate) => ({
    decodeTokPerSecSingle: p.single.tokPerSecPerSession,
    decodeTokPerSecFullLoad: p.full?.tokPerSecTotal ?? null,
    prefillSeconds: p.prefillSeconds,
    singleBound: p.single.bound,
    fullLoadBound: p.full?.bound ?? null,
  });
  return {
    memory: { configured: memory(est), simultaneousPeaks: overlap && memory(overlap) },
    performance: { configured: speed(perf), peakComputeAndBandwidth: speed(peak), fullLoadBatch: est.activeSessions },
  };
}

export function estimateConfidence(cfg: AppConfig, s: Scenario, input: EstimateInput, est: Estimate, perf: PerfEstimate, issues: Issue[]) {
  const { model, gpu, engine, weightFormat, kvFormat } = input;
  const t = tr(input.lang ?? "fr");
  const imported = !cfg.models.some((m) => m.id === model.id);
  const checkpoint = model.checkpoints[s.wf] ?? (s.wf === model.nativeWeightFormat ? model.source : undefined);
  const blocked = issues.some((i) => i.severity === "error");
  const reasons = issues.filter((i) => i.severity !== "info" || i.code === "model-architecture-confidence").map((i) => i.title);
  if (imported || model.importProvenance) reasons.push(t("Architecture importée à contrôler", "Check the imported architecture"));
  if (!model.revision) reasons.push(t("Révision de l’architecture inconnue", "Unknown architecture revision"));
  if (!checkpoint) reasons.push(t("Checkpoint non référencé pour ce format", "No checkpoint listed for this format"));
  if (perf.assumptions.unknownRouting) reasons.push(t("Routage des experts approximatif", "Approximate expert routing"));
  if (perf.assumptions.fallbackMlaDimensions) reasons.push(t("Dimensions MLA estimées", "Assumed MLA dimensions"));
  if (perf.assumptions.uncappedIndex) reasons.push(t("Sélection inconnue, attention dense supposée", "Unknown selection, dense attention assumed"));
  const status = blocked ? "invalid" : reasons.length ? "conditional" : "theoretical";
  const loaded = input.memoryWeightFormat ?? weightFormat;
  return {
    scope: "reference-instance",
    contextTokens: input.contextTokens, gpuCount: input.gpuCount,
    status,
    reasons,
    provenance: {
      model: {
        origin: imported ? "local-import" : "catalogue",
        source: model.source ?? null, revision: model.revision ?? null, checkpoint: checkpoint ?? null,
        architectureConfidence: model.confidence, paramsB: model.paramsB, activeParamsB: model.activeParamsB ?? null,
        importProvenance: model.importProvenance ?? null,
      },
      engine: { id: engine.id, confidence: engine.confidence, version: engine.version ?? null, sources: engine.sources },
      gpu: { id: gpu.id, catalogueMemoryGiB: gpu.memoryGiB, bandwidthTBs: gpu.bandwidthTBs, tflops: gpu.tflops },
      overrides: {
        memoryGiB: s.memGiB ?? null, overheadGiB: s.overheadGiB ?? null, batchedTokens: s.batchedTokens ?? null,
        priceUsdPerHour: s.priceUsd ?? null, offloadGiB: s.offloadGiB || null,
        reservePct: s.reservePct === (cfg.defaults.reservePct ?? 10) ? null : s.reservePct,
      },
    },
    assumptions: {
      weightFile: weightFormat.id, residentWeights: loaded.id, kvFormat: kvFormat.id,
      engineFileSupport: engineSupport(engine.weightFormats, s.wf, engine.vendorFormats[gpu.vendor]?.weightFormats).level,
      weightCompute: perf.weightLabel, expertCompute: perf.prefill.experts > 0 ? perf.computeLabel : null,
      gpuResidentSupport: gpu.weightFormats[loaded.id]?.level ?? "unsupported",
      weightSupport: weightSupport(gpu, engine, s.wf, input.lang).level,
      kvSupport: kvSupport(gpu, engine, kvFormat.id, input.lang).level,
      capacityBound: blocked ? null : est.sessions < est.schedulerLimit ? "kv" : est.schedulerLimit < est.sessions ? "scheduler" : "both",
      performance: cfg.performance,
    },
    sensitivity: blocked ? null : sensitivity(input, est, perf, cfg.performance),
    evidence: { calibrated: false, failedStartupsBeforeGraphs: comparisons },
  };
}

export type Confidence = ReturnType<typeof estimateConfidence>;
