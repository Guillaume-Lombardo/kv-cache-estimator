import type { EngineSpec, GpuSpec, ModelSpec } from "../config-schema";
import { decoderLayers } from "./model";
import { GIB, type EstimateInput, type RuntimeOverhead } from "./types";
import { embeddingParams } from "./weights";

/** Scheduler defaults of an engine on a GPU (KV format first, then memory tiers, then the engine-wide values). */
export function runtimeDefaults(engine: EngineSpec, gpu: GpuSpec, memoryGiB = gpu.memoryGiB, kvFormatId?: string): { maxNumBatchedTokens: number; maxNumSeqs: number } {
  const imposed = kvFormatId === undefined ? undefined : engine.runtime.byKvFormat[kvFormatId];
  if (imposed) return imposed;
  const tier = engine.runtime.byMemory.find((x) => memoryGiB >= x.minMemoryGiB && !x.exceptGpus.includes(gpu.id));
  return tier ?? engine.runtime;
}

/**
 * Width of the MLP intermediate activation (gate + up halves counted once), estimated from the parameters
 * per decoder layer: layer = attention (≈ 2 h²) + gated MLP (3 h I). For MoE, active parameters give
 * the routed experts actually computed per token.
 */
export function mlpWidth(m: ModelSpec): number {
  const h = m.hiddenSize;
  const active = (m.activeParamsB ?? m.paramsB) * 1e9 - embeddingParams(m) - m.extraUnquantizedParamsB * 1e9;
  const perLayer = active / decoderLayers(m);
  return Math.max(h, (perLayer - 2 * h * h) / (3 * h));
}

/**
 * First-order runtime overhead per GPU, the part of an engine's memory that is neither weights nor KV:
 * - activation peak of one step of maxNumBatchedTokens tokens: gate/up output (2 I) and activated output (I)
 *   in 16 bits, sharded by TP, plus a few hidden-size buffers, and the attention score matrix of one layer
 *   (tokens × context × heads) for KV formats without a fused kernel in the engine;
 * - sampler logits (maxNumSeqs × vocabulary × FP32), which peak separately from the forward pass;
 * - fixed runtime memory and CUDA graphs from the engine profile.
 */
export function runtimeOverhead(input: EstimateInput, tp: number): RuntimeOverhead {
  const { model: m, engine } = input;
  const defaults = runtimeDefaults(engine, input.gpu, input.memoryGiBOverride, input.kvFormat.id);
  const batchedTokens = input.maxBatchedTokens ?? defaults.maxNumBatchedTokens;
  const inBudget = engine.memory.overheadInBudget;
  const width = mlpWidth(m);
  if (input.overheadGiBOverride !== undefined) {
    const totalBytes = input.overheadGiBOverride * GIB;
    return { activationBytes: 0, samplerBytes: 0, fixedBytes: totalBytes, totalBytes, batchedTokens, mlpWidth: width, overridden: true, inBudget };
  }
  const shard = input.mode === "dp-ep" ? 1 : tp;
  const scores = engine.memory.scoreMatrixKvFormats.includes(input.kvFormat.id) ? input.contextTokens * m.attentionHeads * 2 : 0;
  const activationBytes = batchedTokens * ((6 * width + scores) / shard + 8 * m.hiddenSize);
  const samplerBytes = Math.min(defaults.maxNumSeqs, batchedTokens) * m.vocabSize * 4;
  const fixedBytes = (engine.memory.fixedOverheadGiB + engine.memory.cudaGraphGiB) * GIB;
  return {
    activationBytes,
    samplerBytes,
    fixedBytes,
    totalBytes: Math.max(activationBytes, samplerBytes) + fixedBytes,
    batchedTokens,
    mlpWidth: width,
    overridden: false,
    inBudget,
  };
}
