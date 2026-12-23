import type { ModelSpec, WeightFormat } from "../config-schema";
import { decoderLayers } from "./model";
import type { Estimate, EstimateInput } from "./types";

export function embeddingParams(m: ModelSpec): number {
  return m.vocabSize * m.hiddenSize * (m.tiedEmbeddings ? 1 : 2);
}

export function effectiveBits(m: ModelSpec, f: WeightFormat): number {
  return f.id === m.nativeWeightFormat && m.nativeBitsPerParam ? m.nativeBitsPerParam : f.bitsPerParam;
}

/** Embeddings / lm_head (and the vision encoder) stay at 16 bits when quantizing. */
export function weightBytes(m: ModelSpec, f: WeightFormat) {
  const bits = effectiveBits(m, f);
  const total = m.paramsB * 1e9;
  if (bits >= 16) return { bytes: (total * bits) / 8, quantized: total, unquantized: 0, bits };
  const keep = Math.min(total, embeddingParams(m) + m.extraUnquantizedParamsB * 1e9);
  // Native checkpoints may quantize routed experts further than the rest (DeepSeek V4: FP4 experts, FP8 elsewhere).
  const nonExpertBits = f.id === m.nativeWeightFormat && m.nativeNonExpertBitsPerParam ? m.nativeNonExpertBitsPerParam : bits;
  const experts = Math.min(total - keep, (m.expertParamsB ?? 0) * 1e9);
  return { bytes: (experts * bits + (total - keep - experts) * nonExpertBits) / 8 + keep * 2, quantized: total - keep, unquantized: keep, bits };
}

/** Place weights on the busiest rank, including any replicated tensors. */
export function placedWeights(input: EstimateInput, tp: number, pp: number): Pick<Estimate, "weights" | "layersPerStage"> {
  const { model: m, gpuCount: n, mode, weightFormat } = input;
  const w = weightBytes(m, input.memoryWeightFormat ?? weightFormat);
  /** Bytes for params parameters: selected precision when quantized, otherwise 16 bits. */
  const bytesOf = (params: number, quantized: boolean) => (params * (quantized || w.bits >= 16 ? w.bits : 16)) / 8;
  const embBytes = bytesOf(embeddingParams(m), false);
  const layers = decoderLayers(m);
  const layersPerStage = Math.ceil(layers / pp);
  let weightsPerGpu = w.bytes / n;
  let nonExpertBytes = w.bytes;
  let replicatedBytes = 0;
  let dpUnvalidated = false;
  if (mode === "dp-ep" && n > 1) {
    if (m.expertParamsB !== undefined) {
      // Shard routed experts; everything else (attention, embeddings, dense layers,
      // shared experts, router) is stored on each rank at its actual precision.
      const expertBytes = bytesOf(Math.min(m.expertParamsB * 1e9, w.quantized), true);
      nonExpertBytes = w.bytes - expertBytes;
      weightsPerGpu = nonExpertBytes + expertBytes / n;
    } else {
      dpUnvalidated = true;
      nonExpertBytes = w.bytes;
      weightsPerGpu = w.bytes;
    }
    replicatedBytes = nonExpertBytes * (n - 1);
  } else if (pp > 1) {
    // Whole layers per stage: size for the most heavily loaded rank (ceil(L / pp) layers),
    // plus its input or output embeddings (copied at both ends when tied).
    const embSide = m.tiedEmbeddings ? embBytes : embBytes / 2;
    // Input lookup tables (Qwen4 n-grams, LongCat over-encoding) stay whole on the first stage.
    const ngramBytes = bytesOf((m.ngramParamsB ?? 0) * 1e9, !m.ngramUnquantized);
    const body = w.bytes - embBytes - ngramBytes;
    weightsPerGpu = ((body * layersPerStage) / layers + embSide + ngramBytes) / tp;
    if (m.tiedEmbeddings) replicatedBytes = embBytes;
  }
  const weights = {
    bitsPerParam: w.bits,
    totalBytes: w.bytes,
    perGpuBytes: weightsPerGpu,
    quantizedParams: w.quantized,
    unquantizedParams: w.unquantized,
    nonExpertBytes,
    replicatedBytes,
    dpUnvalidated,
  };
  return { weights, layersPerStage };
}
