import { decoderLayers, isMoE, weightBytes, weightSupport, type Estimate, type EstimateInput } from "./calc";
import type { GpuSpec, PerformanceSettings, WeightFormat } from "./config-schema";

/** Critical path in seconds. Operations run in series, with a separate roofline for each. */
export interface OperationTimes {
  attention: number;
  weights: number;
  experts: number;
  communication: number;
}

export interface DecodePoint {
  batch: number;
  stepMs: number;
  tokPerSecPerSession: number;
  tokPerSecTotal: number;
  bound: "memory" | "compute" | "communication";
  seconds: OperationTimes;
}

export interface PerfEstimate {
  single: DecodePoint;
  full: DecodePoint | null;
  /** Idle latency and amortized service demand with balanced, simultaneous prompts. */
  prefillSeconds: number;
  prefillServiceSeconds: number;
  prefill: OperationTimes;
  computeLabel: string;
  weightLabel: string;
  attentionLabel: string;
  attentionGpus: number;
  assumptions: {
    fallbackMlaDimensions: boolean;
    unknownRouting: boolean;
    uncappedIndex: boolean;
    sparseTopK: number[];
  };
  at: (batch: number, prefillUtil?: number) => DecodePoint;
}

/** Tensor-core throughput for the weight format (emulated FP4 uses BF16). */
export function computeTflops(gpu: GpuSpec, wf: WeightFormat, emulated: boolean): { tflops: number; label: string } {
  const t = gpu.tflops;
  if (!emulated && wf.compute === "fp4" && t.fp4) return { tflops: t.fp4, label: "FP4" };
  if (!emulated && (wf.compute === "fp4" || wf.compute === "fp8") && t.fp8) return { tflops: t.fp8, label: "FP8" };
  return { tflops: t.bf16, label: gpu.id === "v100" ? "FP16" : "BF16" };
}

/** Integrate min(position, limit) over a causal prompt. */
function pairs(ctx: number, limit = ctx) {
  const visible = Math.min(ctx, limit);
  return visible * (ctx - visible / 2);
}

/** FLOPs across all heads. Index owners scan candidates even when the main attention is sparse. */
function attentionFlops({ model: m, engine }: EstimateInput, ctx: number, prefill: boolean) {
  let total = 0;
  const visits = (limit = ctx) => prefill ? pairs(ctx, limit) : Math.min(ctx, limit);
  for (const g of m.layers) {
    if (g.kind === "linear") {
      total += 4 * g.count * g.ssmElements * (prefill ? ctx : 1);
      continue;
    }
    const scale = 2 * g.count * m.attentionHeads;
    if (g.kind === "compressed") {
      const ratio = g.compressRatio ?? g.sharedRatio;
      const entries = ratio ? (prefill ? visits((g.topK ?? ctx) * ratio) / ratio : Math.min(Math.ceil(ctx / ratio), g.topK ?? ctx)) : 0;
      total += scale * 2 * g.headDim * (visits(g.window) + entries);
      if (ratio) total += 2 * g.count * (g.indexScoreDim ?? 0) * visits() / ratio;
    } else if (g.kind === "mla") {
      // Unabsorbed prefill, absorbed decode. Legacy catalogues omit the two expanded dimensions.
      const dim = prefill ? (g.qkNopeHeadDim ?? 128) + (g.vHeadDim ?? 128) : 2 * g.kvLoraRank;
      total += scale * (dim + g.ropeHeadDim) * visits(g.topK);
      total += 2 * g.count * (g.indexScoreDim ?? 0) * visits();
    } else {
      const limit = g.kind === "full" ? g.topK : engine.features.slidingWindowAttention === true ? g.window : ctx;
      total += scale * (g.headDim + (g.headDimV ?? g.headDim)) * visits(limit);
      if (g.kind === "full") total += 2 * g.count * (g.indexScoreDim ?? 0) * visits();
    }
  }
  return total;
}

export function prefillFlops(input: EstimateInput, ctx = input.contextTokens): number {
  return 2 * (input.model.activeParamsB ?? input.model.paramsB) * 1e9 * ctx + attentionFlops(input, ctx, true);
}

/** One TP rank across the whole pipeline. Cache sharing saves storage, not attention reads. */
function kvTraffic({ model, engine, contextTokens: ctx, kvFormat }: EstimateInput, est: Estimate) {
  const b = kvFormat.bytesPerElement;
  let reads = 0, writes = 0;
  model.layers.forEach((g, i) => {
    const group = est.kv.groups[i];
    const resident = group.bytes * group.replication / est.tp;
    writes += resident;
    let bytes = resident / g.count;
    if (g.kind === "mla") {
      bytes = (g.kvLoraRank + g.ropeHeadDim) * b * Math.min(ctx, g.topK ?? ctx) + ctx * (g.extraBytesPerToken ?? 0);
    } else if (g.kind === "compressed") {
      const ratio = g.compressRatio ?? g.sharedRatio;
      const entries = ratio ? Math.ceil(ctx / ratio) : 0;
      const source = g.sharedRatio && g.indexScoreDim
        ? model.layers.find((s) => s.kind === "compressed" && s.compressRatio === ratio && s.extraBytesPerEntry)
        : g;
      const indexBytes = source?.kind === "compressed" ? source.extraBytesPerEntry ?? 0 : 0;
      bytes = (Math.min(ctx, g.window) + Math.min(entries, g.topK ?? entries)) * g.headDim * b + entries * indexBytes;
    } else if (g.kind === "sliding" && engine.features.slidingWindowAttention === true) {
      bytes = Math.ceil(g.kvHeads / est.tp) * (g.headDim + (g.headDimV ?? g.headDim)) * b * Math.min(ctx, g.window);
    } else if (g.kind === "full" && (g.topK || g.kvShared)) {
      const source = g.kvShared ? model.layers.find((s) => s.kind === "full" && s.fixedKv) : g;
      const packed = source?.kind === "full" ? source.fixedKv : undefined;
      const head = packed?.bytesPerHead ?? (g.headDim + (g.headDimV ?? g.headDim)) * b;
      const index = (g.kvShared ? 0 : packed?.replicatedBytesPerToken) ?? (g.indexHeadDim ?? 0) * b + (g.extraBytesPerToken ?? 0);
      bytes = Math.ceil(g.kvHeads / est.tp) * head * Math.min(ctx, g.topK ?? ctx) + ctx * index;
    }
    reads += bytes * g.count;
  });
  return { reads, writes };
}

/** Contiguous ranks. NVL72 can span nodes, while an NVL pair covers only part of one. */
function link(gpu: GpuSpec, perf: PerformanceSettings, first: number, last: number) {
  const within = (size: number) => Math.floor(first / size) === Math.floor(last / size);
  const fabric = gpu.interconnect.nvlink && within(gpu.nvlinkDomain);
  const kind = fabric ? "nvlink" : within(gpu.maxGpusPerNode) ? "pcie" : "network";
  const bandwidth = kind === "network" ? perf.networkGBsPerGpu
    : kind === "pcie" && gpu.interconnect.nvlink ? gpu.hostLinkGBs : gpu.interconnect.bandwidthGBs;
  return { latency: perf.collectiveLatencyUs[kind] / 1e6, secondsPerByte: 1 / (bandwidth * 1e9) };
}

/** Precompute startup and per-token time for TP reductions, EP dispatch/combine and PP handoffs. */
function communication(input: EstimateInput, { tp, pp }: Estimate, perf: PerformanceSettings) {
  const { model: m, gpu, gpuCount: n, mode } = input;
  let startup = 0, perToken = 0;
  const add = (first: number, last: number, calls: number, vectors: number) => {
    const l = link(gpu, perf, first, last);
    startup += calls * l.latency;
    perToken += calls * vectors * m.hiddenSize * 2 * l.secondsPerByte;
  };
  if (mode === "dp-ep" && n > 1) {
    // Uniform destinations. The last rank can be in a partially populated domain.
    // Charge one collective startup and serialize the payload shares on their actual links.
    const calls = 2 * (m.routing?.layers ?? decoderLayers(m));
    startup = calls * link(gpu, perf, 0, n - 1).latency;
    const bytesPerPeer = calls * (m.routing?.topK ?? 1) * m.hiddenSize * 2 / n;
    for (let peer = 0; peer < n - 1; peer++) {
      perToken += bytesPerPeer * link(gpu, perf, peer, n - 1).secondsPerByte;
    }
  } else {
    for (let stage = 0; stage < pp; stage++) {
      const start = stage * tp;
      if (tp > 1) add(start, start + tp - 1, 2 * decoderLayers(m) / pp, 2 * (tp - 1) / tp);
      if (stage > 0) add(start - tp, start, 1, 1);
    }
  }
  return (tokens: number, chunks = 1) => startup * chunks + tokens * perToken;
}

const elapsed = (t: OperationTimes) => t.weights + t.experts + t.attention + t.communication;

export function estimatePerf(input: EstimateInput, est: Estimate, perf: PerformanceSettings): PerfEstimate {
  const { model: m, gpu, engine, gpuCount: n, weightFormat, mode, contextTokens: ctx } = input;
  const { tp, pp } = est;
  const dp = mode === "dp-ep" ? n : 1;
  const wf = input.memoryWeightFormat ?? weightFormat;
  const limited = weightSupport(gpu, engine, weightFormat.id).level === "limited";
  const expert = computeTflops(gpu, wf, limited);
  const bits = wf.id === m.nativeWeightFormat && m.nativeNonExpertBitsPerParam;
  const sharedFormat = bits && bits >= 16 ? "bf16" : "fp8";
  const shared = bits ? computeTflops(gpu, { ...wf, compute: sharedFormat },
    weightSupport(gpu, engine, sharedFormat).level !== "native") : expert;
  const attention = computeTflops(gpu, wf, true);
  const rate = (op: typeof expert) => op.tflops * 1e12 * perf.computeEfficiency;
  const bandwidth = gpu.bandwidthTBs * 1e12 * perf.memoryEfficiency;
  const comm = communication(input, est, perf);
  const kv = kvTraffic(input, est);
  const active = m.activeParamsB ?? m.paramsB;
  const routed = isMoE(m) ? Math.min(m.expertParamsB ?? m.paramsB, m.paramsB) : 0;
  const lookup = (m.ngramParamsB ?? 0) + (m.lookupParamsB ?? 0);
  const residual = active - (m.paramsB - routed - lookup);
  const fraction = m.routing ? m.routing.topK / m.routing.experts
    : routed && residual > 0 ? Math.min(1, residual / routed) : active / m.paramsB;
  const activeExperts = Math.min(active, routed * fraction);
  const w = weightBytes(m, wf);
  const expertBytes = Math.min(w.quantized, routed * 1e9) * w.bits / 8;
  // Lookup tables stay resident, but a token only reads a few n-gram rows.
  const tableBits = bits || w.bits;
  const tableBytes = ((m.lookupParamsB ?? 0) * tableBits + (m.ngramParamsB ?? 0) * (m.ngramUnquantized ? 16 : tableBits)) * 1e9 / 8;
  const sharedBytes = Math.max(0, w.bytes - expertBytes - tableBytes);
  // Independent uniform routing. At least one selected expert lands on the busiest EP rank.
  const accessed = (tokens: number) => {
    const touched = 1 - (1 - fraction) ** tokens;
    const floor = m.routing ? 1 / m.routing.experts : 0;
    return expertBytes * Math.max(floor, touched / dp) / tp;
  };
  const expertTokens = (tokens: number) => m.routing
    ? Math.ceil(tokens * m.routing.topK / dp) / m.routing.topK : tokens / dp;
  const sharedFlops = 2 * (active - activeExperts) * 1e9 / tp;
  const expertFlops = 2 * activeExperts * 1e9 / tp;
  const attnStep = attentionFlops(input, ctx, false) / tp;
  const attnPrompt = attentionFlops(input, ctx, true) / tp;
  const chunks = Math.ceil(ctx / est.memory.overhead.batchedTokens);
  const prompt = (parallel: number): OperationTimes => ({
    weights: Math.max(ctx * sharedFlops / rate(shared), chunks * sharedBytes / tp / bandwidth),
    experts: Math.max(expertTokens(ctx * parallel) * expertFlops / rate(expert), chunks * accessed(ctx * parallel / chunks) / bandwidth),
    attention: Math.max(attnPrompt / rate(attention), kv.writes / bandwidth),
    communication: comm(ctx, chunks),
  });
  const prefill = prompt(1);
  const point = (batch: number, prefillUtil = 0): DecodePoint => {
    const micro = Math.ceil(batch / pp);
    const local = Math.ceil(micro / dp);
    const slow = 1 / Math.max(1e-6, 1 - prefillUtil);
    let memory = 0, compute = 0;
    const roof = (bytes: number, flops: number, op: typeof expert) => {
      const mem = bytes / bandwidth, math = flops / rate(op) * slow;
      if (mem >= math) memory += mem;
      else compute += math;
      return Math.max(mem, math);
    };
    const seconds = {
      weights: roof(sharedBytes / tp, local * sharedFlops, shared),
      experts: roof(accessed(micro), expertTokens(micro) * expertFlops, expert),
      attention: roof(local * kv.reads, local * attnStep, attention),
      communication: comm(local),
    };
    const step = elapsed(seconds);
    return {
      batch, stepMs: step * 1000, tokPerSecPerSession: 1 / step, tokPerSecTotal: batch / step, seconds,
      bound: seconds.communication > Math.max(memory, compute) ? "communication" : memory >= compute ? "memory" : "compute",
    };
  };
  return {
    single: point(1), full: est.activeSessions >= 1 ? point(est.activeSessions) : null,
    prefill, prefillSeconds: elapsed(prefill), prefillServiceSeconds: elapsed(dp > 1 ? prompt(dp) : prefill) / (dp * pp),
    attentionLabel: attention.label, attentionGpus: tp, computeLabel: expert.label, weightLabel: shared.label,
    assumptions: {
      fallbackMlaDimensions: m.layers.some((g) => g.kind === "mla" && (g.qkNopeHeadDim === undefined || !g.vHeadDim)),
      unknownRouting: isMoE(m) && !m.routing,
      uncappedIndex: m.layers.some((g) => g.kind === "mla" && !!g.extraBytesPerToken && !g.topK),
      sparseTopK: [...new Set(m.layers.flatMap((g) => "topK" in g && g.topK ? [g.topK] : []))],
    },
    at: point,
  };
}
