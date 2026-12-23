import type { EngineSpec, GpuSpec, KvFormat, LayerGroup, ModelSpec, WeightFormat } from "../config-schema";
import type { Lang } from "../i18n";

export const GIB = 1024 ** 3;

/** tp-pp: TP within a stage, PP across stages (tp = n: pure TP; tp = 1: pure PP). dp-ep: DP-attention + expert parallelism. */
export type ParallelMode = "tp-pp" | "dp-ep";

export interface EstimateInput {
  model: ModelSpec;
  gpu: GpuSpec;
  engine: EngineSpec;
  gpuCount: number;
  mode: ParallelMode;
  /** TP degree (tp-pp mode); PP = gpuCount / tp. */
  tp: number;
  contextTokens: number;
  /** Weight file format. */
  weightFormat: WeightFormat;
  /** Effective GPU memory format when the engine converts the file format. */
  memoryWeightFormat?: WeightFormat;
  kvFormat: KvFormat;
  /** Fraction of each GPU's memory reserved for activations, CUDA graphs and fragmentation. */
  reservePct: number;
  /** Visible memory per GPU when different from the catalogue (nvidia-smi). */
  memoryGiBOverride?: number;
  /** CPU memory dedicated to KV offload, per GPU. */
  offloadGiBPerGpu?: number;
  /** Tokens per scheduling step (sizes the activation peak); engine default when omitted. */
  maxBatchedTokens?: number;
  /** Runtime overhead per GPU (activations, CUDA graphs, buffers) entered by the user, in GiB. */
  overheadGiBOverride?: number;
  /** Language of the generated labels and messages (French by default). */
  lang?: Lang;
}

export type Severity = "error" | "warning" | "info";
export interface Issue {
  /** Stable machine-readable identifier (API, CLI, tests); title and detail are localized. */
  code: string;
  severity: Severity;
  title: string;
  detail?: string;
  /** Tensor/pipeline parallel or DP-attention that the engine profile does not confirm. */
  unverifiedParallelism?: boolean;
}

export interface GroupBreakdown {
  kind: LayerGroup["kind"];
  label: string;
  count: number;
  detail: string;
  /** Bytes for one request at the selected context (logical view, without replication). */
  bytes: number;
  /** Bytes stored on one GPU for one request, accounting for parallelism. */
  perGpuBytes: number;
  /** Cache replication factor across GPUs (1 means no duplication). */
  replication: number;
}

export interface RuntimeOverhead {
  /** Forward-pass activation peak for one scheduling step of `batchedTokens` tokens. */
  activationBytes: number;
  /** Sampler logits for `maxNumSeqs` sequences (FP32). */
  samplerBytes: number;
  /** Fixed runtime memory and CUDA graphs. */
  fixedBytes: number;
  totalBytes: number;
  batchedTokens: number;
  /** Activation width per token of the widest MLP (active experts for MoE), estimated from parameter counts. */
  mlpWidth: number;
  /** Entered by the user instead of being estimated. */
  overridden: boolean;
  /** The engine's memory fraction covers it (vLLM); otherwise it must fit in the reserve (SGLang). */
  inBudget: boolean;
}

export interface Estimate {
  tp: number;
  pp: number;
  weights: {
    bitsPerParam: number;
    /** Model weights (one copy). */
    totalBytes: number;
    /** Weights on the most heavily loaded GPU. */
    perGpuBytes: number;
    quantizedParams: number;
    unquantizedParams: number;
    /** DP-attention: non-expert tensors stored on every GPU. */
    nonExpertBytes: number;
    /** Additional weight copies (DP-attention, tied embeddings in PP). */
    replicatedBytes: number;
    /** DP-attention without an expert parameter count: capacity is not validated. */
    dpUnvalidated: boolean;
  };
  /** Layers per PP stage on the most heavily loaded rank. */
  layersPerStage: number;
  kv: {
    /** KV cache for one request, logical view. */
    perRequestBytes: number;
    /** Physical memory consumed by one request across all GPUs. */
    perRequestClusterBytes: number;
    /** Memory consumed by one request on its hosting GPU. */
    perRequestPerGpuBytes: number;
    perTokenBytes: number;
    constantBytes: number;
    groups: GroupBreakdown[];
  };
  memory: {
    gpuBytes: number;
    reservePerGpuBytes: number;
    /** Activation peak, sampler logits, CUDA graphs and buffers, per GPU. */
    overhead: RuntimeOverhead;
    /** Memory for weights and KV on one GPU: total - reserve, minus the overhead when the engine budget includes it. */
    usablePerGpuBytes: number;
    freeForKvPerGpuBytes: number;
    /** Total physical free memory: N x usable memory minus physical weights, including replicas. */
    freeForKvTotalBytes: number;
    /** Conservative budget: free memory on the most heavily loaded GPU x N (used for session capacity). */
    kvBudgetTotalBytes: number;
  };
  offload: {
    totalBytes: number;
    /** Additional sessions that can be parked in CPU memory (preempted or queued). */
    parkedSessions: number;
    /** Time to reload a full session onto the GPU, in ms. */
    reloadMs: number;
  };
  /** Logical sum of weights and one request, without replication. */
  modelPlusOneKvBytes: number;
  /** Physical memory usage with one request, including replicas. */
  physicalOneRequestBytes: number;
  fitsOneRequest: boolean;
  fitsWeights: boolean;
  /** Full-context KV residency, independent of scheduler limits. */
  sessions: number;
  sessionsPerGpu: number;
  /** Instance-wide sequence limit (one scheduler per GPU in DP-attention). */
  schedulerLimit: number;
  /** Full-context sessions that can decode concurrently. */
  activeSessions: number;
}
