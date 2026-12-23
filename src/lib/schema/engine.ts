import { z } from "zod";
import { supportSchema, text, VENDORS } from "./common";

/** Engine capability: supported, unsupported, or unverified without a source. */
const capabilitySchema = z.union([z.boolean(), z.literal("unverified")]);
export type Capability = z.output<typeof capabilitySchema>;

/** Support maps that restrict the general maps of an engine (missing format: no restriction). */
const restrictionsSchema = z.strictObject({
  weightFormats: z.record(z.string(), supportSchema).default({}),
  kvCacheFormats: z.record(z.string(), supportSchema).default({}),
});

export const engineSchema = z.strictObject({
  id: z.string(),
  name: z.string(),
  singleNodeOnly: z.boolean().optional(),
  description: text.optional(),
  confidence: z.enum(["high", "medium", "low"]).default("high"),
  /** Version or revision described by this profile. */
  version: text.optional(),
  features: z.strictObject({
    /** Paged KV cache (PagedAttention): blocks allocated on demand. */
    kvPaging: capabilitySchema,
    /** KV pool preallocated on the GPU at startup (can coexist with paging). */
    kvPoolPreallocated: capabilitySchema,
    prefixCaching: capabilitySchema,
    continuousBatching: capabilitySchema,
    /** Attention kernels apply the sliding window for correct outputs. */
    slidingWindowAttention: capabilitySchema,
    /** KV blocks outside the window are freed, which is required to save VRAM. */
    slidingWindowFreesBlocks: capabilitySchema,
    tensorParallel: capabilitySchema,
    pipelineParallel: capabilitySchema,
    /** DP-attention + expert parallel. */
    dpAttention: capabilitySchema,
    /** Prefill and decode on separate instances (P/D sizing is skipped when false). Older catalogues: supported. */
    disaggregation: capabilitySchema.default(true),
    /** KV cache offloading to CPU memory. */
    kvOffload: capabilitySchema,
  }),
  /** Details or sources for each capability. */
  featureNotes: z.record(z.string(), text).default({}),
  sources: z.array(z.strictObject({ label: text, url: z.string() })).default([]),
  /** Model families advertised by the engine (`family` values). Omitted means unrestricted. */
  modelFamilies: z.array(z.string()).optional(),
  /** Omitted means unsupported by the engine. */
  weightFormats: z.record(z.string(), supportSchema),
  kvCacheFormats: z.record(z.string(), supportSchema),
  /** KV formats the engine refuses for models with sliding-window layers. */
  slidingWindowExcludedKvFormats: z.array(z.string()).default([]),
  /** GPU vendors this profile covers: cards from any other vendor are incompatible. */
  vendors: z.array(z.enum(VENDORS)).min(1).default(["nvidia", "amd"]),
  /** Per-GPU restrictions among those vendors (omitted means unrestricted). */
  gpus: z.record(z.string(), supportSchema).default({}),
  /** Model series that run only on some of those cards. */
  modelGpus: z
    .array(
      z.strictObject({
        /** Series matched in the model id, name or source repository: `kimi-k3` covers K3, K3.1 and their imports, not K2. */
        models: z.array(z.string()).min(1),
        /** Start of the `architecture` of the cards that run them, e.g. `Blackwell` for `Blackwell + Grace`. */
        architectures: z.array(z.string()).min(1),
        note: text.optional(),
      }),
    )
    .default([]),
  notes: z.array(text).default([]),
  /** How the engine sizes its KV pool. */
  memory: z
    .strictObject({
      /**
       * true: the memory fraction (1 - reserve) also covers the activation peak and runtime overhead (vLLM
       * --gpu-memory-utilization). false: it covers weights and KV only; the overhead must fit in the reserve
       * (SGLang --mem-fraction-static).
       */
      overheadInBudget: z.boolean().default(true),
      /** Fixed runtime memory per GPU outside activations (non-PyTorch allocations, communication buffers), in GiB. */
      fixedOverheadGiB: z.number().nonnegative().default(0.5),
      /** CUDA graph memory per GPU, in GiB (counted where overheadInBudget puts the overhead). */
      cudaGraphGiB: z.number().nonnegative().default(0),
      /**
       * true: the memory fraction applies to what weights and overhead leave free, and sizes the KV pool alone
       * (TensorRT-LLM free_gpu_memory_fraction). The reserve is then a share of that free memory, not of the card.
       */
      reserveFromFree: z.boolean().default(false),
      /**
       * KV formats whose attention builds an explicit score matrix (tokens per step × context × heads, 16 bits)
       * instead of a fused kernel, counted in the activation peak.
       */
      scoreMatrixKvFormats: z.array(z.string()).default([]),
    })
    .default({ overheadInBudget: true, fixedOverheadGiB: 0.5, cudaGraphGiB: 0, reserveFromFree: false, scoreMatrixKvFormats: [] }),
  /** Scheduler defaults that size the activation peak and cap concurrency. */
  runtime: z
    .strictObject({
      /** Tokens per scheduling step (chunked prefill budget). */
      maxNumBatchedTokens: z.number().int().positive().default(8192),
      /** Maximum concurrent sequences per instance (per DP rank in DP-attention). */
      maxNumSeqs: z.number().int().positive().default(256),
      /** Defaults that depend on GPU memory: the first tier whose minimum is reached applies (top-down). */
      byMemory: z
        .array(
          z.strictObject({
            minMemoryGiB: z.number().nonnegative(),
            maxNumBatchedTokens: z.number().int().positive(),
            maxNumSeqs: z.number().int().positive(),
            /** GPU ids excluded from this tier (vLLM keeps A100s on the small defaults). */
            exceptGpus: z.array(z.string()).default([]),
          }),
        )
        .default([]),
      /** Values imposed by a KV format (mlx-lm serves one request at a time with a quantized cache). Applied before the tiers. */
      byKvFormat: z.record(z.string(), z.strictObject({ maxNumBatchedTokens: z.number().int().positive(), maxNumSeqs: z.number().int().positive() })).default({}),
    })
    .default({ maxNumBatchedTokens: 8192, maxNumSeqs: 256, byMemory: [], byKvFormat: {} }),
  /** Format support that differs by GPU vendor in this engine (e.g. no AWQ/GPTQ on ROCm). Combined like the other maps. */
  vendorFormats: z.partialRecord(z.enum(VENDORS), restrictionsSchema).default({}),
  /** Same restrictions for single GPUs (e.g. no FP4 kernels before Blackwell in TensorRT-LLM). */
  gpuFormats: z.record(z.string(), restrictionsSchema).default({}),
  /** Indicative command-line options. */
  flags: z
    .strictObject({
      /** Command that starts the server, followed by the checkpoint. */
      launch: z.string().optional(),
      /** Context length option. */
      maxModelLen: z.string().optional(),
      maxNumBatchedTokens: z.string().optional(),
      maxNumSeqs: z.string().optional(),
      /** Recurrent state dtype option, used when the model requires FP32 states. */
      mambaSsmCacheDtype: z.string().optional(),
      /** CLI value per KV format id (defaults: fp8 → fp8, nvfp4 → nvfp4, others → auto). */
      kvCacheDtypeValues: z.record(z.string(), z.string()).default({}),
      memoryUtilization: z.string().optional(),
      kvCacheDtype: z.string().optional(),
      tensorParallel: z.string().optional(),
      pipelineParallel: z.string().optional(),
      dpAttention: z.string().optional(),
      kvOffload: text.optional(),
    })
    .default({ kvCacheDtypeValues: {} }),
});
