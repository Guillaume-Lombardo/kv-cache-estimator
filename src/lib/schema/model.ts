import { z } from "zod";
import type { Localized } from "../i18n";
import { text } from "./common";

const gqaFields = {
  count: z.number().int().positive(),
  kvHeads: z.number().int().positive(),
  headDim: z.number().int().positive(),
  /** V head dimension when it differs from K. */
  headDimV: z.number().int().positive().optional(),
  /** Additional bytes per token per layer (indexer, etc.), independent of the KV format. */
  extraBytesPerToken: z.number().nonnegative().optional(),
  /** A shared indexer key is replicated on every TP rank even when KV heads are sharded. */
  replicateExtra: z.boolean().optional(),
};

/** Attention traffic only. The entire cache is still resident. */
const sparseFields = {
  /** Selected tokens (compressed entries for CSA), including any mandatory local tokens. */
  topK: z.number().int().positive().optional(),
  /** Elements scored per candidate across index heads, amortized over any pooling. */
  indexScoreDim: z.number().positive().optional(),
};

const layerGroupSchema = z.discriminatedUnion("kind", [
  z.strictObject({
    kind: z.literal("full"),
    ...sparseFields,
    ...gqaFields,
    /** One index key per token, replicated in TP and stored at the selected KV precision. */
    indexHeadDim: z.number().int().positive().optional(),
    /** Read K/V from an earlier layer, without allocating a second cache. */
    kvShared: z.boolean().optional(),
    /** Kernel-defined storage independent of the selected KV format (Bienenelfe 1.1). */
    fixedKv: z.strictObject({
      bytesPerHead: z.number().positive(),
      /** Routing keys and summaries are duplicated across tensor-parallel ranks. */
      replicatedBytesPerToken: z.number().nonnegative(),
    }).optional(),
  }),
  z.strictObject({
    kind: z.literal("sliding"),
    ...gqaFields,
    window: z.number().int().positive(),
  }),
  z.strictObject({
    kind: z.literal("mla"),
    ...sparseFields,
    qkNopeHeadDim: z.number().int().nonnegative().optional(),
    vHeadDim: z.number().int().positive().optional(),
    count: z.number().int().positive(),
    kvLoraRank: z.number().int().positive(),
    ropeHeadDim: z.number().int().nonnegative(),
    extraBytesPerToken: z.number().nonnegative().optional(),
    /** Cross-layer KV sharing: the layer reads an earlier layer's latent and stores only extraBytesPerToken. */
    kvShared: z.boolean().optional(),
  }),
  z.strictObject({
    kind: z.literal("linear"),
    count: z.number().int().positive(),
    /** Recurrent state elements (SSM / DeltaNet / KDA) per layer per request. */
    ssmElements: z.number().int().positive(),
    /** Short convolution state elements per layer per request. */
    convElements: z.number().int().nonnegative().default(0),
    label: text.optional(),
  }),
  z.strictObject({
    /** Compressed attention (DeepSeek V4 CSA/HCA): one shared K=V vector per stored entry. */
    kind: z.literal("compressed"),
    ...sparseFields,
    /** Entries read from an earlier layer, without allocating storage here. */
    sharedRatio: z.number().int().positive().optional(),
    count: z.number().int().positive(),
    headDim: z.number().int().positive(),
    /** Context tokens pooled into one stored entry. Omitted: the layer keeps only its window (or reads another layer's entries). */
    compressRatio: z.number().int().positive().optional(),
    /** Most recent tokens kept uncompressed by every layer. */
    window: z.number().int().positive(),
    /** Additional bytes per compressed entry (sparse indexer keys), independent of the KV format. */
    extraBytesPerEntry: z.number().nonnegative().optional(),
  }),
]);
export type LayerGroup = Localized<z.output<typeof layerGroupSchema>>;

const formatNoteSchema = z.strictObject({
  level: z.enum(["unsupported", "warning", "info"]),
  note: text,
});

export const modelSchema = z.strictObject({
  id: z.string(),
  name: z.string(),
  family: z.string(),
  /** Reference Hugging Face repository. */
  source: z.string().optional(),
  /** Revision of the source config.json. */
  revision: z.string().optional(),
  /** Present on new imports, including entries subsequently saved to a catalogue. */
  importProvenance: z.strictObject({
    params: z.enum(["option", "safetensors", "repo-name", "estimate"]),
    activeParams: z.enum(["option", "estimate"]).optional(),
  }).optional(),
  paramsB: z.number().positive(),
  activeParamsB: z.number().positive().optional(),
  hiddenSize: z.number().int().positive(),
  vocabSize: z.number().int().positive(),
  tiedEmbeddings: z.boolean().default(false),
  /** Parameters kept at 16 bits in addition to embeddings (vision encoder, attention, etc.). */
  extraUnquantizedParamsB: z.number().nonnegative().default(0),
  /** Quantizable n-gram lookup table on a single pipeline stage, included in paramsB. */
  ngramParamsB: z.number().positive().optional(),
  /** Other resident lookup tables excluded from projection reads, without assuming PP placement. */
  lookupParamsB: z.number().positive().optional(),
  /** The n-gram table is part of extraUnquantizedParamsB and stays at 16 bits (LongCat over-encoding). */
  ngramUnquantized: z.boolean().optional(),
  attentionHeads: z.number().int().positive(),
  /** Total decoder layers (num_hidden_layers), if different from cache-bearing layers (Mamba/MLP, NAS). */
  numLayers: z.number().int().positive().optional(),
  /** Routed expert parameters (MoE), in billions: only these are sharded in DP-attention + EP. */
  expertParamsB: z.number().nonnegative().optional(),
  routing: z.strictObject({
    experts: z.number().int().positive(),
    topK: z.number().int().positive(),
    layers: z.number().int().positive(),
  }).refine((r) => r.topK <= r.experts).optional(),
  layers: z.array(layerGroupSchema).min(1),
  maxContext: z.number().int().positive(),
  /** Context reachable through RoPE extension (YaRN, etc.). */
  maxContextExtended: z.number().int().positive().optional(),
  nativeWeightFormat: z.string(),
  /** Effective bits in the native checkpoint if different from the generic format (e.g. INT4 g32 = 4.5). */
  nativeBitsPerParam: z.number().positive().optional(),
  /** Effective bits of the native checkpoint's quantized non-expert weights when the experts use fewer (e.g. FP8 next to FP4 experts). */
  nativeNonExpertBitsPerParam: z.number().positive().optional(),
  officialWeightFormats: z.array(z.string()).default([]),
  /** Official checkpoint repository per format (native format uses source). */
  checkpoints: z.record(z.string(), z.string()).default({}),
  /** Bytes per recurrent state element (4 when mamba_ssm_cache_dtype = float32). */
  ssmStateBytes: z.number().positive().default(2),
  /** Bytes per convolution state element. */
  convStateBytes: z.number().positive().default(2),
  weightFormatNotes: z.record(z.string(), formatNoteSchema).default({}),
  kvFormatNotes: z.record(z.string(), formatNoteSchema).default({}),
  tags: z.array(z.string()).default([]),
  notes: z.array(text).default([]),
  /** Confidence in the supplied architecture parameters. */
  confidence: z.enum(["high", "medium", "low"]).default("high"),
});
