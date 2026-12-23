import { z } from "zod";
import { supportSchema, text, VENDORS } from "./common";

/** Card groups offered by the GPU picker. */
export const GPU_SEGMENTS = ["datacenter", "pcie"] as const;
export type GpuSegment = (typeof GPU_SEGMENTS)[number];

export const gpuSchema = z.strictObject({
  id: z.string(),
  name: text,
  /** Product family shown in the picker (e.g. "H100"); variants of one family share it. Defaults to the name. */
  family: z.string().optional(),
  /** Variant label within the family (e.g. "SXM 80 GB"). */
  variant: text.optional(),
  /** datacenter: HBM with a GPU-to-GPU fabric; pcie: PCIe / GDDR cards (inference servers, workstations). Apple Silicon has its own group. */
  segment: z.enum(GPU_SEGMENTS).default("datacenter"),
  vendor: z.enum(VENDORS).default("nvidia"),
  /** Indicative on-demand price per GPU-hour, in USD (cost estimates only). */
  priceUsdPerHour: z.number().positive().optional(),
  priceNote: text.optional(),
  architecture: z.string(),
  computeCapability: z.string(),
  /** Driver-visible memory, in GiB. With unified memory: what Metal lets the GPU use by default. */
  memoryGiB: z.number().positive(),
  /** CPU and GPU share one memory (Apple Silicon): `memoryGiB` is only the part the GPU may use. */
  unifiedMemory: z
    .strictObject({
      /** Physical memory of the machine, in GiB. */
      totalGiB: z.number().positive(),
      /** Memory always left to the operating system and applications, in GiB, even if the GPU limit is raised. */
      systemReserveGiB: z.number().positive(),
    })
    .optional(),
  memoryLabel: text,
  /** Memory bandwidth, in TB/s. */
  bandwidthTBs: z.number().positive(),
  /** Dense matrix throughput (without sparsity), in TFLOPS. Apple publishes none: equivalents derived from measured prefill. */
  tflops: z.strictObject({
    bf16: z.number().positive(),
    fp8: z.number().positive().optional(),
    fp4: z.number().positive().optional(),
  }),
  interconnect: z.strictObject({
    label: text,
    /** GPU-to-GPU scale-up fabric (NVLink, Infinity Fabric). */
    nvlink: z.boolean(),
    /** Fabric name used in messages. */
    fabric: z.string().default("NVLink"),
    /** GPU-to-GPU bandwidth per GPU, in GB/s. */
    bandwidthGBs: z.number().positive(),
  }),
  /** GPUs within one server. */
  maxGpusPerNode: z.number().int().positive(),
  /** GPUs reachable through the scale-up fabric (1 means none). */
  nvlinkDomain: z.number().int().positive(),
  /** Attached CPU memory (e.g. Grace LPDDR5X) per GPU, in GiB. 0 requires user input. */
  hostMemoryGiBPerGpu: z.number().nonnegative().default(0),
  /** CPU-to-GPU link per GPU, in GB/s (PCIe or NVLink-C2C). */
  hostLinkGBs: z.number().positive(),
  hostLinkLabel: text,
  weightFormats: z.record(z.string(), supportSchema),
  kvCacheFormats: z.record(z.string(), supportSchema),
  notes: z.array(text).default([]),
});
