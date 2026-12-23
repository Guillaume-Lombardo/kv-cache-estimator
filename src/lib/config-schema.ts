import { z } from "zod";
import type { Localized } from "./i18n";
import { engineSchema } from "./schema/engine";
import { kvFormatSchema, weightFormatSchema } from "./schema/formats";
import { gpuSchema } from "./schema/gpu";
import { modelSchema } from "./schema/model";

export type { Capability } from "./schema/engine";
export { SUPPORT_LEVELS, VENDORS, type Support, type SupportLevel, type Vendor } from "./schema/common";
export { GPU_SEGMENTS, type GpuSegment } from "./schema/gpu";
export { modelSchema, type LayerGroup } from "./schema/model";

export const configSchema = z
  .strictObject({
    defaults: z
      .strictObject({
        model: z.string().optional(),
        gpu: z.string().optional(),
        engine: z.string().optional(),
        gpuCount: z.number().int().min(1).optional(),
        contextTokens: z.number().int().positive().optional(),
        kvCacheFormat: z.string().optional(),
        reservePct: z.number().min(0).max(50).optional(),
        /** Default workload for the load and SLO analysis. */
        workload: z
          .strictObject({
            inputTokens: z.number().int().positive().default(2000),
            outputTokens: z.number().int().positive().default(500),
            requestsPerSec: z.number().positive().default(2),
            ttftSeconds: z.number().positive().default(2),
            itlMs: z.number().positive().default(50),
          })
          .optional(),
      })
      .default({}),
    performance: z
      .strictObject({
        /** Fraction of memory bandwidth reached during decoding. */
        memoryEfficiency: z.number().min(0.05).max(1).default(0.7),
        /** Fraction of tensor-core throughput reached (MFU). */
        computeEfficiency: z.number().min(0.05).max(1).default(0.45),
        /** Latency of an all-reduce / all-to-all, in microseconds. */
        collectiveLatencyUs: z.strictObject({ nvlink: z.number().positive(), pcie: z.number().positive(), network: z.number().positive() }).default({ nvlink: 8, pcie: 30, network: 40 }),
        /** Scale-out network bandwidth per GPU (one NIC per GPU), in GB/s: inter-node collectives and KV transfers between pools. */
        networkGBsPerGpu: z.number().positive().default(50),
      })
      .default({ memoryEfficiency: 0.7, computeEfficiency: 0.45, collectiveLatencyUs: { nvlink: 8, pcie: 30, network: 40 }, networkGBsPerGpu: 50 }),
    /** GPU counts offered above 8. */
    largeGpuCounts: z.array(z.number().int().min(9)).default([16, 32, 64, 72]),
    /**
     * GPU counts above 8 offered only when usable: whole servers or one interconnect domain on the card,
     * and at least one valid parallel layout for the model and engine. Optional for older catalogues.
     */
    intermediateGpuCounts: z.array(z.number().int().min(9)).default([12, 24, 48]),
    weightFormats: z.array(weightFormatSchema).min(1),
    kvCacheFormats: z.array(kvFormatSchema).min(1),
    engines: z.array(engineSchema).min(1),
    gpus: z.array(gpuSchema).min(1),
    models: z.array(modelSchema).min(1),
  })
  .superRefine((cfg, ctx) => {
    const wf = new Set(cfg.weightFormats.map((f) => f.id));
    const kf = new Set(cfg.kvCacheFormats.map((f) => f.id));
    const gpuIds = new Set(cfg.gpus.map((g) => g.id));
    const dup = (ids: string[], path: string) => {
      const seen = new Set<string>();
      for (const id of ids) {
        if (seen.has(id)) ctx.addIssue({ code: "custom", path: [path], message: `id dupliqué : ${id}` });
        seen.add(id);
      }
    };
    dup(cfg.gpus.map((g) => g.id), "gpus");
    dup(cfg.models.map((m) => m.id), "models");
    dup(cfg.engines.map((e) => e.id), "engines");
    dup(cfg.weightFormats.map((f) => f.id), "weightFormats");
    dup(cfg.kvCacheFormats.map((f) => f.id), "kvCacheFormats");

    const checkFormats = (map: Record<string, unknown>, known: Set<string>, path: (string | number)[], what: string) => {
      for (const k of Object.keys(map))
        if (!known.has(k)) ctx.addIssue({ code: "custom", path: [...path, k], message: `${what} inconnu : ${k}` });
    };
    cfg.gpus.forEach((g, i) => {
      checkFormats(g.weightFormats, wf, ["gpus", i, "weightFormats"], "format de poids");
      checkFormats(g.kvCacheFormats, kf, ["gpus", i, "kvCacheFormats"], "format KV");
      const u = g.unifiedMemory;
      if (u && g.memoryGiB > u.totalGiB - u.systemReserveGiB)
        ctx.addIssue({ code: "custom", path: ["gpus", i, "memoryGiB"], message: "memoryGiB dépasse la mémoire unifiée moins la réserve système" });
    });
    const checkMemoryFormats = (map: Record<string, { memoryFormat?: string }>, path: (string | number)[]) => {
      for (const [k, v] of Object.entries(map))
        if (v.memoryFormat && !wf.has(v.memoryFormat))
          ctx.addIssue({ code: "custom", path: [...path, k, "memoryFormat"], message: `format inconnu : ${v.memoryFormat}` });
    };
    cfg.engines.forEach((e, i) => {
      checkMemoryFormats(e.weightFormats, ["engines", i, "weightFormats"]);
      for (const k of Object.keys(e.featureNotes))
        if (!(k in e.features)) ctx.addIssue({ code: "custom", path: ["engines", i, "featureNotes", k], message: `capacité inconnue : ${k}` });
      checkFormats(e.weightFormats, wf, ["engines", i, "weightFormats"], "format de poids");
      checkFormats(e.kvCacheFormats, kf, ["engines", i, "kvCacheFormats"], "format KV");
      checkFormats(e.gpus, gpuIds, ["engines", i, "gpus"], "GPU");
      checkFormats(e.gpuFormats, gpuIds, ["engines", i, "gpuFormats"], "GPU");
      for (const key of ["vendorFormats", "gpuFormats"] as const)
        for (const [v, m] of Object.entries(e[key])) {
          checkFormats(m.weightFormats, wf, ["engines", i, key, v, "weightFormats"], "format de poids");
          checkMemoryFormats(m.weightFormats, ["engines", i, key, v, "weightFormats"]);
          checkFormats(m.kvCacheFormats, kf, ["engines", i, key, v, "kvCacheFormats"], "format KV");
        }
      checkFormats(e.runtime.byKvFormat, kf, ["engines", i, "runtime", "byKvFormat"], "format KV");
      checkFormats(Object.fromEntries(e.memory.scoreMatrixKvFormats.map((f) => [f, 1])), kf, ["engines", i, "memory", "scoreMatrixKvFormats"], "format KV");
      checkFormats(Object.fromEntries(e.slidingWindowExcludedKvFormats.map((f) => [f, 1])), kf, ["engines", i, "slidingWindowExcludedKvFormats"], "format KV");
      if (e.memory.reserveFromFree && !e.memory.overheadInBudget)
        ctx.addIssue({ code: "custom", path: ["engines", i, "memory", "reserveFromFree"], message: "reserveFromFree exige overheadInBudget: true" });
      for (const [k, tier] of e.runtime.byMemory.entries())
        checkFormats(Object.fromEntries(tier.exceptGpus.map((g) => [g, 1])), gpuIds, ["engines", i, "runtime", "byMemory", k, "exceptGpus"], "GPU");
    });
    cfg.models.forEach((m, i) => {
      if (!wf.has(m.nativeWeightFormat))
        ctx.addIssue({ code: "custom", path: ["models", i, "nativeWeightFormat"], message: `format inconnu : ${m.nativeWeightFormat}` });
      for (const f of m.officialWeightFormats)
        if (!wf.has(f)) ctx.addIssue({ code: "custom", path: ["models", i, "officialWeightFormats"], message: `format inconnu : ${f}` });
    });
    const d = cfg.defaults;
    if (d.model && !cfg.models.some((m) => m.id === d.model))
      ctx.addIssue({ code: "custom", path: ["defaults", "model"], message: `modèle inconnu : ${d.model}` });
    if (d.gpu && !gpuIds.has(d.gpu)) ctx.addIssue({ code: "custom", path: ["defaults", "gpu"], message: `GPU inconnu : ${d.gpu}` });
    if (d.engine && !cfg.engines.some((e) => e.id === d.engine))
      ctx.addIssue({ code: "custom", path: ["defaults", "engine"], message: `moteur inconnu : ${d.engine}` });
  });

/** Configuration as written in the file, with per-language text. */
export type ConfigSource = z.output<typeof configSchema>;
export type ModelSource = ConfigSource["models"][number];
/** Configuration with every text resolved to one language (see localize in i18n.ts). */
export type AppConfig = Localized<ConfigSource>;
export type ModelSpec = AppConfig["models"][number];
export type ModelInput = z.input<typeof modelSchema>;
export type GpuSpec = AppConfig["gpus"][number];
export type EngineSpec = AppConfig["engines"][number];
export type WeightFormat = AppConfig["weightFormats"][number];
export type KvFormat = AppConfig["kvCacheFormats"][number];
export type PerformanceSettings = AppConfig["performance"];
