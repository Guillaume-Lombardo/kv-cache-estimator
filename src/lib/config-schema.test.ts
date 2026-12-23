import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { parse } from "yaml";
import { configSchema, modelSchema } from "./config-schema";
import { localize } from "./i18n";

describe("catalogue compatibility", () => {
  const cfg = configSchema.parse(parse(readFileSync("config/estimator.yaml", "utf8")));

  it("preserves order, expands shorthand support and keeps localized notes until language selection", () => {
    const [first, second] = cfg.gpus;
    const note = { fr: "Limité", en: "Limited" };
    const weightFormats = { bf16: "native", fp8: { level: "limited", note, memoryFormat: "bf16" } };
    const parsed = configSchema.parse({
      ...cfg,
      gpus: [{ ...second, weightFormats }, first, ...cfg.gpus.slice(2)],
      intermediateGpuCounts: undefined,
    });
    expect(parsed.gpus.slice(0, 2).map((g) => g.id)).toEqual([second.id, first.id]);
    expect(parsed.gpus[0].weightFormats).toEqual({ bf16: { level: "native" }, fp8: weightFormats.fp8 });
    expect(localize(parsed, "en").gpus[0].weightFormats.fp8.note).toBe("Limited");
    expect(parsed.intermediateGpuCounts).toEqual([12, 24, 48]);
  });

  it("reports duplicate IDs before invalid references with the original paths and messages", () => {
    const gpu = cfg.gpus[0];
    const result = configSchema.safeParse({
      ...cfg,
      gpus: [{ ...gpu, kvCacheFormats: { unknown: "limited" } }, ...cfg.gpus],
      defaults: { engine: "missing" },
    });
    if (result.success) throw new Error("Expected invalid catalogue");
    expect(result.error.issues.map(({ path, message }) => [path, message])).toEqual([
      [["gpus"], `id dupliqué : ${gpu.id}`],
      [["gpus", 0, "kvCacheFormats", "unknown"], "format KV inconnu : unknown"],
      [["defaults", "engine"], "moteur inconnu : missing"],
    ]);
  });

  it("rejects unknown layer keys in both standalone imports and the full catalogue", () => {
    const model = { ...cfg.models[0], layers: [{ kind: "full", count: 1, kvHeads: 1, headDim: 64, typo: 1 }] };
    for (const [result, path] of [
      [modelSchema.safeParse(model), ["layers", 0]],
      [configSchema.safeParse({ ...cfg, models: [model] }), ["models", 0, "layers", 0]],
    ] as const) {
      if (result.success) throw new Error("Expected invalid layer");
      expect(result.error.issues[0]).toMatchObject({ code: "unrecognized_keys", path, keys: ["typo"] });
    }
  });
});
