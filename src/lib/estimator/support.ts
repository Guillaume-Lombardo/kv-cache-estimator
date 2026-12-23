import type { EngineSpec, GpuSpec, Support, SupportLevel, WeightFormat } from "../config-schema";
import { tr, type Lang } from "../i18n";

const LEVEL_ORDER: Record<SupportLevel, number> = { native: 0, limited: 1, unverified: 2, unsupported: 3 };

export function supportOf(map: Record<string, Support>, id: string, missing: SupportLevel = "unsupported"): Support {
  return map[id] ?? { level: missing };
}

export function engineSupport(engineMap: Record<string, Support>, id: string, vendorMap: Record<string, Support> = {}): Support {
  const ev = vendorMap[id];
  const e0 = supportOf(engineMap, id);
  // A vendor-specific engine entry can only restrict the engine's general support.
  return ev && LEVEL_ORDER[ev.level] >= LEVEL_ORDER[e0.level] ? { ...e0, ...ev } : e0;
}

/** Combined GPU/engine support: use the most restrictive level and combine notes. */
export function combinedSupport(
  gpuMap: Record<string, Support>,
  engineMap: Record<string, Support>,
  id: string,
  engineName: string,
  lang: Lang = "fr",
  vendorMap: Record<string, Support> = {},
): Support {
  const t = tr(lang);
  const g = supportOf(gpuMap, id);
  const e = engineSupport(engineMap, id, vendorMap);
  const level = LEVEL_ORDER[g.level] >= LEVEL_ORDER[e.level] ? g.level : e.level;
  const engineNote =
    e.note ??
    (e.level === "unsupported"
      ? t(`Non supporté par ${engineName}.`, `Not supported by ${engineName}.`)
      : e.level === "unverified"
        ? t(`Support non vérifié dans ${engineName}.`, `Support not verified in ${engineName}.`)
        : undefined);
  const notes = [g.note, engineNote].filter(Boolean);
  return { level, note: notes.length ? notes.join(" ") : undefined, memoryFormat: e.memoryFormat ?? g.memoryFormat };
}

export const weightSupport = (gpu: GpuSpec, engine: EngineSpec, id: string, lang?: Lang) =>
  combinedSupport(gpu.weightFormats, engine.weightFormats, id, engine.name, lang, engine.vendorFormats[gpu.vendor]?.weightFormats);
export const kvSupport = (gpu: GpuSpec, engine: EngineSpec, id: string, lang?: Lang) =>
  combinedSupport(gpu.kvCacheFormats, engine.kvCacheFormats, id, engine.name, lang, engine.vendorFormats[gpu.vendor]?.kvCacheFormats);

/** Actual GPU memory format for a given weight file. */
export function memoryFormatFor(formats: WeightFormat[], gpu: GpuSpec, engine: EngineSpec, file: WeightFormat): WeightFormat {
  const id = weightSupport(gpu, engine, file.id).memoryFormat;
  return (id && formats.find((f) => f.id === id)) || file;
}

/** Apply sliding-window VRAM savings only if the engine frees blocks outside the window. */
export const slidingWindowSaves = (e: EngineSpec) => e.features.slidingWindowAttention === true && e.features.slidingWindowFreesBlocks === true;

const LEVEL_LABELS: Record<Lang, Record<SupportLevel, string>> = {
  fr: { native: "natif", limited: "limité", unverified: "non vérifié", unsupported: "non supporté" },
  en: { native: "native", limited: "limited", unverified: "not verified", unsupported: "not supported" },
};
export const supportLevelLabel = (l: SupportLevel, lang: Lang = "fr") => LEVEL_LABELS[lang][l];
