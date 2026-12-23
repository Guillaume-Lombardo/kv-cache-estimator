import type { EngineSpec, GpuSpec, ModelSpec, Support, SupportLevel, WeightFormat } from "../config-schema";
import { tr, type Lang } from "../i18n";
import type { Vendor } from "../schema/common";

const LEVEL_ORDER: Record<SupportLevel, number> = { native: 0, limited: 1, unverified: 2, unsupported: 3 };

export function supportOf(map: Record<string, Support>, id: string, missing: SupportLevel = "unsupported"): Support {
  return map[id] ?? { level: missing };
}

const VENDOR_LABELS: Record<Vendor, string> = { nvidia: "NVIDIA", amd: "AMD", apple: "Apple" };
export const vendorLabel = (v: Vendor) => VENDOR_LABELS[v];

/** Whether a model belongs to a series such as `kimi-k3`: a version may follow (K3.1), another digit may not. */
function inSeries(model: ModelSpec, series: string): boolean {
  return [model.id, model.name, model.source?.split("/").pop() ?? ""].some((name) =>
    `-${name.toLowerCase().replace(/[^a-z0-9.]+/g, "-")}`.split(`-${series}`).slice(1).some((rest) => !/^\d/.test(rest)));
}

/**
 * Whether an engine runs on a card at all: vendors covered by its profile, then its per-card entries.
 * With a model, also the cards the engine requires for its series.
 */
export function hardwareSupport(engine: EngineSpec, gpu: GpuSpec, lang: Lang = "fr", model?: ModelSpec): Support {
  if (!engine.vendors.includes(gpu.vendor)) {
    const covered = engine.vendors.map(vendorLabel).join(", ");
    return { level: "unsupported", note: tr(lang)(`Matériel couvert par ce profil : ${covered}.`, `Hardware covered by this profile: ${covered}.`) };
  }
  const card = supportOf(engine.gpus, gpu.id, "native");
  if (!model || card.level === "unsupported") return card;
  const refused = engine.modelGpus.find((r) => r.models.some((s) => inSeries(model, s)) && !r.architectures.some((a) => gpu.architecture.startsWith(a)));
  return refused ? { level: "unsupported", note: refused.note } : card;
}
export const hardwareCompatible = (engine: EngineSpec, gpu: GpuSpec, model?: ModelSpec) =>
  hardwareSupport(engine, gpu, undefined, model).level !== "unsupported";

/** Support of a format in an engine. Restriction maps (vendor, then card) can only lower the general support. */
export function engineSupport(engineMap: Record<string, Support>, id: string, ...restrictions: (Record<string, Support> | undefined)[]): Support {
  return restrictions.reduce<Support>((support, map) => {
    const restricted = map?.[id];
    return restricted && LEVEL_ORDER[restricted.level] >= LEVEL_ORDER[support.level] ? { ...support, ...restricted } : support;
  }, supportOf(engineMap, id));
}

type FormatMap = "weightFormats" | "kvCacheFormats";
/** Engine support of a format on a given card, regardless of what the card itself supports. */
export const engineFormatSupport = (gpu: GpuSpec, engine: EngineSpec, map: FormatMap, id: string) =>
  engineSupport(engine[map], id, engine.vendorFormats[gpu.vendor]?.[map], engine.gpuFormats[gpu.id]?.[map]);

/** Combined GPU/engine support: use the most restrictive level and combine notes. */
export function combinedSupport(
  gpuMap: Record<string, Support>,
  engineMap: Record<string, Support>,
  id: string,
  engineName: string,
  lang: Lang = "fr",
  ...restrictions: (Record<string, Support> | undefined)[]
): Support {
  const t = tr(lang);
  const g = supportOf(gpuMap, id);
  const e = engineSupport(engineMap, id, ...restrictions);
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

const formatSupport = (gpu: GpuSpec, engine: EngineSpec, map: FormatMap, id: string, lang?: Lang) =>
  combinedSupport(gpu[map], engine[map], id, engine.name, lang, engine.vendorFormats[gpu.vendor]?.[map], engine.gpuFormats[gpu.id]?.[map]);
export const weightSupport = (gpu: GpuSpec, engine: EngineSpec, id: string, lang?: Lang) =>
  formatSupport(gpu, engine, "weightFormats", id, lang);
export const kvSupport = (gpu: GpuSpec, engine: EngineSpec, id: string, lang?: Lang) =>
  formatSupport(gpu, engine, "kvCacheFormats", id, lang);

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
