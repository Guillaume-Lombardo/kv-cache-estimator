"use client";

import { useEffect, useMemo, useState } from "react";
import type { ConfigSource, EngineSpec, GpuSpec, ModelSource, ModelSpec, Support } from "@/lib/config-schema";
import {
  collectIssues,
  CONTEXT_STEPS,
  contextLabel,
  estimate,
  GIB,
  hardwareSupport,
  isMoE,
  isValidTp,
  kvSupport,
  runtimeDefaults,
  supportLevelLabel,
  weightSupport,
  type ParallelMode,
} from "@/lib/calc";
import { estimateConfidence } from "@/lib/confidence";
import { localize, type Lang } from "@/lib/i18n";
import { estimatePerf } from "@/lib/perf";
import { compatibleEngine, compatibleGpu, defaultTp, divisors, gpuCountOptions, maxTp, pickKvFormat, pickWeightFormat } from "@/lib/planning";
import { buildReport, UNMODELLED } from "@/lib/report";
import { adjustmentMessage, launchCommand, resolveScenario, scenarioFromQuery, scenarioToQuery, sizingGroup, type QueryParams, type Scenario } from "@/lib/scenario";
import { ChipGroup, type ChipOption } from "./ChipGroup";
import { ComparePanel } from "./ComparePanel";
import { ConfidencePanel } from "./ConfidencePanel";
import { ContextInput } from "./ContextInput";
import { GpuPicker } from "./GpuPicker";
import { ImportPanel } from "./ImportPanel";
import { IMPORTED_FAMILY, ModelCombobox } from "./ModelCombobox";
import { IssuesPanel, Kpi, KvBreakdown, MemoryBar, ModelCard, SessionsChart } from "./panels";
import { PerfPanel } from "./PerfPanel";
import { PrefsToggles, usePrefs } from "./Prefs";
import { SizingFields, SizingPanel, type SizingChoice } from "./SizingPanel";
import { NumberField } from "./NumberField";
import { ResultSummary } from "./ResultSummary";
import { HelpTip } from "./HelpTip";

const STORAGE = { pinned: "kv-estimator:pinned", imported: "kv-estimator:imported", tab: "kv-estimator:tab" };
const TABS = [
  { id: "detail", fr: "Détail", en: "Detail" },
  { id: "perf", fr: "Débit", en: "Throughput" },
  { id: "sizing", fr: "Dimensionnement", en: "Sizing" },
  { id: "compare", fr: "Comparaison", en: "Comparison" },
  { id: "import", fr: "Importer un modèle", en: "Import a model" },
] as const;
type TabId = (typeof TABS)[number]["id"];

function readStorage<T>(key: string, fallback: T): T {
  try {
    const v = window.localStorage.getItem(key);
    if (!v) return fallback;
    try { return JSON.parse(v) as T; }
    catch { return key === STORAGE.tab ? v as T : fallback; }
  } catch {
    return fallback;
  }
}
function writeStorage(key: string, value: unknown) {
  try {
    window.localStorage.setItem(key, JSON.stringify(value));
  } catch {
    // Unavailable storage (e.g. private browsing) is nonfatal.
  }
}

function focusSection(id: string) {
  const section = document.getElementById(id);
  section?.focus({ preventScroll: true });
  section?.scrollIntoView({ block: "start" });
}

const usable = (s: Support) => s.level !== "unsupported";

/** Automatic adjustment message, kept in both languages so it follows a language switch. */
type Notice = Record<Lang, string>;
const notice = (fr: string, en: string): Notice => ({ fr, en });

export function Estimator({ source, initial }: { source: ConfigSource; initial: QueryParams }) {
  const { lang, t, fmt } = usePrefs();
  const config = useMemo(() => localize(source, lang), [source, lang]);
  const [imported, setImported] = useState<ModelSource[]>([]);
  const importedModels = useMemo(() => localize(imported, lang), [imported, lang]);
  const models = useMemo(() => [...config.models, ...importedModels], [config.models, importedModels]);
  const [s, setS] = useState<Scenario>(() => scenarioFromQuery(config, config.models, initial).scenario);
  const [notices, setNotices] = useState<Notice[]>([]);
  const [pinned, setPinned] = useState<Scenario[]>([]);
  const tab = s.tab ?? (s.start === "load" ? "sizing" : "detail");
  const setTab = (tab: TabId) => setS((prev) => ({ ...prev, tab }));
  const [ready, setReady] = useState(false);
  const [sizingReset, setSizingReset] = useState(0);
  const loadFirst = s.start === "load";
  const [linkStatus, setLinkStatus] = useState<"idle" | "copied" | "failed">("idle");

  // --- Browser-specific data (after hydration)
  useEffect(() => {
    const imp = readStorage<ModelSource[]>(STORAGE.imported, []);
    setImported(imp);
    setPinned(readStorage<Scenario[]>(STORAGE.pinned, []));
    const saved = readStorage<string | undefined>(STORAGE.tab, undefined);
    const next = saved === "workload" ? "sizing" : saved;
    // Resolve imported identifiers before producing notices or replacing the link.
    const available = [...config.models, ...localize(imp, lang)];
    const parsed = scenarioFromQuery(config, available, initial);
    if (initial.tab === undefined && initial.start !== "load" && TABS.some((x) => x.id === next)) parsed.scenario.tab = next as TabId;
    setS(parsed.scenario);
    setNotices(parsed.adjustments.map((a) => notice(adjustmentMessage(a, "fr", config, available), adjustmentMessage(a, "en", config, available))));
    setReady(true);
  }, []);
  useEffect(() => {
    if (!ready) return;
    window.history.replaceState(null, "", `?${scenarioToQuery(s)}`);
    setLinkStatus("idle");
  }, [s, ready]);

  const model = models.find((m) => m.id === s.modelId) ?? models[0];
  const gpu = config.gpus.find((g) => g.id === s.gpuId)!;
  const engine = config.engines.find((e) => e.id === s.engineId)!;
  const wf = config.weightFormats.find((f) => f.id === s.wf)!;
  const kf = config.kvCacheFormats.find((f) => f.id === s.kf)!;
  const ctx = s.ctx;

  const weightLabel = (id: string) => config.weightFormats.find((f) => f.id === id)?.label ?? id;
  const kvLabel = (id: string) => config.kvCacheFormats.find((f) => f.id === id)?.label ?? id;

  // --- Changes with automatic adjustment
  const dpAllowed = (m: ModelSpec, e: EngineSpec) => isMoE(m) && e.features.dpAttention !== false;

  /** After changing GPU or engine, keep the selected format when possible; restore the native format after a fallback. */
  const adjustFormats = (m: ModelSpec, g: GpuSpec, e: EngineSpec, msgs: Notice[]) => {
    let nextWf = pickWeightFormat(config, m, g, e, s.wf);
    const native = config.weightFormats.find((f) => f.id === m.nativeWeightFormat);
    if (nextWf === s.wf && native && wf.bitsPerParam > native.bitsPerParam && usable(weightSupport(g, e, native.id)) && s.wf !== native.id) {
      nextWf = native.id;
      msgs.push(notice(`Format natif ${native.label} disponible → ${native.label}.`, `Native ${native.label} format available → ${native.label}.`));
    } else if (nextWf !== s.wf)
      msgs.push(
        notice(
          `Poids ${wf.label} non supportés (${g.name}, ${e.name}) → ${weightLabel(nextWf)}.`,
          `${wf.label} weights not supported (${g.name}, ${e.name}) → ${weightLabel(nextWf)}.`,
        ),
      );
    let nextKf = pickKvFormat(config, g, e, s.kf);
    // FP16 fallback when BF16 is unavailable (Volta): restore BF16 when possible.
    if (nextKf === "fp16" && !usable(kvSupport(gpu, engine, "bf16")) && kvSupport(g, e, "bf16").level === "native") nextKf = "bf16";
    if (nextKf !== s.kf)
      msgs.push(
        usable(kvSupport(g, e, s.kf))
          ? notice("KV BF16 disponible → BF16.", "BF16 KV available → BF16.")
          : notice(`KV ${kf.label} non supporté → ${kvLabel(nextKf)}.`, `${kf.label} KV not supported → ${kvLabel(nextKf)}.`),
      );
    return { wf: nextWf, kf: nextKf };
  };

  /** Keep the GPU count when it is still offered for this card, model and engine; otherwise use at most 8. */
  const adjustCount = (m: ModelSpec, g: GpuSpec, e: EngineSpec, msgs: Notice[]) => {
    const counts = gpuCountOptions(config, g, m, e);
    if (counts.includes(s.gpuCount)) return s.gpuCount;
    const fallback = Math.min(8, counts[counts.length - 1]);
    const why = g.id !== gpu.id ? g.name : m.id !== model.id ? m.name : e.name;
    msgs.push(notice(`${s.gpuCount} GPUs non proposé pour ${why} → ${fallback}.`, `${s.gpuCount} GPUs not offered for ${why} → ${fallback}.`));
    return fallback;
  };

  const setModel = (id: string) => {
    const m = models.find((x) => x.id === id)!;
    const msgs: Notice[] = [];
    const nextWf = pickWeightFormat(config, m, gpu, engine);
    if (nextWf !== m.nativeWeightFormat)
      msgs.push(
        notice(
          `Format natif ${m.nativeWeightFormat.toUpperCase()} indisponible → ${weightLabel(nextWf)}.`,
          `Native ${m.nativeWeightFormat.toUpperCase()} format unavailable → ${weightLabel(nextWf)}.`,
        ),
      );
    let mode = s.mode;
    if (mode === "dp-ep" && !dpAllowed(m, engine)) {
      mode = "tp-pp";
      msgs.push(notice("DP-attention réservé aux MoE → TP/PP.", "DP-attention is for MoE models only → TP/PP."));
    }
    const n = adjustCount(m, gpu, engine, msgs);
    setNotices(msgs);
    setS({ ...s, modelId: id, wf: nextWf, mode, gpuCount: n, tp: defaultTp(m, gpu, n, engine) });
  };
  /** Parallel mode and sizing filter still valid with this engine. */
  const adjustToEngine = (e: EngineSpec, msgs: Notice[]) => {
    let { mode } = s;
    if (mode === "dp-ep" && !dpAllowed(model, e)) {
      mode = "tp-pp";
      msgs.push(notice(`DP-attention indisponible dans ${e.name} → TP/PP.`, `DP-attention unavailable in ${e.name} → TP/PP.`));
    }
    const group = sizingGroup(config, e, s.group);
    if (s.group && group !== s.group)
      msgs.push(notice(`Filtre de cartes sans carte compatible avec ${e.name} → toutes.`, `Card filter without a card compatible with ${e.name} → all.`));
    return { mode, group };
  };
  const setGpu = (id: string) => {
    const g = config.gpus.find((x) => x.id === id)!;
    const e = compatibleEngine(config, g, engine) ?? engine;
    const msgs: Notice[] = [];
    if (e.id !== engine.id)
      msgs.push(notice(`${engine.name} ne prend pas en charge ${g.name} → ${e.name}.`, `${engine.name} does not support ${g.name} → ${e.name}.`));
    const { mode, group } = adjustToEngine(e, msgs);
    const n = adjustCount(model, g, e, msgs);
    const f = adjustFormats(model, g, e, msgs);
    // Custom visible memory belongs to one GPU type: reset it when switching.
    if (s.memGiB !== undefined)
      msgs.push(
        notice(`Mémoire visible personnalisée (${s.memGiB} Gio) réinitialisée pour ${g.name}.`, `Custom visible memory (${s.memGiB} GiB) reset for ${g.name}.`),
      );
    setNotices(msgs);
    setS({ ...s, gpuId: id, engineId: e.id, mode, group, gpuCount: n, tp: defaultTp(model, g, n, e), ...f, memGiB: undefined, priceUsd: undefined });
  };
  const setEngine = (id: string) => {
    const e = config.engines.find((x) => x.id === id)!;
    const g = compatibleGpu(config, e, gpu) ?? gpu;
    const newCard = g.id !== gpu.id;
    const msgs: Notice[] = [];
    if (newCard) {
      msgs.push(notice(`${gpu.name} n'est pas pris en charge par ${e.name} → ${g.name}.`, `${gpu.name} is not supported by ${e.name} → ${g.name}.`));
      if (s.memGiB !== undefined) msgs.push(notice("Mémoire visible personnalisée réinitialisée (autre carte).", "Custom visible memory reset (different card)."));
    }
    const f = adjustFormats(model, g, e, msgs);
    const { mode, group } = adjustToEngine(e, msgs);
    const n = adjustCount(model, g, e, msgs);
    setNotices(msgs);
    setS({
      ...s, engineId: id, mode, group, ...f,
      ...((newCard || n !== s.gpuCount || e.features.tensorParallel === false) && { gpuCount: n, tp: defaultTp(model, g, n, e) }),
      ...(newCard && { gpuId: g.id, memGiB: undefined, priceUsd: undefined }),
    });
  };
  const update = (patch: Partial<Scenario>) => {
    setNotices([]);
    setS({ ...s, ...patch });
  };
  const loadScenario = (next: Scenario) => {
    const fixed = scenarioFromQuery(config, models, Object.fromEntries(new URLSearchParams(scenarioToQuery(next))));
    setNotices(fixed.adjustments.map((a) => notice(adjustmentMessage(a, "fr", config, models), adjustmentMessage(a, "en", config, models))));
    setS({ ...fixed.scenario, tab });
    focusSection("tab-compare");
  };
  const applySizing = (c: SizingChoice) => {
    const sameGpu = c.gpuId === s.gpuId;
    setNotices([
      loadFirst
        ? notice("Configuration appliquée depuis la charge", "Configuration applied from load")
        : notice("Configuration appliquée depuis le dimensionnement.", "Configuration applied from sizing."),
      ...(!sameGpu && s.memGiB !== undefined
        ? [notice("Mémoire visible personnalisée réinitialisée (autre carte).", "Custom visible memory reset (different card).")]
        : []),
    ]);
    writeStorage(STORAGE.tab, "detail");
    requestAnimationFrame(() => focusSection("results-kpis"));
    setS({ ...s, ...c, start: "hardware", tab: "detail", memGiB: sameGpu ? s.memGiB : undefined, priceUsd: sameGpu ? s.priceUsd : undefined });
  };

  const pin = () => {
    const next = [...pinned, s].slice(-6);
    setPinned(next);
    writeStorage(STORAGE.pinned, next);
    openTab("compare");
  };
  const unpin = (i: number) => {
    const next = pinned.filter((_, k) => k !== i);
    setPinned(next);
    writeStorage(STORAGE.pinned, next);
    focusSection("tab-compare");
  };
  const addImported = (source: ModelSource) => {
    // Another tab may have saved a model since this preview was created.
    const saved = readStorage(STORAGE.imported, imported);
    if (JSON.stringify(saved) !== JSON.stringify(imported) || models.some((m) => m.id === source.id)) return false;
    const next = [...imported, { ...source, family: source.family || IMPORTED_FAMILY }];
    setImported(next);
    writeStorage(STORAGE.imported, next);
    const m = localize(source, lang);
    const nextWf = pickWeightFormat(config, m, gpu, engine);
    const msgs = [notice(`${m.name} ajouté à la liste des modèles.`, `${m.name} added to the model list.`)];
    const n = adjustCount(m, gpu, engine, msgs);
    setNotices(msgs);
    setS({ ...s, modelId: m.id, wf: nextWf, mode: s.mode === "dp-ep" && !dpAllowed(m, engine) ? "tp-pp" : s.mode, gpuCount: n, tp: defaultTp(m, gpu, n, engine) });
    return true;
  };
  const clearImported = () => {
    setImported([]);
    writeStorage(STORAGE.imported, []);
    if (imported.some((m) => m.id === s.modelId)) setModel(config.models[0].id);
  };
  const selectTab = (t: TabId) => {
    setTab(t);
    writeStorage(STORAGE.tab, t);
  };

  const openTab = (next: TabId) => {
    selectTab(next);
    focusSection(`tab-${next}`);
  };
  const workflow = (start: "load" | "hardware") => {
    const next = start === "load" ? "sizing" : "detail";
    update({ start, tab: next });
    writeStorage(STORAGE.tab, next);
    document.getElementById("settings")?.scrollTo(0, 0);
  };

  // --- Calculations
  const input = useMemo(() => resolveScenario(config, models, { ...s, modelId: model.id }, lang)!, [config, models, s, model.id, lang]);
  const est = useMemo(() => estimate(input), [input]);
  const issues = useMemo(() => collectIssues(input, est, config.weightFormats), [input, est, config.weightFormats]);
  /** Blocking error (format, parallelism, context, etc.): keep the figures but do not mark them as successful. */
  const blocking = issues.some((i) => i.severity === "error");
  const perf = useMemo(() => estimatePerf(input, est, config.performance), [input, est, config.performance]);
  const confidence = useMemo(() => estimateConfidence(config, s, input, est, perf, issues), [config, s, input, est, perf, issues]);
  const byContext = useMemo(() => {
    const steps = [...new Set([...CONTEXT_STEPS, ctx])].sort((a, b) => a - b);
    return steps.map((t) => ({ t, e: estimate({ ...input, contextTokens: t }) }));
  }, [input, ctx]);
  const command = launchCommand(input, est.tp, est.pp);

  // --- Options
  /** Formats that neither the card nor the engine knows (MLX formats on NVIDIA) are left out rather than greyed out. */
  const relevant = (map: "weightFormats" | "kvCacheFormats", selected: string) => (f: { id: string }) =>
    f.id === selected || f.id in gpu[map] || f.id in engine[map];
  const weightFormats = config.weightFormats.filter(relevant("weightFormats", s.wf));
  const kvFormats = config.kvCacheFormats.filter(relevant("kvCacheFormats", s.kf));
  const weightOptions: ChipOption[] = weightFormats.map((f) => {
    const sup = weightSupport(gpu, engine, f.id, lang);
    const official = model.officialWeightFormats.includes(f.id);
    const bits = f.id === model.nativeWeightFormat && model.nativeBitsPerParam ? model.nativeBitsPerParam : f.bitsPerParam;
    const mem = sup.memoryFormat && sup.memoryFormat !== f.id ? config.weightFormats.find((x) => x.id === sup.memoryFormat) : undefined;
    return {
      id: f.id,
      label: f.label,
      sub: mem ? t(`→ ${mem.label} en mémoire`, `→ ${mem.label} in memory`) : `${bits} bits${official ? t(" · officiel", " · official") : ""}`,
      level: sup.level,
      star: f.id === model.nativeWeightFormat,
      warn: model.weightFormatNotes[f.id] !== undefined,
      title: [f.description, sup.level !== "native" ? supportLevelLabel(sup.level, lang) : null, sup.note, model.weightFormatNotes[f.id]?.note].filter(Boolean).join("\n"),
    };
  });
  const kvOptions: ChipOption[] = kvFormats.map((f) => {
    const sup = kvSupport(gpu, engine, f.id, lang);
    return {
      id: f.id,
      label: f.label,
      sub: `${f.bytesPerElement * 8} bits`,
      level: sup.level,
      warn: model.kvFormatNotes[f.id] !== undefined,
      title: [f.description, sup.level !== "native" ? supportLevelLabel(sup.level, lang) : null, sup.note].filter(Boolean).join("\n"),
    };
  });
  const countOptions: ChipOption[] = gpuCountOptions(config, gpu, model, engine).map((n) => {
    const reasons: string[] = [];
    if (n > 1 && !gpu.interconnect.nvlink) reasons.push(t("pas de liaison GPU↔GPU dédiée", "no dedicated GPU↔GPU link"));
    if (n > gpu.maxGpusPerNode) reasons.push(t(`${Math.ceil(n / gpu.maxGpusPerNode)} nœuds`, `${Math.ceil(n / gpu.maxGpusPerNode)} nodes`));
    const sameDomain = gpu.interconnect.nvlink && n <= gpu.nvlinkDomain;
    return {
      id: String(n),
      label: String(n),
      warn: n > 1 && (!gpu.interconnect.nvlink || (n > gpu.maxGpusPerNode && !sameDomain)),
      title: [reasons.join(" · "), sameDomain && n > gpu.maxGpusPerNode ? t(`même domaine ${gpu.interconnect.fabric}`, `same ${gpu.interconnect.fabric} domain`) : ""].filter(Boolean).join(" — ") || undefined,
    };
  });
  const modeOptions: ChipOption[] = [
    { id: "tp-pp", label: "TP / PP", title: t("Tensor parallel dans un étage, pipeline parallel entre étages.", "Tensor parallel within a stage, pipeline parallel across stages.") },
    {
      id: "dp-ep",
      label: "DP-attention + EP",
      level: !dpAllowed(model, engine) ? "unsupported" : engine.features.dpAttention === "unverified" ? "unverified" : undefined,
      title: !isMoE(model)
        ? t("Réservé aux modèles MoE.", "MoE models only.")
        : engine.features.dpAttention === false
          ? t(`Indisponible dans ${engine.name}.`, `Unavailable in ${engine.name}.`)
          : t("Attention répliquée, requêtes réparties par GPU, experts en expert-parallel.", "Replicated attention, requests spread across GPUs, experts in expert parallel.") +
            (engine.features.dpAttention === "unverified" ? t(` Non vérifié dans ${engine.name}.`, ` Not verified in ${engine.name}.`) : ""),
    },
  ];
  const tpOptions: ChipOption[] = divisors(s.gpuCount).map((d) => {
    const offered = d === 1 || engine.features.tensorParallel !== false;
    const valid = offered && isValidTp(model, d);
    const crosses = d > maxTp(gpu);
    return {
      id: String(d),
      label: `TP ${d}`,
      sub: `PP ${s.gpuCount / d}`,
      level: valid ? undefined : "unsupported",
      warn: valid && (crosses || (d > 1 && !gpu.interconnect.nvlink)),
      title: !offered
        ? t(`Tensor parallel non supporté par ${engine.name}.`, `Tensor parallel not supported by ${engine.name}.`)
        : !valid
        ? t(`${model.attentionHeads} têtes d'attention / têtes KV non divisibles par ${d}`, `${model.attentionHeads} attention heads / KV heads not divisible by ${d}`)
        : crosses
          ? gpu.interconnect.nvlink
            ? t(`TP au-delà du domaine ${gpu.interconnect.fabric}`, `TP beyond the ${gpu.interconnect.fabric} domain`)
            : t("TP au-delà du domaine du serveur", "TP beyond the server")
          : d > 1 && !gpu.interconnect.nvlink
            ? t("TP via PCIe : lent", "TP over PCIe: slow")
            : undefined,
    };
  });
  const engineOptions: ChipOption[] = config.engines.map((e) => {
    // Selecting an engine that does not run on this card also switches the card: say which one.
    const target = compatibleGpu(config, e, gpu);
    const profile = e.confidence === "high" ? undefined : e.confidence === "medium" ? t("partiellement vérifié", "partially verified") : t("profil à compléter", "incomplete profile");
    return {
      id: e.id,
      label: e.name,
      sub: target && target.id !== gpu.id ? t(`carte → ${target.name}`, `card → ${target.name}`) : profile,
      level: target ? undefined : "unsupported",
      warn: e.confidence !== "high",
      title: [e.description, hardwareSupport(e, gpu, lang).note, ...e.notes].filter(Boolean).join("\n"),
    };
  });

  const limitationLine = (supports: { label: string; s: Support }[]) => {
    const pick = (l: Support["level"]) => supports.filter((x) => x.s.level === l).map((x) => x.label);
    const groups = [
      { items: pick("unsupported"), cls: "lim-un", icon: "✕", one: t("non supporté", "not supported"), many: t("non supportés", "not supported") },
      { items: pick("limited"), cls: "lim-lim", icon: "⚠", one: t("limité", "limited"), many: t("limités", "limited") },
      { items: pick("unverified"), cls: "lim-unv", icon: "?", one: t("non vérifié", "not verified"), many: t("non vérifiés", "not verified") },
    ].filter((g) => g.items.length);
    if (!groups.length) return null;
    return (
      <p className="hint">
        {gpu.name} · {engine.name}
        {t(" :", ":")}{" "}
        {groups.map((g, i) => (
          <span key={g.cls}>
            {i > 0 && " · "}
            <span className={g.cls}>
              {g.icon} {g.items.join(", ")} {g.items.length > 1 ? g.many : g.one}
            </span>
          </span>
        ))}
        <span className="muted">{t(" (survol pour le détail)", " (hover for details)")}</span>
      </p>
    );
  };

  const maxCtx = model.maxContextExtended ?? model.maxContext;
  const ov = est.memory.overhead;
  const replicated = est.kv.perRequestClusterBytes > est.kv.perRequestBytes * 1.001;
  const memGiB = s.memGiB ?? gpu.memoryGiB;
  const memorySource = gpu.vendor === "apple" ? "iogpu.wired_limit_mb" : `${gpu.vendor === "amd" ? "amd-smi" : "nvidia-smi"} MiB`;

  const exportJson = () => {
    const data = { generatedAt: new Date().toISOString(), url: window.location.href, ...buildReport(config, models, s, lang) };
    const blob = new Blob([JSON.stringify(data, null, 2)], { type: "application/json" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = `kv-${model.id}-${s.gpuCount}x${gpu.id}-${contextLabel(ctx)}.json`;
    a.click();
    URL.revokeObjectURL(a.href);
  };
  const copyLink = async () => {
    try {
      await navigator.clipboard.writeText(window.location.href);
      setLinkStatus("copied");
    } catch {
      setLinkStatus("failed");
    }
  };

  return (
    <div className="page">
      <header className="header">
        <div className="header-main">
          <h1>{t("Estimateur KV cache", "KV cache estimator")}</h1>
          <div className="segmented start-selector" role="group" aria-label={t("Point de départ", "Starting point")}>
            <button type="button" aria-pressed={!loadFirst} className={!loadFirst ? "on" : ""} onClick={() => workflow("hardware")}>{t("Quelle capacité sur mon matériel ?", "How much fits on my hardware?")}</button>
            <button type="button" aria-pressed={loadFirst} className={loadFirst ? "on" : ""} onClick={() => workflow("load")}>{t("Quel matériel pour mon besoin ?", "What hardware do I need?")}</button>
          </div>
        </div>
        <div className="header-side">
          <p className="config-counts">
            {config.models.length} {t("modèles", "models")}
            {imported.length ? ` + ${imported.length} ${t(`importé${imported.length > 1 ? "s" : ""}`, "imported")}` : ""} · {config.gpus.length} GPUs ·{" "}
            {config.engines.length} {t("moteurs", "engines")}
          </p>
          <PrefsToggles />
        </div>
      </header>

      <main className={`layout${loadFirst ? " load-first" : ""}`}>
        {/* ------------------------------------------------ Parameters */}
        <section className="panel form" id="settings" tabIndex={-1} aria-label={t("Paramètres", "Settings")}>
          <div className="field">
            <div className="row-between">
              <strong>{t("Modèle", "Model")}</strong>
              <button type="button" className="link" onClick={() => openTab("import")}>{t("Importer un modèle", "Import a model")}</button>
            </div>
            <ModelCombobox models={models} value={model.id} onChange={setModel} />
            <ModelCard model={model} />
          </div>

          {loadFirst && <>
            <SizingFields input={input} scenario={s} onUpdate={update} />
            <ContextInput model={model} value={ctx} flag={engine.flags.maxModelLen} onChange={(v) => update({ ctx: v })} />
          </>}
          <details key={s.start} className="hardware-settings" open={!loadFirst}>
            <summary className="field-label">{loadFirst ? t("Instance de référence", "Reference instance") : t("Matériel", "Hardware")} · {s.gpuCount} × {gpu.name}</summary>
          <div className="hardware-fields">
          <div className="field">
            <GpuPicker gpus={config.gpus} engine={engine} value={s.gpuId} onChange={setGpu} />
            {gpu.notes.length > 0 && (
              <ul className="gpu-notes">
                {gpu.notes.map((n) => (
                  <li key={n}>{n}</li>
                ))}
              </ul>
            )}
          </div>

          <div className="field">
            <label className="field-label">
              {t("Nombre de cartes", "Number of cards")} <strong className="value">{s.gpuCount}</strong>
              <span className="muted">
                {" "}
                · {fmt.bytes(memGiB * GIB * s.gpuCount)} {t("au total", "in total")}
              </span>
            </label>
            <ChipGroup
              label={t("Nombre de cartes", "Number of cards")}
              options={countOptions}
              value={String(s.gpuCount)}
              onChange={(v) => update({ gpuCount: Number(v), tp: defaultTp(model, gpu, Number(v), engine) })}
              className="count"
            />
            {s.gpuCount > 1 && (
              <>
                <label className="field-label sub">{t("Parallélisme", "Parallelism")}</label>
                <ChipGroup label={t("Parallélisme", "Parallelism")} options={modeOptions} value={s.mode} onChange={(v) => update({ mode: v as ParallelMode })} />
                {s.mode === "tp-pp" && (
                  <ChipGroup label={t("Degré de TP", "TP degree")} options={tpOptions} value={String(s.tp)} onChange={(v) => update({ tp: Number(v) })} className="count" />
                )}
              </>
            )}
            <p className={`hint ${gpu.interconnect.nvlink ? "" : "lim-lim"}`}>
              {t("Interconnexion : ", "Interconnect: ")}
              {gpu.interconnect.label}
              {gpu.nvlinkDomain > 8 && t(` · ${gpu.maxGpusPerNode} GPUs par tray`, ` · ${gpu.maxGpusPerNode} GPUs per tray`)}
            </p>
          </div>

          </div>
          </details>
          <div className="field">
            <div className="field-label">{t("Moteur d'inférence", "Inference engine")}
              {engine.description && <HelpTip label={t("Description du moteur", "Engine description")}>{engine.description}</HelpTip>}
            </div>
            <ChipGroup label={t("Moteur", "Engine")} options={engineOptions} value={s.engineId} onChange={setEngine} />
            <EngineCapabilities engine={engine} />
          </div>

          <div className="field">
            <div className="field-label">{t("Format des poids", "Weight format")}
              <HelpTip label={t("Légende des formats", "Format legend")}>
                {t("★ format natif du modèle · « officiel » : checkpoint publié par l'éditeur", "★ native model format · “official”: checkpoint published by the vendor")}
              </HelpTip>
            </div>
            <ChipGroup label={t("Format des poids", "Weight format")} options={weightOptions} value={s.wf} onChange={(v) => update({ wf: v })} />
            {limitationLine(weightFormats.map((f) => ({ label: f.label, s: weightSupport(gpu, engine, f.id, lang) })))}
          </div>

          <div className="field">
            <label className="field-label">{t("Format du KV cache", "KV cache format")}</label>
            <ChipGroup label={t("Format du KV cache", "KV cache format")} options={kvOptions} value={s.kf} onChange={(v) => update({ kf: v })} />
            {limitationLine(kvFormats.map((f) => ({ label: f.label, s: kvSupport(gpu, engine, f.id, lang) })))}
          </div>

          {!loadFirst && <ContextInput model={model} value={ctx} flag={engine.flags.maxModelLen} onChange={(v) => update({ ctx: v })} />}

          <details className="field advanced" open={s.memGiB !== undefined || s.offloadGiB > 0 || s.batchedTokens !== undefined || s.overheadGiB !== undefined}>
            <summary className="field-label">{t(`Options avancées · réserve ${s.reservePct} %`, `Advanced options · reserve ${s.reservePct}%`)}</summary>
          <div className="advanced-fields">
          <div className="field">
            <label className="field-label" htmlFor="reserve">
              {t("Réserve hors moteur par GPU", "Reserve outside the engine per GPU")} <strong className="value">{t(`${s.reservePct} %`, `${s.reservePct}%`)}</strong>
              <span className="muted"> ({fmt.bytes(est.memory.reservePerGpuBytes)})</span>
            </label>
            <input id="reserve" type="range" min={0} max={50} step={1} value={s.reservePct} onChange={(e) => update({ reservePct: Number(e.target.value) })} />
            <p className="hint">
              {engine.memory.reserveFromFree
                ? t("Part de la mémoire libre, après poids et activations, que le moteur ne donne pas au KV.", "Share of the free memory, after weights and activations, that the engine does not give to the KV.")
                : gpu.unifiedMemory
                ? t("Marge sous la limite GPU de macOS : croissance des tampons, fragmentation. La mémoire du système est déjà déduite.", "Margin below the macOS GPU limit: buffer growth, fragmentation. System memory is already deducted.")
                : ov.inBudget
                ? t("Mémoire laissée hors du moteur : contexte CUDA, autres processus, fragmentation.", "Memory left outside the engine: CUDA context, other processes, fragmentation.")
                : t("Mémoire hors de la fraction statique du moteur : activations, graphes CUDA, contexte CUDA.", "Memory outside the engine's static fraction: activations, CUDA graphs, CUDA context.")}
              {engine.flags.memoryUtilization && (
                <>
                  {" "}
                  {t("Équivaut à", "Equivalent to")} <code>{engine.flags.memoryUtilization} {(1 - s.reservePct / 100).toFixed(2)}</code>.
                </>
              )}
            </p>
            <p className={`hint${!ov.inBudget && ov.totalBytes > est.memory.reservePerGpuBytes ? " lim-lim" : ""}`}>
              {t("Activations et runtime", "Activations and runtime")} <strong>{fmt.bytes(ov.totalBytes)}</strong>
              {ov.overridden
                ? t(" (valeur saisie)", " (entered value)")
                : t(
                    ` (pic d'activations ${fmt.bytes(ov.activationBytes)} pour ${fmt.int(ov.batchedTokens)} tokens par étape, logits ${fmt.bytes(ov.samplerBytes)}, fixe ${fmt.bytes(ov.fixedBytes)})`,
                    ` (activation peak ${fmt.bytes(ov.activationBytes)} for ${fmt.int(ov.batchedTokens)} tokens per step, logits ${fmt.bytes(ov.samplerBytes)}, fixed ${fmt.bytes(ov.fixedBytes)})`,
                  )}
              {ov.inBudget
                ? engine.flags.memoryUtilization
                  ? t(`, pris dans la fraction de ${engine.name}.`, `, taken from ${engine.name}'s fraction.`)
                  : t(", déduits avant le KV.", ", deducted before the KV cache.")
                : t(", à couvrir par la réserve.", ", to be covered by the reserve.")}
            </p>
          </div>

            <label className="inline-form">
              <span>{t("Mémoire visible par GPU", "Visible memory per GPU")}</span>
              <NumberField value={s.memGiB}
                placeholder={String(gpu.memoryGiB)}
                onCommit={(memGiB: number | undefined) => update({ memGiB })} />
              <span className="muted">{t(`Gio (${memorySource} ÷ 1024)`, `GiB (${memorySource} ÷ 1024)`)}</span>
            </label>
            {gpu.unifiedMemory && (
              <p className="hint">
                {t(
                  `${gpu.unifiedMemory.totalGiB} Gio partagés avec le CPU. Limite GPU par défaut de macOS ≈ ${fmt.num(gpu.memoryGiB)} Gio ; au plus ${gpu.unifiedMemory.totalGiB - gpu.unifiedMemory.systemReserveGiB} Gio ici, le reste étant gardé pour le système.`,
                  `${gpu.unifiedMemory.totalGiB} GiB shared with the CPU. Default macOS GPU limit ≈ ${fmt.num(gpu.memoryGiB)} GiB; at most ${gpu.unifiedMemory.totalGiB - gpu.unifiedMemory.systemReserveGiB} GiB here, the rest being kept for the system.`,
                )}
              </p>
            )}
            <label className="inline-form">
              <span>{t("Tokens par étape", "Tokens per step")}</span>
              <NumberField integer value={s.batchedTokens}
                placeholder={String(runtimeDefaults(engine, gpu, s.memGiB, s.kf).maxNumBatchedTokens)}
                onCommit={(batchedTokens: number | undefined) => update({ batchedTokens })} />
              <span className="muted">{engine.flags.maxNumBatchedTokens ?? t("prefill fractionné", "chunked prefill")}</span>
            </label>
            <label className="inline-form">
              <span>{t("Activations et runtime par GPU", "Activations and runtime per GPU")}</span>
              <NumberField allowZero value={s.overheadGiB}
                placeholder={(est.memory.overhead.overridden ? 0 : est.memory.overhead.totalBytes / GIB).toFixed(1)}
                onCommit={(overheadGiB: number | undefined) => update({ overheadGiB })} />
              <span className="muted">{t("Gio par GPU (remplace l'estimation)", "GiB per GPU (replaces the estimate)")}</span>
            </label>
            <label className="inline-form">
              <span>{t("Offload KV vers la RAM CPU", "KV offload to CPU RAM")}</span>
              <NumberField allowZero value={s.offloadGiB || undefined} placeholder="0"
                onCommit={(v: number | undefined) => update({ offloadGiB: v ?? 0 })} />
              <span className="muted">{t("Gio par GPU", "GiB per GPU")}</span>
            </label>
            {gpu.hostMemoryGiBPerGpu > 0 && s.offloadGiB !== gpu.hostMemoryGiBPerGpu && (
              <button type="button" className="link" onClick={() => update({ offloadGiB: gpu.hostMemoryGiBPerGpu })}>
                {t(`Utiliser la mémoire Grace (${fmt.int(gpu.hostMemoryGiBPerGpu)} Gio par GPU)`, `Use Grace memory (${fmt.int(gpu.hostMemoryGiBPerGpu)} GiB per GPU)`)}
              </button>
            )}
            {engine.features.kvOffload === false && (
              <p className="hint lim-lim">{t(`Offload non disponible dans ${engine.name}.`, `Offload unavailable in ${engine.name}.`)}</p>
            )}
            {engine.features.kvOffload === "unverified" && (
              <p className="hint lim-unv">{t(`Offload non vérifié dans ${engine.name}.`, `Offload not verified in ${engine.name}.`)}</p>
            )}
            <p className="hint">
              {t(`Lien CPU↔GPU : ${gpu.hostLinkLabel} (${gpu.hostLinkGBs} Go/s).`, `CPU↔GPU link: ${gpu.hostLinkLabel} (${gpu.hostLinkGBs} GB/s).`)}{" "}
              {engine.flags.kvOffload && t(`Option : ${engine.flags.kvOffload}.`, `Option: ${engine.flags.kvOffload}.`)}
            </p>
          </div>
          </details>
          <button type="button" className="btn primary" onClick={() => loadFirst ? openTab("sizing") : focusSection("results-kpis")}>
            {loadFirst ? t("Voir les plans", "View plans") : t("Voir la capacité", "View capacity")}
          </button>
        </section>

        {/* ------------------------------------------------ Results */}
        <section className="results" aria-label={t("Résultats", "Results")}>
          <ResultSummary fits={est.fitsOneRequest} blocking={blocking} capacity={est}
            tokPerSec={perf.single.tokPerSecPerSession} pricePerGpu={s.priceUsd ?? gpu.priceUsdPerHour} gpuCount={s.gpuCount}
            loadFirst={loadFirst} onShowPlans={() => openTab("sizing")} />
          <div className="row-between results-heading">
            <h2>{loadFirst ? t("Dimensionnement", "Sizing") : t("Capacité par instance", "Capacity per instance")}</h2>
            <div className="toolbar">
              <button type="button" className="btn edit-settings" onClick={() => focusSection("settings")}>{t("Paramètres", "Settings")}</button>
              <button type="button" className="btn" onClick={() => openTab("compare")}>{t("Comparer", "Compare")} ({pinned.length}/6)</button>
              <button type="button" className="btn" onClick={pin} disabled={pinned.length >= 6} title={t("Ajouter à la comparaison", "Add to the comparison")}>
                📌 {t("Épingler", "Pin")}
              </button>
              <button type="button" className="btn" onClick={copyLink}>
                {linkStatus === "copied" ? t("✓ Lien copié", "✓ Link copied") : t("🔗 Copier le lien", "🔗 Copy link")}
              </button>
              <button type="button" className="btn" onClick={exportJson}>
                ⬇ Export JSON
              </button>
            </div>
          </div>
          {linkStatus === "failed" && <p role="alert" className="error-box">{t("Copie impossible. Copiez le lien dans la barre d’adresse.", "Copy failed. Copy the link from the address bar.")}</p>}
          {imported.some((m) => m.id === s.modelId) && <p className="hint">{t("Modèle local. Pour ouvrir ce lien ailleurs, ajoutez aussi le modèle au catalogue.", "Local model. To open this link elsewhere, add the model to the catalogue too.")}</p>}
          {loadFirst && <IssuesPanel issues={[]} notices={notices.map((n) => n[lang])} />}
          {!loadFirst && <>
          <div className="kpis" id="results-kpis" tabIndex={-1} aria-label={t("Indicateurs", "Indicators")}>
            <Kpi
              title={t("Poids du modèle", "Model weights")}
              value={fmt.bytes(est.weights.totalBytes)}
              sub={[
                input.memoryWeightFormat && input.memoryWeightFormat.id !== wf.id
                  ? t(`fichier ${wf.label} → ${input.memoryWeightFormat.label} en VRAM`, `${wf.label} file → ${input.memoryWeightFormat.label} in VRAM`)
                  : null,
                s.gpuCount > 1
                  ? t(`${fmt.bytes(est.weights.perGpuBytes)} par GPU`, `${fmt.bytes(est.weights.perGpuBytes)} per GPU`)
                  : t(`${wf.label} · ${fmt.params(model.paramsB)} paramètres`, `${wf.label} · ${fmt.params(model.paramsB)} parameters`),
              ]
                .filter(Boolean)
                .join(" · ")}
              tone={est.fitsWeights ? undefined : "bad"}
            />
            <Kpi
              title={t("KV par requête", "KV per request")}
              value={fmt.bytes(est.kv.perRequestBytes)}
              sub={
                replicated
                  ? t(`${fmt.bytes(est.kv.perRequestClusterBytes)} réels (réplication)`, `${fmt.bytes(est.kv.perRequestClusterBytes)} actual (replication)`)
                  : `${contextLabel(ctx)} tokens · ${kf.label}`
              }
              tone={replicated ? "warn" : undefined}
            />
            <Kpi
              title={t("Modèle + 1 KV", "Model + 1 KV")}
              value={fmt.bytes(est.physicalOneRequestBytes)}
              sub={[
                est.physicalOneRequestBytes > est.modelPlusOneKvBytes * 1.001
                  ? t(`occupation réelle · somme logique ${fmt.bytes(est.modelPlusOneKvBytes)}`, `actual footprint · logical sum ${fmt.bytes(est.modelPlusOneKvBytes)}`)
                  : null,
                blocking
                  ? t(
                      `capacité mémoire théorique (${est.fitsOneRequest ? "tiendrait" : "ne tient pas"}) — configuration invalide`,
                      `theoretical memory capacity (${est.fitsOneRequest ? "would fit" : "does not fit"}) — invalid configuration`,
                    )
                  : `${est.fitsOneRequest ? t("✓ tient", "✓ fits") : t("✕ ne tient pas", "✕ does not fit")} (${
                      s.gpuCount > 1
                        ? `${t("GPU le plus chargé : ", "most loaded GPU: ")}${fmt.bytes(est.weights.perGpuBytes + est.kv.perRequestPerGpuBytes)} / ${fmt.bytes(est.memory.usablePerGpuBytes)}`
                        : `${fmt.bytes(est.memory.usablePerGpuBytes)} ${t("utilisables", "usable")}`
                    })`,
              ]
                .filter(Boolean)
                .join(" · ")}
              tone={blocking || !est.fitsOneRequest ? "bad" : "good"}
            />
            <Kpi
              title={t("KV total disponible", "Total available KV")}
              value={fmt.bytes(est.memory.freeForKvTotalBytes)}
              big={`${fmt.int(est.activeSessions)} ${est.activeSessions === 1 ? t("session active", "active session") : t("sessions actives", "active sessions")}${blocking ? t(" (théorique)", " (theoretical)") : ""}`}
              sub={[
                blocking ? t("configuration invalide", "invalid configuration") : null,
                t(`plafond du moteur ${fmt.int(est.schedulerLimit)}`, `scheduler limit ${fmt.int(est.schedulerLimit)}`),
                est.memory.kvBudgetTotalBytes < est.memory.freeForKvTotalBytes * 0.999
                  ? t(
                      `mémoire libre physique · budget prudent ${fmt.bytes(est.memory.kvBudgetTotalBytes)} (GPU le plus chargé × ${s.gpuCount})`,
                      `physical free memory · conservative budget ${fmt.bytes(est.memory.kvBudgetTotalBytes)} (most loaded GPU × ${s.gpuCount})`,
                    )
                  : null,
                est.sessions > 0
                  ? t(
                      `${fmt.int(est.sessions)} en mémoire KV à ${contextLabel(ctx)} (≈ ${fmt.tokens(est.sessions * ctx)} tokens)`,
                      `${fmt.int(est.sessions)} KV-resident at ${contextLabel(ctx)} (≈ ${fmt.tokens(est.sessions * ctx)} tokens)`,
                    ) + (est.offload.parkedSessions ? t(` · +${fmt.int(est.offload.parkedSessions)} en RAM CPU`, ` · +${fmt.int(est.offload.parkedSessions)} in CPU RAM`) : "")
                  : t("aucune session complète", "no complete session"),
              ]
                .filter(Boolean)
                .join(" · ")}
              tone={blocking || est.sessions === 0 ? "bad" : "good"}
            />
          </div>

          <button type="button" className="perf-strip" onClick={() => openTab("perf")} title={t("Voir le détail du débit", "See the throughput details")}>
            <span>
              ⚡ {t("Débit estimé", "Estimated throughput")}
              {blocking ? t(" (théorique, configuration invalide)", " (theoretical, invalid configuration)") : ""}
              {t(" : ", ": ")}
              <strong>{fmt.rate(perf.single.tokPerSecPerSession)}</strong> {t("pour 1 session", "for 1 session")}
            </span>
            {perf.full && (
              <span>
                · <strong>{fmt.rate(perf.full.tokPerSecTotal)}</strong> {t("agrégés à pleine charge", "aggregate at full load")}
              </span>
            )}
            <span>
              · prefill {contextLabel(ctx)} ≈ <strong>{fmt.duration(perf.prefillSeconds)}</strong>
            </span>
          </button>

          <MemoryBar est={est} gpuCount={s.gpuCount} />

          <IssuesPanel issues={issues} notices={notices.map((n) => n[lang])} onFindMinimum={() => {
            update({ sizingObjective: "sessions", targetSessions: 1, strategy: "cost", group: "all" });
            setSizingReset((n) => n + 1);
            openTab("sizing");
          }} />
          </>}

          <ConfidencePanel data={confidence} />

          <div className="panel" id="sizing-panel">
            <div className="tabs" role="tablist" aria-label={t("Vues", "Views")}
              onKeyDown={(e) => {
                const index = TABS.findIndex((x) => x.id === tab);
                const next = { ArrowRight: index + 1, ArrowLeft: index - 1, Home: 0, End: TABS.length - 1 }[e.key];
                if (next === undefined) return;
                e.preventDefault();
                const id = TABS[(next + TABS.length) % TABS.length].id;
                selectTab(id);
                document.getElementById(`tab-${id}`)?.focus();
              }}>
              {TABS.map((x) => (
                <button key={x.id} type="button" role="tab" id={`tab-${x.id}`} aria-controls="view" tabIndex={tab === x.id ? 0 : -1} aria-selected={tab === x.id} className={`tab${tab === x.id ? " active" : ""}`} onClick={() => selectTab(x.id)}>
                  {x[lang]}
                  {x.id === "compare" && pinned.length > 0 && <span className="badge">{pinned.length}</span>}
                </button>
              ))}
            </div>
            <div className="tab-body" id="view" role="tabpanel" tabIndex={0} aria-labelledby={`tab-${tab}`}>
              {loadFirst && (tab === "detail" || tab === "perf") && <h3>{t("Instance de référence", "Reference instance")} · {s.gpuCount} × {gpu.name}</h3>}
              {tab === "detail" && (
                <>
                  <KvBreakdown est={est} ctx={ctx} gpuCount={s.gpuCount} />
                  <SessionsChart rows={byContext} current={ctx} maxNative={model.maxContext} maxExt={maxCtx} onPick={(t) => update({ ctx: t })} />
                  {command && (
                    <>
                      <h3>
                        {t("Commande indicative", "Indicative command")}
                        {command.matchesScenario ? "" : t(" (checkpoint à fournir)", " (checkpoint to supply)")}
                      </h3>
                      <pre className="yaml">{command.text}</pre>
                    </>
                  )}
                  {engine.notes.length > 0 && (
                    <ul className="gpu-notes">
                      {engine.notes.map((n) => (
                        <li key={n}>{n}</li>
                      ))}
                    </ul>
                  )}
                </>
              )}
              {tab === "perf" && <PerfPanel input={input} est={est} perf={config.performance} />}
              {tab === "sizing" && <SizingPanel key={sizingReset} config={config} input={input} scenario={s}
                onUpdate={update} onApply={applySizing} loadFirst={loadFirst} />}
              {tab === "compare" && (
                <ComparePanel config={config} models={models} current={s} pinned={pinned} onPin={pin} onRemove={unpin} onLoad={loadScenario} />
              )}
              {tab === "import" && (
                <ImportPanel existingIds={new Set(models.map((m) => m.id))} imported={importedModels} onAdd={addImported} onClear={clearImported}
                  onResume={() => {
                    selectTab(loadFirst ? "sizing" : "detail");
                    focusSection(loadFirst ? "tab-sizing" : "results-kpis");
                  }} />
              )}
            </div>
          </div>

          {loadFirst && issues.length > 0 && <div>
            <h3>{t("Instance de référence", "Reference instance")} · {s.gpuCount} × {gpu.name}</h3>
            <IssuesPanel issues={issues} notices={[]} />
          </div>}
          <details className="panel assumptions">
            <summary>{t("Hypothèses de calcul", "Calculation assumptions")}</summary>
            <ul>
              {ASSUMPTIONS.map((a) => (
                <li key={a.en}>{a[lang]}</li>
              ))}
            </ul>
            <h3>{t("Non modélisé", "Not modelled")}</h3>
            <ul className="unmodelled">
              {UNMODELLED[lang].map((u) => (
                <li key={u}>{u}</li>
              ))}
            </ul>
          </details>
        </section>
      </main>
    </div>
  );
}

const ASSUMPTIONS: Notice[] = [
  notice(
    "Poids = paramètres × bits effectifs du format (échelles incluses). Embeddings, lm_head et encodeur vision restent en 16 bits si on quantifie.",
    "Weights = parameters × effective bits of the format (scales included). Embeddings, lm_head and the vision encoder stay at 16 bits when quantizing.",
  ),
  notice(
    "KV GQA = couches × têtes KV × (dim K + dim V) × octets × tokens. Fenêtres glissantes plafonnées à la fenêtre si le moteur le gère.",
    "GQA KV = layers × KV heads × (K dim + V dim) × bytes × tokens. Sliding windows capped at the window if the engine supports it.",
  ),
  notice(
    "MLA = couches × (rang latent + dim RoPE) × octets × tokens (+ indexeur DSA en FP8), sans facteur 2.",
    "MLA = layers × (latent rank + RoPE dim) × bytes × tokens (+ DSA indexer in FP8), without the factor of 2.",
  ),
  notice(
    "Attention compressée (DeepSeek V4) = couches × dim × octets × (tokens / ratio + fenêtre), K = V, + indexeur par entrée compressée.",
    "Compressed attention (DeepSeek V4) = layers × dim × bytes × (tokens / ratio + window), K = V, + indexer per compressed entry.",
  ),
  notice(
    "Couches linéaires (Mamba, DeltaNet, KDA) : état SSM + convolution fixes par requête, en FP32 si le modèle l'impose.",
    "Linear layers (Mamba, DeltaNet, KDA): fixed SSM + convolution state per request, in FP32 if the model requires it.",
  ),
  notice(
    "TP : têtes KV réparties, répliquées si TP > têtes KV ; latent MLA copié sur chaque rang. PP : couches réparties sans duplication.",
    "TP: KV heads sharded, replicated if TP > KV heads; MLA latent copied on every rank. PP: layers distributed without duplication.",
  ),
  notice(
    "DP-attention + EP : attention répliquée sur chaque GPU, experts répartis, chaque requête sur un seul GPU.",
    "DP-attention + EP: attention replicated on every GPU, experts sharded, each request on a single GPU.",
  ),
  notice(
    "Mémoire du moteur = mémoire visible − réserve. vLLM y prend aussi le pic d'activations (tokens par étape × largeur MLP estimée), les logits de l'échantillonneur et un fixe runtime ; SGLang les prend dans la réserve. TensorRT-LLM applique sa réserve à ce qui reste libre après poids et activations.",
    "Engine memory = visible memory − reserve. vLLM also takes the activation peak (tokens per step × estimated MLP width), sampler logits and a fixed runtime amount from it; SGLang takes them from the reserve. TensorRT-LLM applies its reserve to what weights and activations leave free.",
  ),
  notice(
    "La mémoire KV détermine combien de sessions peuvent résider au contexte choisi. Le moteur limite les sessions actives à maxNumSeqs par instance, ou par GPU en DP-attention. L'objectif Charge et latence du dimensionnement utilise la longueur moyenne des requêtes.",
    "KV memory determines how many sessions can reside at the selected context. The scheduler caps active sessions at maxNumSeqs per instance, or per GPU with DP-attention. The Load and latency sizing objective uses the average request length.",
  ),
  notice(
    "Offload CPU : le KV déchargé ne sert qu'aux sessions en attente ou préemptées, il n'augmente pas la concurrence de décodage.",
    "CPU offload: offloaded KV only serves waiting or preempted sessions; it does not increase decoding concurrency.",
  ),
  notice(
    "Débit : modèle au premier ordre (bande passante, MFU, latences), à calibrer avec des mesures.",
    "Throughput: first-order model (bandwidth, MFU, latencies), to be calibrated with measurements.",
  ),
  notice(
    "Apple Silicon : un Mac compte pour un GPU. Sa mémoire est la limite Metal par défaut (≈ 74 % de la mémoire unifiée), et le calcul équivalent est déduit de prefills mesurés.",
    "Apple Silicon: one Mac counts as one GPU. Its memory is the default Metal limit (≈ 74% of unified memory), and its equivalent compute is derived from measured prefills.",
  ),
  notice(
    "1 Gio = 2³⁰ octets. Mémoire GPU vue par le driver, modifiable dans les options avancées.",
    "1 GiB = 2³⁰ bytes. GPU memory as seen by the driver, adjustable in the advanced options.",
  ),
];

const CAPABILITY_LABELS: Record<keyof EngineSpec["features"], Notice> = {
  kvPaging: notice("KV paginé (PagedAttention)", "Paged KV (PagedAttention)"),
  kvPoolPreallocated: notice("Pool KV préalloué au démarrage", "KV pool preallocated at startup"),
  prefixCaching: notice("Prefix caching", "Prefix caching"),
  continuousBatching: notice("Continuous batching", "Continuous batching"),
  slidingWindowAttention: notice("Attention glissante (noyaux)", "Sliding-window attention (kernels)"),
  slidingWindowFreesBlocks: notice("Libération des blocs hors fenêtre", "Freeing of blocks outside the window"),
  tensorParallel: notice("Tensor parallel", "Tensor parallel"),
  pipelineParallel: notice("Pipeline parallel", "Pipeline parallel"),
  dpAttention: notice("DP-attention + EP", "DP-attention + EP"),
  kvOffload: notice("Offload du KV en RAM CPU", "KV offload to CPU RAM"),
  disaggregation: notice("Prefill et décodage séparés (P/D)", "Separate prefill and decode (P/D)"),
};

function EngineCapabilities({ engine }: { engine: EngineSpec }) {
  const { lang, t } = usePrefs();
  const entries = Object.entries(engine.features) as [keyof EngineSpec["features"], EngineSpec["features"][keyof EngineSpec["features"]]][];
  return (
    <details className="engine-caps">
      <summary className="hint">
        {t(`Capacités de ${engine.name}`, `${engine.name} capabilities`)}
        {engine.version ? ` (${engine.version})` : ""}
        {t(" : ", ": ")}
        {entries.filter(([, v]) => v === true).length} {t("oui", "yes")} · {entries.filter(([, v]) => v === false).length} {t("non", "no")} ·{" "}
        {entries.filter(([, v]) => v === "unverified").length} {t("non vérifiées", "not verified")}
      </summary>
      <table className="caps">
        <tbody>
          {entries.map(([k, v]) => (
            <tr key={k}>
              <td>
                <span className={v === true ? "cap-yes" : v === false ? "cap-no" : "cap-unv"}>{v === true ? "✓" : v === false ? "✕" : "?"}</span> {CAPABILITY_LABELS[k][lang]}
              </td>
              <td className="muted">{engine.featureNotes[k] ?? (v === "unverified" ? t("Non vérifié : aucune source.", "Not verified: no source.") : "")}</td>
            </tr>
          ))}
        </tbody>
      </table>
      {engine.sources.length > 0 && (
        <p className="hint sources">
          Sources{t(" :", ":")}{" "}
          {engine.sources.map((src, i) => (
            <span key={src.url}>
              {i > 0 && " · "}
              <a href={src.url} target="_blank" rel="noreferrer">
                {src.label}
              </a>
            </span>
          ))}
        </p>
      )}
    </details>
  );
}
