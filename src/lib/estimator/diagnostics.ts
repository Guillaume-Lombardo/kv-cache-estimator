import type { LayerGroup, WeightFormat } from "../config-schema";
import { tr, type Translate } from "../i18n";
import { contextLabel, windowLabel } from "./context";
import { decoderLayers, isMoE } from "./model";
import { hardwareSupport, kvSupport, slidingWindowSaves, supportLevelLabel, weightSupport } from "./support";
import { GIB, type Estimate, type EstimateInput, type Issue, type Severity } from "./types";
import { effectiveBits, weightBytes } from "./weights";

interface DiagnosticContext {
  input: EstimateInput;
  est: Estimate;
  t: Translate;
  gibText: (bytes: number) => string;
  out: Issue[];
}

/** List limitations and warnings for a configuration, in input.lang. */
export function collectIssues(input: EstimateInput, est: Estimate, weightFormats: WeightFormat[]): Issue[] {
  const lang = input.lang ?? "fr";
  const t = tr(lang);
  const gibText = (b: number) =>
    b >= GIB ? `${(b / GIB).toFixed(1).replace(".", t(",", "."))} ${t("Gio", "GiB")}` : `${Math.round(b / 1024 ** 2)} ${t("Mio", "MiB")}`;
  const out: Issue[] = [];
  const context = { input, est, t, gibText, out };

  // Insertion order breaks ties after deduplication and severity sorting.
  checkCapacity(context);
  checkEngine(context);
  checkFormats(context, weightFormats);
  checkContext(context);
  checkInterconnect(context);
  checkParallelism(context);
  checkOffload(context);

  const m = input.model;
  if (m.confidence !== "high")
    out.push({
      code: "model-architecture-confidence",
      severity: m.confidence === "low" ? "warning" : "info",
      title: t(
        `Architecture de ${m.name} à vérifier (fiabilité ${m.confidence === "low" ? "faible" : "moyenne"})`,
        `${m.name} architecture to be checked (${m.confidence} confidence)`,
      ),
      detail: t(
        `Comparez avec le config.json${m.source ? ` de ${m.source}` : ""} (pnpm run import-model) et corrigez le fichier de configuration si besoin.`,
        `Compare with the config.json${m.source ? ` of ${m.source}` : ""} (pnpm run import-model) and fix the configuration file if needed.`,
      ),
    });

  const order: Record<Severity, number> = { error: 0, warning: 1, info: 2 };
  const seen = new Set<string>();
  return out
    .filter((i) => !seen.has(i.title) && seen.add(i.title))
    .sort((a, b) => order[a.severity] - order[b.severity]);
}

function checkCapacity({ input, est, t, gibText, out }: DiagnosticContext): void {
  const { engine } = input;
  if (!est.fitsWeights) {
    out.push({
      code: "weights-do-not-fit",
      severity: "error",
      title: t("Les poids ne tiennent pas en mémoire", "The weights do not fit in memory"),
      detail: t(
        `${gibText(est.weights.perGpuBytes)} de poids par GPU pour ${gibText(est.memory.usablePerGpuBytes)} utilisables${est.memory.overhead.inBudget ? ` (après ${gibText(est.memory.overhead.totalBytes)} d'activations et de runtime)` : ""}. Ajoutez des GPUs, quantifiez davantage ou réduisez la réserve.`,
        `${gibText(est.weights.perGpuBytes)} of weights per GPU for ${gibText(est.memory.usablePerGpuBytes)} usable${est.memory.overhead.inBudget ? ` (after ${gibText(est.memory.overhead.totalBytes)} of activations and runtime)` : ""}. Add GPUs, quantize further or reduce the reserve.`,
      ),
    });
  } else if (est.sessions < 1) {
    out.push({
      code: "no-room-for-one-request",
      severity: "error",
      title: t("Pas assez de mémoire pour une seule requête à ce contexte", "Not enough memory for a single request at this context"),
      detail: t(
        `Il reste ${gibText(est.memory.freeForKvPerGpuBytes)} par GPU, et une requête en demande ${gibText(est.kv.perRequestPerGpuBytes)} par GPU.`,
        `${gibText(est.memory.freeForKvPerGpuBytes)} per GPU remain, and one request needs ${gibText(est.kv.perRequestPerGpuBytes)} per GPU.`,
      ),
    });
  }
  const ov = est.memory.overhead;
  if (!ov.inBudget && ov.totalBytes > est.memory.reservePerGpuBytes)
    out.push({
      code: "reserve-below-overhead",
      severity: "error",
      title: t("Réserve inférieure aux activations estimées", "Reserve below the estimated activations"),
      detail: t(
        `${engine.name} prend activations et graphes CUDA hors de sa fraction mémoire : ${gibText(ov.totalBytes)} estimés pour ${gibText(est.memory.reservePerGpuBytes)} de réserve. Risque de manque de mémoire en charge : augmentez la réserve ou réduisez les tokens par étape.`,
        `${engine.name} takes activations and CUDA graphs outside its memory fraction: ${gibText(ov.totalBytes)} estimated for a ${gibText(est.memory.reservePerGpuBytes)} reserve. Out-of-memory risk under load: increase the reserve or reduce the tokens per step.`,
      ),
    });
}

/** Apple Silicon: the memory entered must stay within what macOS lets the GPU wire. */
function checkUnifiedMemory({ input, t, out }: DiagnosticContext): void {
  const { gpu, memoryGiBOverride: memory } = input;
  const unified = gpu.unifiedMemory;
  if (!unified || memory === undefined || memory <= gpu.memoryGiB) return;
  const max = unified.totalGiB - unified.systemReserveGiB;
  if (memory > max)
    out.push({
      code: "unified-memory-exceeded",
      severity: "error",
      title: t(`Mémoire GPU impossible sur ${gpu.name}`, `GPU memory impossible on ${gpu.name}`),
      detail: t(
        `${memory} Gio demandés pour ${unified.totalGiB} Gio partagés avec le CPU. Le calcul garde au moins ${unified.systemReserveGiB} Gio pour macOS et les applications : ${max} Gio au plus.`,
        `${memory} GiB requested out of ${unified.totalGiB} GiB shared with the CPU. The calculation keeps at least ${unified.systemReserveGiB} GiB for macOS and applications: ${max} GiB at most.`,
      ),
    });
  else
    out.push({
      code: "unified-memory-limit-raised",
      severity: "warning",
      title: t("Au-delà de la limite GPU par défaut de macOS", "Beyond the default macOS GPU limit"),
      detail: t(
        `Environ ${gpu.memoryGiB} Gio par défaut. Pour ${memory} Gio : sudo sysctl iogpu.wired_limit_mb=${Math.ceil(memory * 1024)} (perdu au redémarrage), au détriment du système et des applications.`,
        `About ${gpu.memoryGiB} GiB by default. For ${memory} GiB: sudo sysctl iogpu.wired_limit_mb=${Math.ceil(memory * 1024)} (lost at reboot), at the expense of the system and applications.`,
      ),
    });
}

function checkEngine(context: DiagnosticContext): void {
  const { input, t, out } = context;
  const { engine, gpu, model: m } = input;
  const lang = input.lang ?? "fr";
  const eg = hardwareSupport(engine, gpu, lang, m);
  if (eg.level !== "native")
    out.push({
      code: "engine-gpu-support",
      severity: eg.level === "unsupported" ? "error" : "warning",
      title: t(`${engine.name} sur ${gpu.name} : ${supportLevelLabel(eg.level, lang)}`, `${engine.name} on ${gpu.name}: ${supportLevelLabel(eg.level, lang)}`),
      detail: eg.note,
    });
  checkUnifiedMemory(context);
  if (engine.modelFamilies && !engine.modelFamilies.includes(m.family))
    out.push({
      code: "model-family-not-advertised",
      severity: "warning",
      title: t(`Famille ${m.family} non annoncée par ${engine.name}`, `${m.family} family not advertised by ${engine.name}`),
      detail: t(
        `Familles annoncées : ${engine.modelFamilies.join(", ")}. Le modèle peut fonctionner, mais rien ne le garantit.`,
        `Advertised families: ${engine.modelFamilies.join(", ")}. The model may work, but nothing guarantees it.`,
      ),
    });
  if (engine.confidence !== "high")
    out.push({ code: "engine-profile-partial", severity: "warning", title: t(`Profil ${engine.name} partiellement vérifié`, `${engine.name} profile partially verified`), detail: engine.notes[0] });
  const fe = engine.features;
  if (fe.kvPaging === false)
    out.push({
      code: "kv-not-paged",
      severity: "info",
      title: t(`KV non paginé dans ${engine.name}`, `KV not paged in ${engine.name}`),
      detail: t(
        "Le calcul compte le contexte complet pour chaque requête, y compris dans l'analyse de charge.",
        "The calculation counts the full context for each request, including in the load analysis.",
      ),
    });
  else if (fe.kvPaging === "unverified")
    out.push({
      code: "kv-paging-unverified",
      severity: "info",
      title: t(`Pagination du KV non vérifiée dans ${engine.name}`, `KV paging not verified in ${engine.name}`),
      detail: t("Sans effet sur ce calcul, fait au contexte maximal pour chaque session.", "No effect on this calculation, which uses the maximum context for every session."),
    });
  if (fe.kvPoolPreallocated === "unverified")
    out.push({
      code: "kv-pool-preallocation-unverified",
      severity: "info",
      title: t(`Préallocation du pool KV non vérifiée dans ${engine.name}`, `KV pool preallocation not verified in ${engine.name}`),
      detail: t(
        "Si le pool est dimensionné autrement que par la réserve choisie, la capacité réelle diffère.",
        "If the pool is sized other than by the selected reserve, the actual capacity differs.",
      ),
    });
}

function checkFormats({ input, est, t, gibText, out }: DiagnosticContext, weightFormats: WeightFormat[]): void {
  const { engine, gpu, model: m, weightFormat: wf, kvFormat: kf } = input;
  const lang = input.lang ?? "fr";
  // --- Formats vs GPU and engine
  const ws = weightSupport(gpu, engine, wf.id, lang);
  if (ws.level !== "native")
    out.push({ code: "weight-format-support", severity: ws.level === "unsupported" ? "error" : "warning", title: t(`Poids ${wf.label} : ${supportLevelLabel(ws.level, lang)}`, `${wf.label} weights: ${supportLevelLabel(ws.level, lang)}`), detail: ws.note });
  else if (ws.note) out.push({ code: "weight-format-note", severity: "info", title: t(`Poids ${wf.label}`, `${wf.label} weights`), detail: ws.note });
  const memFmt = input.memoryWeightFormat;
  if (memFmt && memFmt.id !== wf.id)
    out.push({
      code: "weights-dequantized-at-load",
      severity: "info",
      title: t(`Fichier ${wf.label} chargé en ${memFmt.label} en mémoire`, `${wf.label} file loaded as ${memFmt.label} in memory`),
      detail: t(
        `${engine.name} déquantifie les poids au chargement : ${gibText(est.weights.totalBytes)} en VRAM au lieu de ${gibText(weightBytes(m, wf).bytes)}.`,
        `${engine.name} dequantizes the weights at load time: ${gibText(est.weights.totalBytes)} in VRAM instead of ${gibText(weightBytes(m, wf).bytes)}.`,
      ),
    });
  else if (ws.level === "unverified" && wf.bitsPerParam < 16) {
    const bf16 = gibText(weightBytes(m, { ...wf, id: "bf16", bitsPerParam: 16 }).bytes);
    out.push({
      code: "in-memory-format-unverified",
      severity: "info",
      title: t(`Format en mémoire non vérifié pour ${wf.label}`, `In-memory format not verified for ${wf.label}`),
      detail: t(
        `Calcul fait en supposant que les poids restent en ${wf.label}. S'ils sont déquantifiés en BF16 au chargement : ${bf16}.`,
        `Calculated assuming the weights stay in ${wf.label}. If they are dequantized to BF16 at load time: ${bf16}.`,
      ),
    });
  }

  const ks = kvSupport(gpu, engine, kf.id, lang);
  if (ks.level !== "native")
    out.push({ code: "kv-format-support", severity: ks.level === "unsupported" ? "error" : "warning", title: t(`KV cache ${kf.label} : ${supportLevelLabel(ks.level, lang)}`, `${kf.label} KV cache: ${supportLevelLabel(ks.level, lang)}`), detail: ks.note });
  else if (ks.note) out.push({ code: "kv-format-note", severity: "info", title: t(`KV cache ${kf.label}`, `${kf.label} KV cache`), detail: ks.note });

  // --- Formats vs model
  const native = m.nativeWeightFormat;
  const wNote = m.weightFormatNotes[wf.id];
  if (wNote) out.push({ code: "model-weight-format-note", severity: wNote.level === "unsupported" ? "error" : wNote.level, title: t(`${m.name} en ${wf.label}`, `${m.name} in ${wf.label}`), detail: wNote.note });
  const nativeFmt = weightFormats.find((f) => f.id === native);
  const nativeFmtBits = nativeFmt ? effectiveBits(m, nativeFmt) : undefined;
  // Same width (e.g. BF16 to FP16): conversion only, without quantization.
  if (wf.id !== native && nativeFmtBits !== wf.bitsPerParam) {
    if (nativeFmtBits !== undefined && wf.bitsPerParam > nativeFmtBits)
      out.push({
        code: "weights-native-higher-precision",
        severity: "info",
        title: t(`Poids publiés nativement en ${nativeFmt?.label ?? native}`, `Weights natively published in ${nativeFmt?.label ?? native}`),
        detail: t(`Charger en ${wf.label} augmente la mémoire sans gain de qualité.`, `Loading in ${wf.label} increases memory without any quality gain.`),
      });
    else if (!m.officialWeightFormats.includes(wf.id))
      out.push({
        code: "no-official-checkpoint",
        severity: "info",
        title: t(`Pas de checkpoint officiel en ${wf.label}`, `No official ${wf.label} checkpoint`),
        detail: t(
          "Quantification communautaire ou maison : vérifiez la disponibilité et l'impact qualité.",
          "Community or in-house quantization: check availability and quality impact.",
        ),
      });
  }
  const kNote = m.kvFormatNotes[kf.id];
  if (kNote) out.push({ code: "model-kv-format-note", severity: kNote.level === "unsupported" ? "error" : kNote.level, title: t(`KV ${kf.label} avec ${m.name}`, `${kf.label} KV with ${m.name}`), detail: kNote.note });
}

function checkContext({ input, est, t, gibText, out }: DiagnosticContext): void {
  const { engine, model: m, contextTokens: ctx } = input;
  if (ctx > m.maxContext) {
    if (m.maxContextExtended && ctx <= m.maxContextExtended)
      out.push({
        code: "context-extended",
        severity: "warning",
        title: t(`Contexte au-delà du natif (${contextLabel(m.maxContext)})`, `Context beyond native (${contextLabel(m.maxContext)})`),
        detail: t(
          `Possible jusqu'à ${contextLabel(m.maxContextExtended)} avec extension RoPE (YaRN). La qualité peut baisser sur les textes courts.`,
          `Possible up to ${contextLabel(m.maxContextExtended)} with RoPE extension (YaRN). Quality may drop on short texts.`,
        ),
      });
    else
      out.push({
        code: "context-above-max",
        severity: "error",
        title: t(
          `Contexte supérieur au maximum du modèle (${contextLabel(m.maxContextExtended ?? m.maxContext)})`,
          `Context above the model maximum (${contextLabel(m.maxContextExtended ?? m.maxContext)})`,
        ),
        detail: t("Le calcul reste indicatif : le modèle n'est pas prévu pour cette longueur.", "The result is only indicative: the model is not designed for this length."),
      });
  }
  const sliding = m.layers.filter((g): g is Extract<LayerGroup, { kind: "sliding" }> => g.kind === "sliding");
  if (sliding.length) {
    const cnt = sliding.reduce((a, g) => a + g.count, 0);
    const win = Math.max(...sliding.map((g) => g.window));
    const f = engine.features;
    if (engine.slidingWindowExcludedKvFormats.includes(input.kvFormat.id))
      out.push({
        code: "sliding-window-kv-format",
        severity: "error",
        title: t(`KV ${input.kvFormat.label} refusé avec une fenêtre glissante`, `${input.kvFormat.label} KV refused with a sliding window`),
        detail: t(
          `${engine.name} ne quantifie pas le cache des ${cnt} couches à fenêtre glissante de ${m.name}. Choisissez un KV 16 bits.`,
          `${engine.name} does not quantize the cache of the ${cnt} sliding-window layers of ${m.name}. Choose a 16-bit KV.`,
        ),
      });
    if (f.slidingWindowAttention === false)
      out.push({
        code: "sliding-window-unsupported",
        severity: "error",
        title: t(`Attention glissante non supportée par ${engine.name}`, `Sliding-window attention not supported by ${engine.name}`),
        detail: t(
          `${cnt} couches de ${m.name} utilisent une fenêtre de ${windowLabel(win)} : sans support, les résultats du modèle sont faux.`,
          `${cnt} layers of ${m.name} use a ${windowLabel(win)} window: without support, the model outputs are wrong.`,
        ),
      });
    else if (slidingWindowSaves(engine))
      out.push({
        code: "sliding-window-capped",
        severity: "info",
        title: t(`${cnt} couches à fenêtre glissante (${windowLabel(win)})`, `${cnt} sliding-window layers (${windowLabel(win)})`),
        detail: t(
          `${engine.name} libère les blocs KV sortis de la fenêtre : KV plafonné à la fenêtre.`,
          `${engine.name} frees KV blocks that leave the window: KV capped at the window.`,
        ),
      });
    else
      out.push({
        code: "sliding-window-full-context",
        severity: "warning",
        title: t(`${cnt} couches à fenêtre glissante comptées au contexte complet`, `${cnt} sliding-window layers counted at full context`),
        detail: [
          f.slidingWindowAttention === "unverified"
            ? t(`Support de l'attention glissante non vérifié dans ${engine.name}.`, `Sliding-window attention support not verified in ${engine.name}.`)
            : t(`Attention glissante supportée par ${engine.name}.`, `Sliding-window attention supported by ${engine.name}.`),
          f.slidingWindowFreesBlocks === false
            ? t("Les blocs hors fenêtre ne sont pas libérés : aucune économie de VRAM.", "Blocks outside the window are not freed: no VRAM savings.")
            : t(
                "Libération des blocs hors fenêtre non vérifiée : aucune économie de VRAM appliquée.",
                "Freeing of blocks outside the window not verified: no VRAM savings applied.",
              ),
          engine.featureNotes.slidingWindowFreesBlocks ?? engine.featureNotes.slidingWindowAttention,
        ]
          .filter(Boolean)
          .join(" "),
      });
  }
  if (m.layers.some((g) => g.kind === "linear"))
    out.push({
      code: "linear-state",
      severity: "info",
      title: t("Couches linéaires / SSM : état récurrent constant", "Linear / SSM layers: constant recurrent state"),
      detail: t(
        `${gibText(est.kv.constantBytes)} par requête quel que soit le contexte (état en ${m.ssmStateBytes * 8} bits), indépendamment du format KV choisi.`,
        `${gibText(est.kv.constantBytes)} per request whatever the context (${m.ssmStateBytes * 8}-bit state), regardless of the selected KV format.`,
      ),
    });
  if (m.layers.some((g) => g.kind === "mla" && (g.extraBytesPerToken ?? 0) > 0))
    out.push({
      code: "dsa-indexer",
      severity: "info",
      title: t("Index d'attention parcimonieuse (DSA) inclus", "Sparse attention index (DSA) included"),
      detail: t("Les clés de l'indexeur s'ajoutent au latent à taille fixe par token.", "Indexer keys add a fixed number of bytes per token to the latent."),
    });
  if (m.layers.some((g) => g.kind === "full" && (g.extraBytesPerToken ?? 0) > 0))
    out.push({
      code: "sparse-indexer",
      severity: "info",
      title: t("Index d'attention parcimonieuse inclus", "Sparse attention index included"),
      detail: t(
        "Clés de l'indexeur comptées à taille fixe par token, en plus du KV et quel que soit le format KV choisi.",
        "Indexer keys counted at a fixed size per token, in addition to the KV and regardless of the selected KV format.",
      ),
    });
  const compressed = m.layers.filter((g): g is Extract<LayerGroup, { kind: "compressed" }> => g.kind === "compressed");
  if (compressed.length)
    out.push({
      code: "compressed-attention",
      severity: "info",
      title: t("Attention compressée : une entrée KV pour plusieurs tokens", "Compressed attention: one KV entry for several tokens"),
      detail: t(
        `Chaque couche garde ses ${windowLabel(Math.max(...compressed.map((g) => g.window)))} récents non compressés ; les entrées compressées et l'indexeur suivent le contexte. L'état FP32 des compresseurs (quelques Mo par requête) n'est pas compté.`,
        `Each layer keeps its most recent ${windowLabel(Math.max(...compressed.map((g) => g.window)))} uncompressed; compressed entries and the indexer grow with the context. The compressors' FP32 state (a few MB per request) is not counted.`,
      ),
    });
}

function checkInterconnect({ input, est, t, out }: DiagnosticContext): void {
  const { gpu, gpuCount: n, mode } = input;
  const { tp } = est;
  const fab = gpu.interconnect.fabric;
  const linkName = (k: number) =>
    gpu.interconnect.nvlink && k <= gpu.nvlinkDomain ? fab : k <= gpu.maxGpusPerNode ? (gpu.interconnect.nvlink ? "PCIe" : gpu.interconnect.label) : t("le réseau inter-nœuds", "the inter-node network");
  if (n > 1) {
    if (mode === "tp-pp" && tp > 1 && !gpu.interconnect.nvlink)
      out.push({
        code: "tp-without-fabric",
        severity: "warning",
        title: t(`TP=${tp} sans NVLink sur ${gpu.name}`, `TP=${tp} without NVLink on ${gpu.name}`),
        detail: t(
          `Le TP fait deux all-reduce par couche via ${gpu.interconnect.label} : débit et latence nettement dégradés. Préférez PP (TP=1), ou plusieurs instances indépendantes.`,
          `TP performs two all-reduces per layer over ${gpu.interconnect.label}: throughput and latency are much worse. Prefer PP (TP=1), or several independent instances.`,
        ),
      });
    if (mode === "tp-pp" && tp > 1 && gpu.interconnect.nvlink && tp > gpu.nvlinkDomain)
      out.push({
        code: "tp-beyond-fabric-domain",
        severity: "warning",
        title: t(`TP=${tp} dépasse le domaine ${fab} (${gpu.nvlinkDomain})`, `TP=${tp} exceeds the ${fab} domain (${gpu.nvlinkDomain})`),
        detail: t(
          `Les all-reduce passent par ${linkName(tp)}. Gardez le TP dans le domaine ${fab} et utilisez PP au-delà.`,
          `All-reduces go over ${linkName(tp)}. Keep TP within the ${fab} domain and use PP beyond it.`,
        ),
      });
    if (mode === "dp-ep" && n > Math.max(gpu.nvlinkDomain, 1) && n > gpu.maxGpusPerNode)
      out.push({
        code: "inter-node-expert-parallel",
        severity: "info",
        title: t("Expert parallel inter-nœuds", "Inter-node expert parallel"),
        detail: t(
          "Les all-to-all MoE traversent le réseau : prévoyez un réseau RDMA rapide (InfiniBand / RoCE).",
          "MoE all-to-alls cross the network: plan for a fast RDMA network (InfiniBand / RoCE).",
        ),
      });
    if (n > gpu.maxGpusPerNode)
      out.push({
        code: "multi-node",
        severity: n > gpu.nvlinkDomain ? "warning" : "info",
        title: t(
          `${n} GPUs : ${Math.ceil(n / gpu.maxGpusPerNode)} nœuds de ${gpu.maxGpusPerNode} GPUs`,
          `${n} GPUs: ${Math.ceil(n / gpu.maxGpusPerNode)} nodes of ${gpu.maxGpusPerNode} GPUs`,
        ),
        detail:
          n <= gpu.nvlinkDomain
            ? t(`Tous dans le même domaine ${fab} (${gpu.nvlinkDomain} GPUs).`, `All in the same ${fab} domain (${gpu.nvlinkDomain} GPUs).`)
            : t(`Liaison entre nœuds par ${linkName(n)}.`, `Nodes linked by ${linkName(n)}.`),
      });
  }
}

function checkParallelism({ input, est, t, gibText, out }: DiagnosticContext): void {
  const { engine, model: m, gpuCount: n, mode } = input;
  const { tp, pp } = est;
  if (n > 1 && mode === "tp-pp") {
    const cap = (k: "tensorParallel" | "pipelineParallel", used: boolean, label: string) => {
      const v = engine.features[k];
      if (!used || v === true) return;
      out.push({
        code: `${k === "tensorParallel" ? "tp" : "pp"}-${v === false ? "unsupported" : "unverified"}`,
        severity: v === false ? "error" : "warning",
        title: t(`${label} ${v === false ? "non supporté" : "non vérifié"} dans ${engine.name}`, `${label} ${v === false ? "not supported" : "not verified"} in ${engine.name}`),
        detail: engine.featureNotes[k],
        unverifiedParallelism: v === "unverified",
      });
    };
    cap("tensorParallel", tp > 1, "Tensor parallel");
    cap("pipelineParallel", pp > 1, "Pipeline parallel");
    if (tp > 1 && m.attentionHeads % tp !== 0)
      out.push({
        code: "tp-heads-not-divisible",
        severity: "error",
        title: t(
          `TP=${tp} impossible : ${m.attentionHeads} têtes d'attention non divisibles par ${tp}`,
          `TP=${tp} impossible: ${m.attentionHeads} attention heads not divisible by ${tp}`,
        ),
        detail: t(`Choisissez un degré de TP diviseur de ${m.attentionHeads} et complétez avec du PP.`, `Choose a TP degree that divides ${m.attentionHeads} and complete with PP.`),
      });
    for (const g of m.layers) {
      if (g.kind !== "full" && g.kind !== "sliding") continue;
      if (tp > 1 && g.kvHeads % tp !== 0 && tp % g.kvHeads !== 0)
        out.push({
          code: "tp-kv-heads-incompatible",
          severity: "error",
          title: t(`TP=${tp} incompatible avec ${g.kvHeads} têtes KV`, `TP=${tp} incompatible with ${g.kvHeads} KV heads`),
          detail: t("Le nombre de têtes KV doit être multiple ou diviseur du degré de TP.", "The number of KV heads must be a multiple or a divisor of the TP degree."),
        });
      else if (tp > g.kvHeads) {
        out.push({
          code: "kv-replicated-tp",
          severity: "warning",
          title: t(`KV répliqué ×${tp / g.kvHeads} (${g.kvHeads} tête${g.kvHeads > 1 ? "s" : ""} KV pour TP=${tp})`, `KV replicated ×${tp / g.kvHeads} (${g.kvHeads} KV head${g.kvHeads > 1 ? "s" : ""} for TP=${tp})`),
          detail: t(
            "Chaque tête KV est dupliquée sur plusieurs GPUs. Réduisez le TP et ajoutez du PP, ou passez en DP-attention.",
            "Each KV head is duplicated on several GPUs. Reduce TP and add PP, or switch to DP-attention.",
          ),
        });
        break;
      }
    }
    if (tp > 1 && m.layers.some((g) => g.kind === "mla")) {
      const flag = engine.flags.dpAttention ? ` (${engine.flags.dpAttention})` : "";
      out.push({
        code: "mla-replicated-tp",
        severity: "warning",
        title: t(`Cache MLA répliqué sur les ${tp} GPUs du TP`, `MLA cache replicated on the ${tp} TP GPUs`),
        detail: t(
          `Chaque rang TP stocke le latent complet. En DP-attention${flag}, chaque GPU garde ses propres requêtes : capacité ≈ ×${tp}.`,
          `Each TP rank stores the full latent. With DP-attention${flag}, each GPU keeps its own requests: capacity ≈ ×${tp}.`,
        ),
      });
    }
    if (pp > 1) {
      const L = decoderLayers(m);
      if (pp > L)
        out.push({
          code: "pp-exceeds-layers",
          severity: "error",
          title: t(`PP=${pp} supérieur au nombre de couches (${L})`, `PP=${pp} greater than the number of layers (${L})`),
          detail: t("Chaque étage doit porter au moins une couche entière.", "Each stage must hold at least one whole layer."),
        });
      else if (L % pp !== 0)
        out.push({
          code: "pp-uneven-stages",
          severity: "info",
          title: t(`PP=${pp} : jusqu'à ${est.layersPerStage} couches sur l'étage le plus chargé`, `PP=${pp}: up to ${est.layersPerStage} layers on the most loaded stage`),
          detail: t(
            `${L} couches non divisibles par ${pp} : poids et KV calculés pour le rang le plus chargé (couches entières, les plus coûteuses en KV).`,
            `${L} layers not divisible by ${pp}: weights and KV calculated for the most loaded rank (whole layers, the most KV-expensive ones).`,
          ),
        });
      if (m.tiedEmbeddings)
        out.push({
          code: "pp-tied-embeddings",
          severity: "info",
          title: t("Embeddings liés en PP", "Tied embeddings with PP"),
          detail: t(
            `Copie sur le premier et le dernier étage (+${gibText(est.weights.replicatedBytes)}).`,
            `Copied on the first and last stages (+${gibText(est.weights.replicatedBytes)}).`,
          ),
        });
      if (n % tp !== 0)
        out.push({
          code: "gpus-not-divisible-by-tp",
          severity: "error",
          title: t(`${n} GPUs non divisibles par TP=${tp}`, `${n} GPUs not divisible by TP=${tp}`),
          detail: t("TP × PP doit être égal au nombre de GPUs.", "TP × PP must equal the number of GPUs."),
        });
    }
  }
  if (mode === "dp-ep") {
    if (engine.features.dpAttention === false)
      out.push({ code: "dp-attention-unavailable", severity: "error", title: t(`DP-attention indisponible dans ${engine.name}`, `DP-attention unavailable in ${engine.name}`), detail: t("Choisissez TP/PP.", "Choose TP/PP.") });
    else if (engine.features.dpAttention === "unverified")
      out.push({
        code: "dp-attention-unverified",
        severity: "warning",
        title: t(`DP-attention non vérifiée dans ${engine.name}`, `DP-attention not verified in ${engine.name}`),
        detail: engine.featureNotes.dpAttention ?? t("Aucune source ne confirme ce mode : résultat théorique.", "No source confirms this mode: theoretical result."),
        unverifiedParallelism: true,
      });
    if (!isMoE(m))
      out.push({
        code: "dp-attention-dense-model",
        severity: "warning",
        title: t("DP-attention conçu pour les MoE", "DP-attention is designed for MoE models"),
        detail: t("Sur un modèle dense, cela revient à N répliques complètes.", "On a dense model, this amounts to N full replicas."),
      });
    else if (n > 1 && est.weights.dpUnvalidated)
      out.push({
        code: "dp-attention-expert-params-unknown",
        severity: "error",
        title: t(`DP-attention : paramètres des experts inconnus pour ${m.name}`, `DP-attention: expert parameters unknown for ${m.name}`),
        detail: t(
          "Impossible de séparer experts répartis et tensors répliqués : capacité non validée (calcul avec le modèle complet par GPU). Renseignez expertParamsB dans le catalogue.",
          "Sharded experts cannot be separated from replicated tensors: capacity not validated (calculated with the full model per GPU). Set expertParamsB in the catalogue.",
        ),
      });
    else if (n > 1)
      out.push({
        code: "dp-attention-ep",
        severity: "info",
        title: "DP-attention + expert parallel",
        detail: t(
          `Seuls les experts routés sont répartis. Attention, embeddings, couches denses et experts partagés (${gibText(est.weights.nonExpertBytes)}, à leur précision réelle) sont présents sur chaque GPU : +${gibText(est.weights.replicatedBytes)} au total. Chaque requête vit sur un seul GPU.`,
          `Only routed experts are sharded. Attention, embeddings, dense layers and shared experts (${gibText(est.weights.nonExpertBytes)}, at their actual precision) are present on every GPU: +${gibText(est.weights.replicatedBytes)} in total. Each request lives on a single GPU.`,
        ),
      });
  }
}

function checkOffload({ input, est, t, out }: DiagnosticContext): void {
  const { engine, gpu } = input;
  if ((input.offloadGiBPerGpu ?? 0) > 0) {
    if (engine.features.kvOffload === false)
      out.push({
        code: "offload-unavailable",
        severity: "warning",
        title: t(`Offload KV non disponible dans ${engine.name}`, `KV offload unavailable in ${engine.name}`),
        detail: t("La mémoire CPU saisie n'est pas comptée.", "The CPU memory entered is not counted."),
      });
    else {
      if (engine.features.kvOffload === "unverified")
        out.push({
          code: "offload-unverified",
          severity: "warning",
          title: t(`Offload KV non vérifié dans ${engine.name}`, `KV offload not verified in ${engine.name}`),
          detail: engine.featureNotes.kvOffload ?? t("Sessions en réserve théoriques.", "Parked sessions are theoretical."),
        });
      const reload = `${Math.round(est.offload.reloadMs)} ms`;
      out.push({
        code: "offload-parked",
        severity: "info",
        title: t(`Offload CPU : ${est.offload.parkedSessions} sessions en réserve`, `CPU offload: ${est.offload.parkedSessions} parked sessions`),
        detail: t(
          `Le KV déchargé n'est pas lu pendant le décodage : il sert aux sessions en attente, préemptées ou à réutiliser (prefix cache). Rechargement d'une session ≈ ${reload} via ${gpu.hostLinkLabel}.`,
          `Offloaded KV is not read during decoding: it serves waiting, preempted or reusable sessions (prefix cache). Reloading one session ≈ ${reload} over ${gpu.hostLinkLabel}.`,
        ),
      });
    }
  }
}
