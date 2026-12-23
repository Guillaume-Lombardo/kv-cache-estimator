import { MAX_CONTEXT, MIN_CONTEXT, GIB, collectIssues, estimate, hardwareCompatible, isMoE, memoryFormatFor, runtimeDefaults, type EstimateInput, type ParallelMode } from "./calc";
import type { AppConfig, EngineSpec, GpuSpec, ModelSpec } from "./config-schema";
import { tr, type Lang } from "./i18n";
import { GPU_GROUPS, gpuGroupOf, type GpuGroupId } from "./gpu-groups";
import { STRATEGIES, type Strategy } from "./strategies";
import { compatibleEngine, compatibleGpu, defaultTp, divisors, gpuCountOptions, pickKvFormat, pickWeightFormat } from "./planning";

/** Complete scenario state: URL-serializable and pinnable for comparison. */
export interface Scenario {
  /** Entry path; omitted by older pinned scenarios. */
  start?: "hardware" | "load";
  /** View state; optional for older pinned scenarios. */
  tab?: TabId;
  sizingObjective?: "load" | "sessions";
  targetSessions?: number;
  strategy?: Strategy;
  group?: GpuGroupId | "all";
  modelId: string;
  ctx: number;
  gpuId: string;
  engineId: string;
  gpuCount: number;
  mode: ParallelMode;
  tp: number;
  wf: string;
  kf: string;
  reservePct: number;
  /** Visible memory per GPU (GiB), if different from the catalogue. */
  memGiB?: number;
  /** CPU offload memory per GPU (GiB). */
  offloadGiB: number;
  /** Tokens per scheduling step, if different from the engine default. */
  batchedTokens?: number;
  /** Runtime overhead per GPU (GiB) entered instead of the estimate. */
  overheadGiB?: number;
  /** Workload for the load and SLO analysis. */
  workload: Workload;
  /** Price per GPU-hour (USD) for the selected card, if different from the catalogue. */
  priceUsd?: number;
}

export interface Workload {
  /** Average prompt length, in tokens. */
  inputTokens: number;
  /** Average generated length, in tokens. */
  outputTokens: number;
  requestsPerSec: number;
  /** Time-to-first-token target, in seconds. */
  ttftSeconds: number;
  /** Inter-token latency target, in milliseconds. */
  itlMs: number;
}

export const DEFAULT_TARGET_SESSIONS = 32;
export const DEFAULT_WORKLOAD: Workload = { inputTokens: 2000, outputTokens: 500, requestsPerSec: 2, ttftSeconds: 2, itlMs: 50 };

export type TabId = "detail" | "perf" | "sizing" | "compare" | "import";

export interface ScenarioAdjustment {
  parameter: string;
  received: string;
  /** Null means an invalid optional override was removed. */
  retained: string | null;
  reason: "unknown-identifier" | "gpu-count-not-offered" | "invalid-tp" | "context-out-of-bounds" | "unsupported-format" | "dp-unavailable" | "incompatible-hardware" | "invalid-value";
}

/** User-facing link corrections, kept separate from the canonical scenario. */
export function adjustmentMessage(a: ScenarioAdjustment, lang: Lang, cfg: AppConfig, models: ModelSpec[]): string {
  const t = tr(lang);
  const names: Record<string, string> = { model: t("modèle", "model"), gpu: "GPU", eng: t("moteur", "engine"), ctx: t("contexte", "context") };
  const reasons: Record<ScenarioAdjustment["reason"], string> = {
    "unknown-identifier": t("identifiant inconnu", "unknown identifier"),
    "gpu-count-not-offered": t("nombre de GPUs non proposé", "GPU count not offered"),
    "invalid-tp": t("TP invalide", "invalid TP"),
    "context-out-of-bounds": t("contexte hors bornes", "context out of bounds"),
    "unsupported-format": t("format non supporté", "unsupported format"),
    "incompatible-hardware": t("moteur et carte incompatibles", "engine and card are incompatible"),
    "dp-unavailable": t("mode DP indisponible", "DP mode unavailable"),
    "invalid-value": t("valeur invalide ou arrondie", "invalid or rounded value"),
  };
  const catalogue = a.parameter === "model" ? models : a.parameter === "gpu" ? cfg.gpus : a.parameter === "eng" ? cfg.engines : [];
  const retained = catalogue.find((x) => x.id === a.retained)?.name ?? a.retained ?? t("valeur par défaut", "default value");
  return t(`Lien : ${names[a.parameter] ?? a.parameter} « ${a.received} » — ${reasons[a.reason]} → ${retained}.`,
    `Link: ${names[a.parameter] ?? a.parameter} “${a.received}” — ${reasons[a.reason]} → ${retained}.`);
}

export type QueryParams = Record<string, string | undefined>;

/** Context length within the accepted range, rounded to a whole token; the fallback when missing or invalid. */
export function clampContext(tokens: number | undefined, fallback = 32768): number {
  const t = tokens && tokens > 0 ? Math.round(tokens) : fallback;
  return Math.min(MAX_CONTEXT, Math.max(MIN_CONTEXT, t));
}

const numParam = (v: string | undefined) => (v !== undefined && v !== "" && Number.isFinite(Number(v)) ? Number(v) : undefined);
const positive = (v: string | undefined) => {
  const n = numParam(v);
  return n !== undefined && n > 0 ? n : undefined;
};

/**
 * Card and engine that work together. An explicit card wins over the engine; an explicit engine wins over
 * the default card. Catalogues without any compatible pair keep the request (reported as a blocking issue).
 */
function resolveHardware(cfg: AppConfig, q: QueryParams): { gpu: GpuSpec; engine: EngineSpec; replacedEngine: boolean } {
  const d = cfg.defaults;
  const gpuAsked = cfg.gpus.find((g) => g.id === q.gpu);
  const engineAsked = cfg.engines.find((e) => e.id === q.eng);
  const gpu = gpuAsked ?? cfg.gpus.find((g) => g.id === d.gpu) ?? cfg.gpus[0];
  const engine = engineAsked ?? cfg.engines.find((e) => e.id === d.engine) ?? cfg.engines[0];
  if (hardwareCompatible(engine, gpu)) return { gpu, engine, replacedEngine: false };
  if (engineAsked && !gpuAsked) return { gpu: compatibleGpu(cfg, engine) ?? gpu, engine, replacedEngine: false };
  const replacement = compatibleEngine(cfg, gpu);
  return { gpu, engine: replacement ?? engine, replacedEngine: replacement !== undefined };
}

/** Group kept by the sizing filter: "all" when the engine runs on no card of the group. */
export function sizingGroup(cfg: AppConfig, engine: EngineSpec, group: Scenario["group"]): GpuGroupId | "all" {
  if (!group || group === "all") return "all";
  return cfg.gpus.some((g) => gpuGroupOf(g) === group && hardwareCompatible(engine, g)) ? group : "all";
}

/** Build a valid scenario from potentially incomplete or outdated URL parameters. */
export function scenarioFromQuery(cfg: AppConfig, models: ModelSpec[], q: QueryParams): { scenario: Scenario; adjustments: ScenarioAdjustment[] } {
  const d = cfg.defaults;
  const model = models.find((m) => m.id === q.model) ?? models.find((m) => m.id === d.model) ?? models[0];
  const { gpu, engine, replacedEngine } = resolveHardware(cfg, q);
  const groupAsked = GPU_GROUPS.find(({ id }) => q.group === id)?.id;
  const counts = gpuCountOptions(cfg, gpu, model, engine);
  const nq = numParam(q.n);
  const gpuCount = nq !== undefined && counts.includes(nq) ? nq : counts.includes(d.gpuCount ?? 1) ? (d.gpuCount ?? 1) : 1;
  // Compatibility with legacy links: ?p=tp|pp|dp-attention
  let mode: ParallelMode = q.mode === "dp-ep" || q.p === "dp-attention" ? "dp-ep" : "tp-pp";
  if (mode === "dp-ep" && (!isMoE(model) || engine.features.dpAttention === false)) mode = "tp-pp";
  const tpq = numParam(q.tp) ?? (q.p === "pp" ? 1 : q.p === "tp" ? gpuCount : undefined);
  const tp = tpq !== undefined && divisors(gpuCount).includes(tpq) ? tpq : defaultTp(model, gpu, gpuCount, engine);
  const r = numParam(q.r);
  const mem = numParam(q.mem);
  const off = numParam(q.off);
  const ovh = numParam(q.ovh);
  const wd = { ...DEFAULT_WORKLOAD, ...d.workload };
  const int = (v: string | undefined) => {
    const n = positive(v);
    return n === undefined ? undefined : Math.max(1, Math.round(n));
  };
  const scenario: Scenario = {
    start: q.start === "load" ? "load" : "hardware",
    tab: q.tab === undefined ? undefined : q.tab === "workload" ? "sizing" : ["detail", "perf", "sizing", "compare", "import"].includes(q.tab ?? "") ? q.tab as TabId : q.start === "load" ? "sizing" : "detail",
    sizingObjective: q.obj === "sessions" ? "sessions" : "load",
    strategy: STRATEGIES.find((id) => q.strategy === id) ?? "cost",
    group: sizingGroup(cfg, engine, groupAsked),
    targetSessions: Math.ceil(positive(q.ns) ?? DEFAULT_TARGET_SESSIONS),
    modelId: model.id,
    ctx: clampContext(numParam(q.ctx), d.contextTokens),
    gpuId: gpu.id,
    engineId: engine.id,
    gpuCount,
    mode,
    tp,
    wf: pickWeightFormat(cfg, model, gpu, engine, q.w),
    kf: pickKvFormat(cfg, gpu, engine, q.kv ?? d.kvCacheFormat),
    reservePct: r !== undefined && r >= 0 && r <= 50 ? r : (d.reservePct ?? 10),
    memGiB: mem !== undefined && mem > 0 ? mem : undefined,
    offloadGiB: off !== undefined && off >= 0 ? off : 0,
    batchedTokens: int(q.mbt),
    overheadGiB: ovh !== undefined && ovh >= 0 ? ovh : undefined,
    workload: {
      inputTokens: int(q.in) ?? wd.inputTokens,
      outputTokens: int(q.out) ?? wd.outputTokens,
      requestsPerSec: positive(q.rps) ?? wd.requestsPerSec,
      ttftSeconds: positive(q.ttft) ?? wd.ttftSeconds,
      itlMs: positive(q.itl) ?? wd.itlMs,
    },
    priceUsd: positive(q.usd),
  };
  const adjustments: ScenarioAdjustment[] = [];
  const record = (parameter: string, retained: string | number | undefined, reason: ScenarioAdjustment["reason"], numeric = false) => {
    const received = q[parameter];
    if (received === undefined) return;
    if (numeric && numParam(received) !== undefined && numParam(received) === retained) return;
    if (retained !== undefined && received === String(retained)) return;
    adjustments.push({ parameter, received, retained: retained === undefined ? null : String(retained), reason });
  };
  for (const [parameter, retained] of [["model", model.id], ["gpu", gpu.id]] as const) record(parameter, retained, "unknown-identifier");
  record("eng", engine.id, replacedEngine && cfg.engines.some((e) => e.id === q.eng) ? "incompatible-hardware" : "unknown-identifier");
  record("n", gpuCount, "gpu-count-not-offered", true);
  record("mode", mode, q.mode === "dp-ep" ? "dp-unavailable" : "invalid-value");
  if (q.p !== undefined && q.mode === undefined) {
    const legacy = q.p === "dp-attention" ? "dp-ep" : q.p === "tp" || q.p === "pp" ? "tp-pp" : undefined;
    if (legacy === undefined || legacy !== mode) record("p", mode, legacy ? "dp-unavailable" : "invalid-value");
  }
  record("tp", tp, "invalid-tp", true);
  record("ctx", scenario.ctx, "context-out-of-bounds", true);
  record("w", scenario.wf, cfg.weightFormats.some((f) => f.id === q.w) ? "unsupported-format" : "unknown-identifier");
  record("kv", scenario.kf, cfg.kvCacheFormats.some((f) => f.id === q.kv) ? "unsupported-format" : "unknown-identifier");
  for (const [parameter, retained] of [
    ["r", scenario.reservePct], ["mem", scenario.memGiB], ["off", scenario.offloadGiB],
    ["mbt", scenario.batchedTokens], ["ovh", scenario.overheadGiB], ["in", scenario.workload.inputTokens],
    ["out", scenario.workload.outputTokens], ["rps", scenario.workload.requestsPerSec],
    ["ttft", scenario.workload.ttftSeconds], ["itl", scenario.workload.itlMs], ["usd", scenario.priceUsd], ["ns", scenario.targetSessions],
  ] as const) record(parameter, retained, "invalid-value", true);
  record("start", scenario.start, "invalid-value");
  if (q.tab !== "workload") record("tab", scenario.tab, "invalid-value");
  record("strategy", scenario.strategy, "invalid-value");
  record("group", scenario.group, groupAsked && groupAsked !== scenario.group ? "incompatible-hardware" : "invalid-value");
  record("obj", scenario.sizingObjective, "invalid-value");
  return { scenario, adjustments };
}

export function scenarioToQuery(s: Scenario): string {
  const q = new URLSearchParams({
    model: s.modelId,
    ctx: String(s.ctx),
    gpu: s.gpuId,
    eng: s.engineId,
    n: String(s.gpuCount),
    mode: s.mode,
    tp: String(s.tp),
    w: s.wf,
    kv: s.kf,
    r: String(s.reservePct),
  });
  if (s.start === "load") q.set("start", "load");
  // An explicit default tab must override the recipient's browser preference too.
  if (s.tab) q.set("tab", s.tab);
  if (s.strategy && s.strategy !== "cost") q.set("strategy", s.strategy);
  if (s.group && s.group !== "all") q.set("group", s.group);
  if (s.sizingObjective === "sessions") q.set("obj", "sessions");
  if (s.targetSessions !== undefined && s.targetSessions !== DEFAULT_TARGET_SESSIONS) q.set("ns", String(s.targetSessions));
  if (s.memGiB) q.set("mem", String(s.memGiB));
  if (s.offloadGiB) q.set("off", String(s.offloadGiB));
  if (s.batchedTokens) q.set("mbt", String(s.batchedTokens));
  if (s.overheadGiB !== undefined) q.set("ovh", String(s.overheadGiB));
  const w = s.workload;
  q.set("in", String(w.inputTokens));
  q.set("out", String(w.outputTokens));
  q.set("rps", String(w.requestsPerSec));
  q.set("ttft", String(w.ttftSeconds));
  q.set("itl", String(w.itlMs));
  if (s.priceUsd) q.set("usd", String(s.priceUsd));
  return q.toString();
}

/** Resolve a scenario to calculator input (null if an identifier no longer exists). */
/** Scenario to calculation input; lang sets the language of generated labels and messages. */
export function resolveScenario(cfg: AppConfig, models: ModelSpec[], s: Scenario, lang?: Lang): EstimateInput | null {
  const model = models.find((m) => m.id === s.modelId);
  const gpu = cfg.gpus.find((g) => g.id === s.gpuId);
  const engine = cfg.engines.find((e) => e.id === s.engineId);
  const weightFormat = cfg.weightFormats.find((f) => f.id === s.wf);
  const kvFormat = cfg.kvCacheFormats.find((f) => f.id === s.kf);
  if (!model || !gpu || !engine || !weightFormat || !kvFormat) return null;
  return {
    model,
    gpu,
    engine,
    gpuCount: s.gpuCount,
    mode: s.mode,
    tp: s.tp,
    contextTokens: s.ctx,
    weightFormat,
    memoryWeightFormat: memoryFormatFor(cfg.weightFormats, gpu, engine, weightFormat),
    kvFormat,
    reservePct: s.reservePct,
    memoryGiBOverride: s.memGiB,
    offloadGiBPerGpu: s.offloadGiB,
    maxBatchedTokens: s.batchedTokens,
    overheadGiBOverride: s.overheadGiB,
    lang,
  };
}

/** Blocking errors about capacity alone: the engine accepts the options, the estimate says memory is short or unknown. */
const CAPACITY_ERRORS = new Set(["weights-do-not-fit", "no-room-for-one-request", "reserve-below-overhead", "dp-attention-expert-params-unknown"]);

/** Whether the engine, card, model, formats or layout cannot work together. Weight formats only feed informational issues. */
const incompatible = (input: EstimateInput) =>
  collectIssues(input, estimate(input), []).some((i) => i.severity === "error" && !CAPACITY_ERRORS.has(i.code));

/**
 * Indicative launch command for engines that declare their CLI options; null when the configuration is incompatible.
 * The catalogue repository covers only the native format. For another format, the checkpoint
 * must be supplied; the command states this rather than claiming to reproduce the scenario.
 */
export function launchCommand(input: EstimateInput, tp: number, pp: number): { text: string; matchesScenario: boolean } | null {
  if (incompatible(input)) return null;
  const { engine, model, gpuCount, mode, kvFormat, reservePct, contextTokens, weightFormat } = input;
  const t = tr(input.lang ?? "fr");
  const f = engine.flags;
  if (f.launch === "llama-server") {
    const dtype = f.kvCacheDtypeValues[kvFormat.id];
    if (!dtype || mode !== "tp-pp" || tp !== 1 || gpuCount > input.gpu.maxGpusPerNode || input.offloadGiBPerGpu) return null;
    const batch = input.maxBatchedTokens ?? engine.runtime.maxNumBatchedTokens;
    const header = t(
      `# Une session. Fournissez le GGUF ${weightFormat.label} et rendez visibles uniquement les GPU sélectionnés (${gpuCount}).`,
      `# One slot. Supply the ${weightFormat.label} GGUF and expose only the selected GPUs (${gpuCount}).`,
    );
    return {
      text: `${header}\nllama-server --model model.gguf --gpu-layers all --split-mode layer --fit off --parallel 1 --ctx-size ${contextTokens} --batch-size ${batch} --ubatch-size ${batch} --swa-full --flash-attn on --cache-type-k ${dtype} --cache-type-v ${dtype}`,
      matchesScenario: false,
    };
  }
  if (f.launch === "mlx_lm.server --model") return mlxCommand(input);
  if (f.launch === "ollama serve") return ollamaCommand(input);
  if (!f.tensorParallel) return null;
  const repo = model.checkpoints[weightFormat.id] ?? (weightFormat.id === model.nativeWeightFormat ? model.source : undefined);
  const native = !!repo;
  const checkpoint = repo ?? checkpointPlaceholder(input);
  // TensorRT-LLM takes chunked prefill, attention DP and the host cache from a YAML file, not from the command line.
  const trt = f.launch === "trtllm-serve";
  // Profiles without `launch` describe vLLM-style options (catalogues written before it existed).
  const legacy = !f.launch;
  const parts = [`${f.launch ?? "vllm serve"} ${checkpoint}`];
  if (mode === "dp-ep" && f.dpAttention) parts.push(f.dpAttention.replace(/\bN\b/g, String(gpuCount)));
  else {
    if (tp > 1) parts.push(`${f.tensorParallel} ${tp}`);
    if (pp > 1 && f.pipelineParallel) parts.push(`${f.pipelineParallel} ${pp}`);
  }
  if (f.kvCacheDtype) parts.push(`${f.kvCacheDtype} ${f.kvCacheDtypeValues[kvFormat.id] ?? (kvFormat.id === "fp8" ? "fp8" : kvFormat.id === "nvfp4" ? "nvfp4" : "auto")}`);
  if (f.memoryUtilization) parts.push(`${f.memoryUtilization} ${(1 - reservePct / 100).toFixed(2)}`);
  const maxModelLen = f.maxModelLen ?? (legacy ? "--max-model-len" : undefined);
  if (maxModelLen) parts.push(`${maxModelLen} ${contextTokens}`);
  if (trt) parts.push(`${f.maxNumBatchedTokens} ${input.maxBatchedTokens ?? engine.runtime.maxNumBatchedTokens}`, `--config "$config_dir/trtllm.yaml"`);
  else if (input.maxBatchedTokens && f.maxNumBatchedTokens) parts.push(`${f.maxNumBatchedTokens} ${input.maxBatchedTokens}`);
  const ssmFlag = f.mambaSsmCacheDtype ?? (legacy ? "--mamba-ssm-cache-dtype" : undefined);
  if (model.ssmStateBytes === 4 && ssmFlag) parts.push(`${ssmFlag} float32`);
  const header = native
    ? ""
    : t(
        `# Le catalogue n'associe aucun checkpoint ${weightFormat.label} à ${model.name} (dépôt de référence : ${model.source ?? "?"}, format ${model.nativeWeightFormat.toUpperCase()}).\n# Remplacez la ligne suivante par un checkpoint ${weightFormat.label} existant et supporté.\n`,
        `# The catalogue maps no ${weightFormat.label} checkpoint to ${model.name} (reference repository: ${model.source ?? "?"}, ${model.nativeWeightFormat.toUpperCase()} format).\n# Replace the next line with an existing, supported ${weightFormat.label} checkpoint.\n`,
      );
  return { text: header + (trt ? trtConfig(input) : "") + parts.join(" \\\n  "), matchesScenario: native };
}

const checkpointPlaceholder = ({ weightFormat, model, lang }: EstimateInput) =>
  tr(lang ?? "fr")(`<checkpoint-${weightFormat.id}-de-${model.id}>`, `<checkpoint-${weightFormat.id}-of-${model.id}>`);

/**
 * YAML file passed to trtllm-serve --config, written by the command itself in a new directory: an existing
 * trtllm.yaml is never overwritten, and the server does not start if a step fails. The directory stays under
 * the current one, which the nodes of a multi-node launch usually share.
 */
function trtConfig(input: EstimateInput): string {
  const { mode, gpuCount, gpu } = input;
  const t = tr(input.lang ?? "fr");
  const yaml = ["enable_chunked_prefill: true"];
  if (mode === "dp-ep") yaml.push("enable_attention_dp: true");
  const kvCache = [
    ...(input.offloadGiBPerGpu ? [`  host_cache_size: ${Math.round(input.offloadGiBPerGpu * GIB)}`] : []),
    ...(input.model.ssmStateBytes === 4 ? ["  mamba_ssm_cache_dtype: float32"] : []),
  ];
  if (kvCache.length) yaml.push("kv_cache_config:", ...kvCache);
  const multiNode = gpuCount > gpu.maxGpusPerNode
    ? t("# Plusieurs nœuds : lancez la commande par srun / mpirun avec trtllm-llmapi-launch.\n", "# Several nodes: start the command through srun / mpirun with trtllm-llmapi-launch.\n")
    : "";
  return `${multiNode}config_dir=$(mktemp -d ./trtllm.XXXXXX) &&\ncat > "$config_dir/trtllm.yaml" <<'EOF' &&\n${yaml.join("\n")}\nEOF\n`;
}

/** mlx_lm.server: MLX checkpoint, or the original 16-bit one. There is no context-length option. */
function mlxCommand(input: EstimateInput): ReturnType<typeof launchCommand> {
  const { engine, model, weightFormat, kvFormat, contextTokens, gpuCount } = input;
  const t = tr(input.lang ?? "fr");
  if (gpuCount !== 1) return null;
  const bits = { "mlx-4bit": 4, "mlx-8bit": 8 }[weightFormat.id];
  const kvBits = engine.flags.kvCacheDtypeValues[kvFormat.id];
  const repo = model.checkpoints[weightFormat.id] ?? (weightFormat.id === model.nativeWeightFormat ? model.source : undefined);
  const lines = [
    t(
      `# Serveur que ses auteurs déconseillent en production. Aucune option ne limite le contexte : bornez les requêtes à ${contextTokens} tokens.`,
      `# Its authors advise against production use of this server. No option limits the context: keep requests within ${contextTokens} tokens.`,
    ),
  ];
  let target = repo ?? checkpointPlaceholder(input);
  if (bits && !repo) {
    target = `./${model.id}-${weightFormat.id}`;
    lines.push(`mlx_lm.convert --hf-path ${model.source ?? checkpointPlaceholder(input)} -q --q-bits ${bits} --q-group-size 64 --mlx-path ${target}`);
  }
  const slots = Math.max(1, estimate(input).activeSessions);
  const step = input.maxBatchedTokens ?? runtimeDefaults(engine, input.gpu, input.memoryGiBOverride, kvFormat.id).maxNumBatchedTokens;
  const parts = [
    `mlx_lm.server --model ${target}`,
    // One prompt at a time and no parked cache: what the memory estimate counts.
    `--decode-concurrency ${slots}`, "--prompt-concurrency 1", `--prefill-step-size ${step}`, "--prompt-cache-size 0",
  ];
  if (kvBits) parts.push(`--kv-bits ${kvBits}`, "--kv-group-size 64", "--quantized-kv-start 0");
  return { text: [...lines, parts.join(" \\\n  ")].join("\n"), matchesScenario: !!repo };
}

/** Ollama: server settings are environment variables; the context is allocated for each parallel request. */
function ollamaCommand(input: EstimateInput): ReturnType<typeof launchCommand> {
  const { engine, model, weightFormat, kvFormat, contextTokens, gpuCount, gpu } = input;
  const t = tr(input.lang ?? "fr");
  const dtype = engine.flags.kvCacheDtypeValues[kvFormat.id];
  if (!dtype || gpuCount > gpu.maxGpusPerNode || input.offloadGiBPerGpu) return null;
  const env = [
    `OLLAMA_CONTEXT_LENGTH=${contextTokens}`, `OLLAMA_NUM_PARALLEL=${engine.runtime.maxNumSeqs}`,
    "OLLAMA_FLASH_ATTENTION=1", `OLLAMA_KV_CACHE_TYPE=${dtype}`,
    ...(gpuCount > 1 ? ["OLLAMA_SCHED_SPREAD=1"] : []),
  ];
  const batch = input.maxBatchedTokens ?? engine.runtime.maxNumBatchedTokens;
  return {
    text: [
      t(
        `# Fournissez le GGUF ${weightFormat.label} et rendez visibles uniquement les GPU sélectionnés (${gpuCount}).`,
        `# Supply the ${weightFormat.label} GGUF and expose only the selected GPUs (${gpuCount}).`,
      ),
      `${env.join(" ")} ollama serve`,
      t("# Dans un autre terminal :", "# In another terminal:"),
      // New file next to the GGUF: FROM is relative to the Modelfile, and an existing Modelfile is never overwritten.
      [
        "modelfile=$(mktemp ./Modelfile.XXXXXX)",
        `printf 'FROM ./model.gguf\\nPARAMETER num_batch ${batch}\\n' > "$modelfile"`,
        `ollama create ${model.id} -f "$modelfile"`,
        `ollama run ${model.id} ""`,
      ].join(" &&\n"),
      t("# Ollama peut placer des couches sur le CPU sans échouer : vérifiez « 100% GPU ».", "# Ollama may place layers on the CPU without failing: check for \"100% GPU\"."),
      "ollama ps",
    ].join("\n"),
    matchesScenario: false,
  };
}
