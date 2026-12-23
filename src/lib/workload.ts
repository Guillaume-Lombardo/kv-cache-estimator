import { collectIssues, estimate, hardwareCompatible, type EstimateInput, type ParallelMode } from "./calc";
import type { AppConfig, GpuSpec } from "./config-schema";
import { gpuGroupOf } from "./gpu-groups";
import { comparePlans, deploymentNodes, recommend, type Strategy } from "./strategies";
import { tr } from "./i18n";
import { estimatePerf, type PerfEstimate } from "./perf";
import { formatsFor, gpuCountOptions, instanceInputs, type SizingBase } from "./planning";
import { DEFAULT_TARGET_SESSIONS, type Scenario, type Workload } from "./scenario";

/**
 * Workload analysis: steady-state load of one serving instance (the selected GPUs) for an average request
 * of `inputTokens` + `outputTokens` arriving at `requestsPerSec`, against TTFT and ITL targets.
 *
 * First-order model, no queueing theory:
 * - KV memory: each resident request holds on average input + output / 2 tokens (paged KV), or its full
 *   context when the engine does not page the KV cache (llama.cpp slots, contiguous MLX caches);
 *   concurrency is capped by that capacity and by the engine's maxNumSeqs.
 * - Prefills share the instance's time with decoding (chunked prefill): they use a fraction
 *   u = rate × amortized prefill service time, which slows compute-bound steps by 1 / (1 - u).
 * - TTFT = single-request prefill time / (1 - u); ITL = decoding step time at the resulting concurrency.
 * - Concurrency follows Little's law: rate × (TTFT + output tokens × ITL), solved by fixed point.
 * Replicas: identical instances behind a router (llm-d) share the rate evenly.
 */

export interface InstanceLoad {
  requestsPerSec: number;
  /** Requests resident at once (prefilling or decoding). */
  concurrency: number;
  /** Concurrency allowed by KV memory and maxNumSeqs at the average request length. */
  capacity: number;
  /** Fraction of the instance's time taken by prefills. */
  prefillUtil: number;
  ttftSeconds: number;
  itlMs: number;
  outputTokPerSec: number;
  /** Limits exceeded at this rate. */
  over: { memory: boolean; prefill: boolean; ttft: boolean; itl: boolean };
  ok: boolean;
}

export interface InstanceModel {
  input: EstimateInput;
  /** Average resident tokens per request. */
  avgTokens: number;
  /** Resident requests before the scheduler cap, at the average length. */
  kvCapacity: number;
  capacity: number;
  perf: PerfEstimate;
  /** Prefill time of one prompt on an idle instance, in seconds. */
  singlePrefillSeconds: number;
  prefillServiceSeconds: number;
  /** KV of one prompt across the instance (with replication), in bytes: transferred in P/D disaggregation. */
  promptKvBytes: number;
  /** Prompts admitted by KV memory and the prefill scheduler. */
  promptCapacity: number;
}

export type Infeasible = "invalid-config" | "request-exceeds-context" | "no-memory" | "ttft-unreachable" | "itl-unreachable";

export function instanceModel(cfg: AppConfig, input: EstimateInput, w: Workload): InstanceModel {
  const avgTokens = Math.max(1, Math.round(w.inputTokens + w.outputTokens / 2));
  const avgInput = { ...input, contextTokens: avgTokens };
  const est = estimate(avgInput);
  const perf = estimatePerf(avgInput, est, cfg.performance);
  // Without paging, a request occupies its full context slot whatever its actual length.
  const resident = input.engine.features.kvPaging === false ? estimate(input) : est;
  const promptInput = { ...input, contextTokens: w.inputTokens };
  const promptEst = estimate(promptInput);
  const prompt = estimatePerf(promptInput, promptEst, cfg.performance);
  return {
    input,
    avgTokens,
    kvCapacity: resident.sessions,
    capacity: resident.activeSessions,
    perf,
    singlePrefillSeconds: prompt.prefillSeconds,
    prefillServiceSeconds: prompt.prefillServiceSeconds,
    promptKvBytes: promptEst.kv.perRequestClusterBytes,
    promptCapacity: promptEst.activeSessions,
  };
}

/** Steady state of one instance at `rps`. withPrefill = false: decode-only instance of a P/D deployment. */
export function instanceLoad(m: InstanceModel, w: Workload, rps: number, withPrefill = true): InstanceLoad {
  const u = withPrefill ? rps * m.prefillServiceSeconds : 0;
  const base = { requestsPerSec: rps, capacity: m.capacity, prefillUtil: u, outputTokPerSec: rps * w.outputTokens };
  if (u >= 1) {
    return { ...base, concurrency: Infinity, ttftSeconds: Infinity, itlMs: Infinity, over: { memory: true, prefill: true, ttft: true, itl: true }, ok: false };
  }
  const ttftSeconds = withPrefill ? m.singlePrefillSeconds / (1 - u) : 0;
  const stepS = (c: number) => m.perf.at(Math.max(1, Math.ceil(c)), u).stepMs / 1000;
  // Iterates rise monotonically to the smallest fixed point. Stop once they pass the capacity; a load that
  // has not settled after many steps sits at the edge of stability and is rejected.
  let c = rps * (ttftSeconds + w.outputTokens * stepS(1));
  let converged = false;
  for (let i = 0; i < 2000 && c <= m.capacity; i++) {
    const next = rps * (ttftSeconds + w.outputTokens * stepS(c));
    converged = Math.abs(next - c) <= 1e-3 * Math.max(1, c);
    c = next;
    if (converged) break;
  }
  const itlMs = stepS(c) * 1000;
  const over = { memory: !converged || c > m.capacity, prefill: false, ttft: ttftSeconds > w.ttftSeconds, itl: itlMs > w.itlMs };
  return { ...base, concurrency: c, ttftSeconds, itlMs, over, ok: !over.memory && !over.ttft && !over.itl };
}

/** Smallest replica count for which `ok(replicas)` holds (monotone), or null beyond `max`. */
function minReplicas(ok: (r: number) => boolean, max = 1 << 16): number | null {
  if (ok(1)) return 1;
  let lo = 1;
  let hi = 2;
  while (!ok(hi)) {
    lo = hi;
    hi *= 2;
    if (hi > max) return null;
  }
  while (hi - lo > 1) {
    const mid = Math.floor((lo + hi) / 2);
    if (ok(mid)) hi = mid;
    else lo = mid;
  }
  return hi;
}

export interface AggregatedPlan {
  replicas: number;
  gpus: number;
  load: InstanceLoad;
}

export interface DisaggregatedPlan {
  prefillReplicas: number;
  decodeReplicas: number;
  gpus: number;
  /** Prefill pool: TTFT including the KV transfer. */
  ttftSeconds: number;
  prefillUtil: number;
  kvTransferSeconds: number;
  /** KV traffic from the prefill pool to the decode pool, in bytes per second. */
  kvTrafficBytesPerSec: number;
  decode: InstanceLoad;
}

export interface Cost {
  usdPerHour: number;
  usdPerMillionOutput: number;
  usdPerMillionTotal: number;
}

export interface WorkloadAnalysis {
  model: InstanceModel;
  /** All of the traffic on one instance. */
  single: InstanceLoad;
  aggregated: AggregatedPlan | null;
  disaggregated: DisaggregatedPlan | null;
  /** Why no replica count meets the targets. */
  infeasible: Infeasible | null;
  priceUsdPerHour: number | undefined;
  cost: { aggregated: Cost | null; disaggregated: Cost | null };
}

export function costOf(gpus: number, price: number | undefined, w: Workload): Cost | null {
  if (!price) return null;
  const usdPerHour = gpus * price;
  const perHourTokens = (tokens: number) => w.requestsPerSec * tokens * 3600;
  return {
    usdPerHour,
    usdPerMillionOutput: (usdPerHour / perHourTokens(w.outputTokens)) * 1e6,
    usdPerMillionTotal: (usdPerHour / perHourTokens(w.inputTokens + w.outputTokens)) * 1e6,
  };
}

/** Why the workload cannot be served with this instance whatever the replica count, if so. */
function infeasibility(cfg: AppConfig, m: InstanceModel, w: Workload): Infeasible | null {
  const input = m.input;
  if (collectIssues(input, estimate(input), cfg.weightFormats).some((i) => i.severity === "error")) return "invalid-config";
  if (w.inputTokens + w.outputTokens > m.input.contextTokens) return "request-exceeds-context";
  if (m.capacity < 1) return "no-memory";
  if (m.singlePrefillSeconds > w.ttftSeconds) return "ttft-unreachable";
  if (m.perf.at(1).stepMs > w.itlMs) return "itl-unreachable";
  return null;
}

function disaggregate(cfg: AppConfig, m: InstanceModel, w: Workload): DisaggregatedPlan | null {
  const n = m.input.gpuCount;
  const rps = w.requestsPerSec;
  const networkBytesPerSec = n * cfg.performance.networkGBsPerGpu * 1e9;
  const kvTransferSeconds = m.promptKvBytes / networkBytesPerSec;
  const kvTrafficBytesPerSec = rps * m.promptKvBytes;
  // Each pool must sustain the full KV stream, outbound for prefill and inbound for decode.
  const networkOk = (replicas: number) => kvTrafficBytesPerSec <= replicas * networkBytesPerSec;
  const prefillOk = (rps: number) => {
    const u = rps * m.prefillServiceSeconds;
    if (u >= 1) return null;
    const ttft = m.singlePrefillSeconds / (1 - u) + kvTransferSeconds;
    // Prompts in flight hold their KV until it reaches the decode pool.
    if (rps * ttft > m.promptCapacity || ttft > w.ttftSeconds) return null;
    return { u, ttft };
  };
  const prefillReplicas = minReplicas((r) => networkOk(r) && prefillOk(rps / r) !== null);
  const decodeReplicas = minReplicas((r) => networkOk(r) && instanceLoad(m, w, rps / r, false).ok);
  if (prefillReplicas === null || decodeReplicas === null) return null;
  const p = prefillOk(rps / prefillReplicas)!;
  return {
    prefillReplicas,
    decodeReplicas,
    gpus: (prefillReplicas + decodeReplicas) * n,
    ttftSeconds: p.ttft,
    prefillUtil: p.u,
    kvTransferSeconds,
    kvTrafficBytesPerSec,
    decode: instanceLoad(m, w, rps / decodeReplicas, false),
  };
}

export function analyzeWorkload(cfg: AppConfig, input: EstimateInput, w: Workload, priceUsdPerHour = input.gpu.priceUsdPerHour): WorkloadAnalysis {
  const m = instanceModel(cfg, input, w);
  const single = instanceLoad(m, w, w.requestsPerSec);
  const infeasible = infeasibility(cfg, m, w);
  let aggregated: AggregatedPlan | null = null;
  let disaggregated: DisaggregatedPlan | null = null;
  if (!infeasible) {
    const replicas = minReplicas((r) => instanceLoad(m, w, w.requestsPerSec / r).ok);
    if (replicas !== null) aggregated = { replicas, gpus: replicas * input.gpuCount, load: instanceLoad(m, w, w.requestsPerSec / replicas) };
    if (input.engine.features.disaggregation !== false) disaggregated = disaggregate(cfg, m, w);
  }
  return {
    model: m,
    single,
    aggregated,
    disaggregated,
    infeasible,
    priceUsdPerHour,
    cost: { aggregated: aggregated && costOf(aggregated.gpus, priceUsdPerHour, w), disaggregated: disaggregated && costOf(disaggregated.gpus, priceUsdPerHour, w) },
  };
}

export interface WorkloadSizingRow {
  gpu: GpuSpec;
  /** GPUs per instance (null: no configuration meets the targets). */
  gpuCount: number | null;
  mode: ParallelMode;
  tp: number;
  weightFormat: string;
  kvFormat: string;
  replicas: number;
  /** Total GPUs, aggregated serving. */
  gpus: number | null;
  /** Total GPUs with prefill/decode disaggregation on the same instance shape. */
  disaggregatedGpus: number | null;
  itlMs: number | null;
  ttftSeconds: number | null;
  cost: Cost | null;
  note?: string;
}

export type SizingObjective = "load" | "sessions";
export type SizingSort = "cost" | "gpus";

export interface DeploymentSizingRow extends WorkloadSizingRow {
  pp: number;
  priceSource: "override" | "catalogue" | "missing";
  unitPriceUsdPerHour: number | null;
  /** Smallest unused fraction of the objective's limits. */
  headroom: number | null;
  limitingFactor: "capacity" | "prefill" | "ttft" | "itl" | null;
  kvCapacityPerInstance: number;
  schedulerLimitPerInstance: number;
  /** Capacity across all replicas, at the objective's request length. */
  capacity: number;
  /** Required concurrency across replicas (sessions: the requested target). */
  concurrency: number;
}

const pipeline = (r: WorkloadSizingRow) => r.mode === "tp-pp" && r.gpuCount !== null && r.gpuCount / r.tp > 1;

/** Reachable rows first; missing prices follow known prices in cost order. */
export function sortSizingRows<T extends WorkloadSizingRow>(rows: T[], sort: SizingSort = "cost"): T[] {
  const price = (r: T) => r.cost?.usdPerHour ?? Infinity;
  const costDifference = (a: T, b: T) => price(a) === price(b) ? 0 : price(a) < price(b) ? -1 : 1;
  return [...rows].sort((a, b) =>
    Number(a.gpus === null) - Number(b.gpus === null) ||
    (sort === "cost" ? costDifference(a, b) : 0) ||
    (a.gpus ?? Infinity) - (b.gpus ?? Infinity) ||
    costDifference(a, b) || Number(pipeline(a)) - Number(pipeline(b)) ||
    a.gpu.name.localeCompare(b.gpu.name),
  );
}

interface SizingOptions {
  objective: SizingObjective;
  targetSessions?: number;
  sort?: SizingSort;
  baseGpuId?: string;
  priceOverride?: number;
  strategy?: Strategy;
}

/** One pass per card the engine runs this model on. Each layout uses its minimum feasible replica count. */
function deploymentChoices(cfg: AppConfig, base: SizingBase, w: Workload, options: SizingOptions) {
  const t = tr(base.lang ?? "fr");
  const target = Math.max(1, Math.ceil(options.targetSessions ?? 1));
  return cfg.gpus.filter((gpu) => hardwareCompatible(base.engine, gpu, base.model)).map((gpu): Record<Strategy, DeploymentSizingRow> => {
    const { wfId, kfId, notes } = formatsFor(cfg, base, gpu);
    const override = gpu.id === options.baseGpuId ? options.priceOverride : undefined;
    const price = override ?? gpu.priceUsdPerHour;
    const pricing: Pick<DeploymentSizingRow, "priceSource" | "unitPriceUsdPerHour"> = {
      unitPriceUsdPerHour: price ?? null,
      priceSource: override ? "override" : price ? "catalogue" : "missing",
    };
    const candidates: DeploymentSizingRow[] = [];
    let cheapest: DeploymentSizingRow | undefined;
    let simplest: DeploymentSizingRow | undefined;
    for (const n of gpuCountOptions(cfg, gpu, base.model, base.engine)) {
      // A larger layout may use fewer nodes by packing replicas better.
      // Stop only beyond the current node budget and the TP alternative note.
      if (simplest) {
        const singleNodeTp = deploymentNodes(simplest) === 1 && simplest.mode === "tp-pp" && simplest.pp === 1;
        if (n > simplest.gpus! * 1.1 && (singleNodeTp || n > deploymentNodes(simplest) * gpu.maxGpusPerNode)) break;
      }
      for (const input of instanceInputs(cfg, base, gpu, n, options.baseGpuId)) {
        const est = estimate(input);
        if (est.activeSessions < 1) continue;
        const issues = collectIssues(input, est, cfg.weightFormats);
        if (issues.some((i) => i.severity === "error")) continue;
        const limits: [NonNullable<DeploymentSizingRow["limitingFactor"]>, number][] = [];
        let kvCapacityPerInstance = est.sessions;
        let replicas: number, capacity: number, concurrency: number, ttftSeconds: number, itlMs: number;
        let cost: Cost | null, disaggregatedGpus: number | null = null;
        if (options.objective === "load") {
          const plan = analyzeWorkload(cfg, input, w, price);
          if (!plan.aggregated) continue;
          const agg = plan.aggregated;
          replicas = agg.replicas;
          kvCapacityPerInstance = plan.model.kvCapacity;
          capacity = replicas * plan.model.capacity;
          concurrency = replicas * agg.load.concurrency;
          ttftSeconds = agg.load.ttftSeconds;
          itlMs = agg.load.itlMs;
          limits.push(["prefill", agg.load.prefillUtil], ["ttft", ttftSeconds / w.ttftSeconds], ["itl", itlMs / w.itlMs]);
          cost = plan.cost.aggregated;
          disaggregatedGpus = plan.disaggregated?.gpus ?? null;
        } else {
          replicas = Math.ceil(target / est.activeSessions);
          capacity = replicas * est.activeSessions;
          concurrency = target;
          const perf = estimatePerf(input, est, cfg.performance);
          const rate = perf.at(Math.ceil(target / replicas));
          ttftSeconds = perf.prefillSeconds;
          itlMs = rate.stepMs;
          const usdPerHour = price ? replicas * n * price : null;
          // Saturated decode throughput at the requested concurrency; no arrival-rate or SLO assumption.
          const usdPerMillion = usdPerHour === null ? null : usdPerHour / (replicas * rate.tokPerSecTotal * 3600) * 1e6;
          cost = usdPerHour === null ? null : { usdPerHour, usdPerMillionOutput: usdPerMillion!, usdPerMillionTotal: usdPerMillion! };
        }
        limits.unshift(["capacity", concurrency / capacity]);
        const [limitingFactor, used] = limits.reduce((a, b) => b[1] > a[1] ? b : a);
        if (!Number.isFinite(used) || !Number.isSafeInteger(replicas * n) || !Number.isFinite(capacity)) continue;
        if (cost && !Number.isFinite(cost.usdPerHour)) cost = null;
        const row: DeploymentSizingRow = {
          ...pricing, limitingFactor, headroom: 1 - used,
          gpu, gpuCount: n, mode: input.mode, tp: input.tp, weightFormat: wfId, kvFormat: kfId,
          pp: est.pp, kvCapacityPerInstance, schedulerLimitPerInstance: est.schedulerLimit,
          replicas, gpus: replicas * n, capacity, concurrency, ttftSeconds, itlMs, cost, disaggregatedGpus,
          note: [...notes, ...(issues.some((i) => i.unverifiedParallelism) ? [t("parallélisme non vérifié", "unverified parallelism")] : [])].join(", ") || undefined,
        };
        candidates.push(row);
        if (!cheapest || comparePlans(row, cheapest, "cost") < 0) cheapest = row;
        if (!simplest || comparePlans(row, simplest, "simplicity") < 0) simplest = row;
      }
    }
    if (!cheapest || !simplest) {
      const unavailable: DeploymentSizingRow = {
        ...pricing, headroom: null, limitingFactor: null,
        gpu, gpuCount: null, mode: "tp-pp", tp: 1, weightFormat: wfId, kvFormat: kfId,
        pp: 1, kvCapacityPerInstance: 0, schedulerLimitPerInstance: 0,
        replicas: 0, gpus: null, capacity: 0, concurrency: 0, disaggregatedGpus: null, itlMs: null, ttftSeconds: null, cost: null,
        note: [...notes, t("objectifs inatteignables", "targets unreachable")].join(", "),
      };
      return { cost: unavailable, simplicity: unavailable, headroom: unavailable };
    }
    const minimum = cheapest.gpus;
    const headroom = recommend(candidates.filter((r) => r.gpus === minimum), "headroom")!;
    // Keep diagnostics on every selected shape, including alternatives shared by strategies.
    for (const best of new Set([cheapest, simplest, headroom])) {
      if (price && pipeline(best) && candidates.some((r) => r.mode === "tp-pp" && !pipeline(r) &&
          r.gpus! >= best.gpus! * 0.9 && r.gpus! <= best.gpus! * 1.1)) {
        best.note = [best.note, t("PP > 1 : TP seul avec répliques disponible à coût ± 10 %", "PP > 1: TP-only replicas available within 10% cost")].filter(Boolean).join(", ");
      }
    }
    return { cost: cheapest, simplicity: simplest, headroom };
  });
}

export function sizeForDeployment(cfg: AppConfig, base: SizingBase, w: Workload, options: SizingOptions): DeploymentSizingRow[] {
  return sortSizingRows(deploymentChoices(cfg, base, w, options).map((c) => c[options.strategy ?? "cost"]), options.sort);
}

/** Shared scenario defaults and card-specific overrides for the sizing table and reports. */
export function sizeScenario(cfg: AppConfig, input: EstimateInput, scenario: Scenario, sort: SizingSort = "cost") {
  const objective = scenario.sizingObjective ?? "load";
  const targetSessions = scenario.targetSessions ?? DEFAULT_TARGET_SESSIONS;
  const { strategy = "cost", group = "all" } = scenario;
  const gpus = cfg.gpus.filter((gpu) => group === "all" || gpuGroupOf(gpu) === group);
  // Left out rather than shown as unreachable: no count of these cards can run the engine.
  const incompatible = gpus.filter((gpu) => !hardwareCompatible(input.engine, gpu, input.model));
  const choices = deploymentChoices({ ...cfg, gpus },
    { ...input, weightFormatId: input.weightFormat.id, kvFormatId: input.kvFormat.id }, scenario.workload,
    { objective, targetSessions, sort, baseGpuId: input.gpu.id, priceOverride: scenario.priceUsd });
  const rows = sortSizingRows(choices.map((c) => c[strategy]), sort);
  const recommendations = {
    cost: recommend(choices.map((c) => c.cost), "cost"),
    simplicity: recommend(choices.map((c) => c.simplicity), "simplicity"),
    headroom: recommend(choices.map((c) => c.headroom), "headroom"),
  };
  return { objective, targetSessions, strategy, group, rows, recommendations, incompatible };
}

/** Compatible workload-only entry point used by comparison and existing callers. */
export function sizeForWorkload(cfg: AppConfig, base: SizingBase, w: Workload, baseGpuId?: string, priceOverride?: number): WorkloadSizingRow[] {
  return sizeForDeployment(cfg, base, w, { objective: "load", baseGpuId, priceOverride });
}
