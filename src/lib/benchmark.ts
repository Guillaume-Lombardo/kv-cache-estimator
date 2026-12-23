import { z } from "zod";
import { collectIssues, estimate, GIB } from "./calc";
import type { AppConfig } from "./config-schema";
import { estimatePerf } from "./perf";
import { resolveScenario, scenarioFromQuery } from "./scenario";

const label = z.string().min(1).refine((s) => s.trim() === s);
const positive = z.int().positive();
const scenario = z.strictObject({
  model: label, gpu: label, n: positive, tp: positive, eng: label, w: label, kv: label,
  ctx: positive, mbt: positive, r: z.number().min(0).max(50),
});
const point = z.discriminatedUnion("metric", [
  z.strictObject({ metric: z.literal("kvBudgetGiBPerGpu"), batch: z.literal(0), cudaGraphsInBudget: z.boolean() }),
  z.strictObject({ metric: z.literal("prefillMs"), batch: z.literal(1) }),
  z.strictObject({ metric: z.literal("decodeStepMs"), batch: positive }),
]);
const run = z.strictObject({
  source: label, checkpoint: label, engineVersion: label, environment: label,
  statistic: z.literal("sample"), split: z.enum(["compare", "fit", "validation"]),
  value: z.number().positive(),
});
const corpus = z.array(z.strictObject({
  id: label, scenario, point, observation: run.optional(),
})).min(1);
type Row = z.infer<typeof corpus>[number];

function predict(cfg: AppConfig, row: Row) {
  const { id, point, scenario: params } = row;
  const query = Object.fromEntries(Object.entries(params).map(([k, v]) => [k, String(v)]));
  const { scenario, adjustments } = scenarioFromQuery(cfg, cfg.models, query);
  if (adjustments.length) throw new Error(`${id}: rejected adjustments ${JSON.stringify(adjustments)}`);
  if (params.tp !== params.n) throw new Error(`${id}: only pure tensor parallelism is supported`);
  const input = resolveScenario(cfg, cfg.models, scenario, "en");
  if (!input) throw new Error(`${id}: unknown scenario`);
  if (params.n > input.gpu.maxGpusPerNode) throw new Error(`${id}: only one node is supported`);
  if (point.metric === "kvBudgetGiBPerGpu" && params.eng !== "vllm")
    throw new Error(`${id}: startup KV budget requires vLLM`);
  // Older workers profile the KV budget before capturing graphs.
  if (point.metric === "kvBudgetGiBPerGpu" && !point.cudaGraphsInBudget)
    input.engine = { ...input.engine, memory: { ...input.engine.memory, cudaGraphGiB: 0 } };
  const est = estimate(input);
  const issues = collectIssues(input, est, cfg.weightFormats);
  const errors = issues.filter((i) => i.severity === "error");
  if (errors.length) throw new Error(`${id}: ${errors.map((i) => i.code).join(", ")}`);
  if (point.batch > est.activeSessions || point.batch > params.mbt)
    throw new Error(`${id}: batch exceeds active sessions or token budget`);
  const warnings = issues.filter((i) => i.severity === "warning").map((i) => i.code);
  if (point.metric === "kvBudgetGiBPerGpu")
    return { predicted: est.memory.freeForKvPerGpuBytes / GIB, warnings };

  const perf = estimatePerf(input, est, cfg.performance);
  const decode = perf.at(point.batch);
  const prefill = point.metric === "prefillMs";
  return {
    predicted: prefill ? perf.prefillSeconds * 1000 : decode.stepMs,
    operationSeconds: prefill ? perf.prefill : decode.seconds,
    assumptions: perf.assumptions, warnings,
  };
}

function errorPct(predicted: number, measured: number) {
  return 100 * (predicted - measured) / measured;
}

/** One multiplicative fit per exact operating point, never across shapes or versions. */
export function benchmark(cfg: AppConfig, data: unknown) {
  const ids = new Set<string>();
  const sources = new Set<string>();
  const fits = new Map<string, number[]>();
  const rows = corpus.parse(data).map((row) => {
    const { id, observation: obs } = row;
    if (ids.has(id)) throw new Error(`${id}: duplicate id`);
    ids.add(id);
    const prediction = predict(cfg, row);
    if (!obs) return { row, prediction };
    if (sources.has(obs.source)) throw new Error(`${id}: duplicate observation source`);
    sources.add(obs.source);
    // Strict object schemas give the scenario and point a canonical property order.
    const key = JSON.stringify([row.scenario, row.point, obs.checkpoint, obs.engineVersion, obs.environment]);
    if (obs.split === "fit") {
      const ratios = fits.get(key) ?? [];
      ratios.push(obs.value / prediction.predicted);
      fits.set(key, ratios);
    }
    return { row, prediction, key };
  });

  const factors = new Map<string, number>();
  for (const [key, ratios] of fits) {
    ratios.sort((a, b) => a - b);
    const i = Math.floor(ratios.length / 2);
    factors.set(key, ratios.length % 2 ? ratios[i] : (ratios[i - 1] + ratios[i]) / 2);
  }
  return rows.map(({ row, prediction, key }) => {
    const obs = row.observation;
    if (!obs || !key) return { ...row, ...prediction, rawErrorPct: null, calibration: null };
    const factor = obs.split === "compare" ? undefined : factors.get(key);
    const calibrated = factor === undefined ? null : prediction.predicted * factor;
    const rawErrorPct = errorPct(prediction.predicted, obs.value);
    const calibratedErrorPct = calibrated === null ? null : errorPct(calibrated, obs.value);
    if (![rawErrorPct, calibratedErrorPct, calibrated, factor].every((v) => v == null || Number.isFinite(v)))
      throw new Error(`${row.id}: numeric overflow`);
    return {
      ...row, ...prediction, rawErrorPct,
      calibration: factor === undefined ? null : { fitCount: fits.get(key)!.length, factor, calibrated, calibratedErrorPct },
    };
  });
}
