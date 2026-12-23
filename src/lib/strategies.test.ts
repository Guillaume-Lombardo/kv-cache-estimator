import { describe, expect, it, vi } from "vitest";
import { GET } from "../app/api/estimate/route";
import { estimate } from "./calc";
import { localize } from "./i18n";
import { parseConfigFile } from "./load-config";
import * as planning from "./planning";
import { buildReport } from "./report";
import { resolveScenario, scenarioFromQuery, scenarioToQuery } from "./scenario";
import { deploymentNodes, STRATEGIES } from "./strategies";
import { analyzeWorkload, sizeScenario } from "./workload";

describe("catalogue strategies", async () => {
  const result = await parseConfigFile("config/estimator.yaml");
  if (!result.ok) throw new Error(result.error);
  const cfg = localize(result.config, "en");
  const s = scenarioFromQuery(cfg, cfg.models, { model: "qwen3-32b", gpu: "h100", ctx: "32768", obj: "sessions" }).scenario;
  const input = resolveScenario(cfg, cfg.models, s, "en")!;
  const card = input.gpu;
  const one = { ...cfg, gpus: [card] };

  it("looks beyond the cheapest pipeline for a single-node TP deployment", () => {
    const { cost, simplicity, headroom } = sizeScenario(one, input, s).recommendations;
    expect(cost).toMatchObject({ gpus: 5, pp: 5, cost: { usdPerHour: 16.5 } });
    expect(simplicity).toMatchObject({ gpus: 8, replicas: 1, tp: 8, pp: 1 });
    expect(simplicity!.cost!.usdPerHour).toBeCloseTo(26.4);
    expect(headroom!.gpus).toBe(5);
    expect(headroom!.headroom).toBeCloseTo(1 - 32 / headroom!.capacity);
    expect(headroom!.limitingFactor).toBe("capacity");
  });

  it("bounds simplicity by fleet nodes even when a single-node replica barely fits", () => {
    const scenario = scenarioFromQuery(cfg, cfg.models, {
      model: "deepseek-v3.2", group: "pcie", obj: "sessions", ns: "500", ctx: "32768", strategy: "simplicity",
    }).scenario;
    const { recommendations, rows } = buildReport(cfg, cfg.models, scenario, "en")!.sizing;
    expect(recommendations.simplicity).toMatchObject({ gpuId: "rtx-pro-6000", plan: { gpus: 32, nodes: 4, replicas: 1 } });
    expect(rows).toContainEqual(recommendations.simplicity);
    const row = sizeScenario(one, input, s).recommendations.cost!;
    expect(deploymentNodes({ ...row, gpuCount: 3, replicas: 5 })).toBe(3);
    expect(deploymentNodes({ ...row, gpuCount: 9, replicas: 2 })).toBe(4);
  });

  it("prioritizes fleet size over avoiding inter-node communication", () => {
    const scenario = scenarioFromQuery(cfg, cfg.models, {
      model: "qwen2.5-72b", group: "pcie", obj: "sessions", ns: "500", ctx: "32768", strategy: "simplicity",
    }).scenario;
    const { simplicity } = buildReport(cfg, cfg.models, scenario, "en")!.sizing.recommendations;
    expect(simplicity?.plan).toMatchObject({ nodes: 8, nodesPerInstance: 8, tp: 4, pp: 16 });
  });

  it("returns three distinct winners and finds extra capacity without extra GPUs", () => {
    const scenario = { ...s, targetSessions: 80 };
    const { recommendations } = sizeScenario(cfg, input, scenario);
    expect(STRATEGIES.map((id) => recommendations[id]!.gpu.id)).toEqual(["mi300x", "mi325x", "b300"]);
    const { cost, headroom } = sizeScenario(one, input, scenario).recommendations;
    expect(cost).toMatchObject({ gpus: 12, replicas: 3, capacity: 81 });
    expect(headroom).toMatchObject({ gpus: 12, replicas: 2, capacity: 84 });
  });

  it("compares all replicas at the requested load and reports the tightest constraint", () => {
    const workload = { ...s.workload, requestsPerSec: 30 };
    const { recommendations } = sizeScenario(one, input, { ...s, workload, sizingObjective: "load", priceUsd: 2 });
    for (const plan of Object.values(recommendations)) {
      const row = plan!;
      const chosen = { ...input, gpuCount: row.gpuCount!, mode: row.mode, tp: row.tp };
      const agg = analyzeWorkload(one, chosen, workload).aggregated!;
      expect(agg.load.ok).toBe(true);
      expect(row.cost!.usdPerHour).toBe(2 * agg.gpus);
      expect(row.headroom).toBeCloseTo(1 - Math.max(agg.load.concurrency / agg.load.capacity,
        agg.load.prefillUtil, agg.load.itlMs / workload.itlMs, agg.load.ttftSeconds / workload.ttftSeconds));
    }
    expect(recommendations.cost!.replicas).toBeGreaterThan(1);
  });

  it("leaves cost unranked without prices and suppresses catalogue notes for overrides", () => {
    const custom = { ...cfg, gpus: [{ ...card, priceUsdPerHour: undefined, priceNote: "old quote" }] };
    const report = (priceUsd?: number) => buildReport(custom, cfg.models, { ...s, priceUsd }, "en")!.sizing;
    const { recommendations } = report();
    expect(recommendations.cost).toBeNull();
    expect(recommendations.simplicity).toMatchObject({ pricing: { source: "missing", note: null }, plan: { cost: null } });
    expect(report(2).recommendations.cost).toMatchObject({
      pricing: { source: "override", usdPerGpuHour: 2, note: null }, plan: { cost: { usdPerHour: 10 } },
    });
    const mixed = { ...custom, gpus: [...custom.gpus, { ...card, id: "priced", priceNote: "test quote" }] };
    expect(buildReport(mixed, cfg.models, s, "en")!.sizing.recommendations.cost)
      .toMatchObject({ gpuId: "priced", pricing: { source: "catalogue", note: "test quote" } });
  });

  it("breaks ties by stable ID regardless of catalogue order or localized name", () => {
    const other = { ...card, id: "alpha", name: "Z" };
    for (const gpus of [[card, other], [other, card]]) {
      const { recommendations } = sizeScenario({ ...cfg, gpus }, input, s);
      for (const id of STRATEGIES) expect(recommendations[id]!.gpu.id).toBe("alpha");
    }
  });

  it("rejects blocked engine layouts, impossible loads and empty groups", () => {
    const none = { cost: null, simplicity: null, headroom: null };
    const engine = { ...input.engine, features: { ...input.engine.features, tensorParallel: false, pipelineParallel: false } };
    expect(estimate({ ...input, engine, gpuCount: 1, tp: 1 }).activeSessions).toBe(0);
    expect(sizeScenario(one, { ...input, engine }, s).recommendations).toEqual(none);
    expect(sizeScenario(cfg, input, { ...s, sizingObjective: "load", workload: { ...s.workload, itlMs: 0.0001 } }).recommendations).toEqual(none);
    expect(sizeScenario(one, input, { ...s, group: "pcie" })).toMatchObject({ rows: [], recommendations: none });
  });

  it("evaluates a one-GPU solution just once across all three strategies", () => {
    const small = { ...input, model: cfg.models.find((m) => m.id === "qwen3-8b")! };
    const shapes = vi.spyOn(planning, "instanceInputs");
    try {
      const result = sizeScenario({ ...one, intermediateGpuCounts: [] }, small, { ...s, targetSessions: 1 });
      expect(result.recommendations.cost?.gpus).toBe(1);
      expect(shapes).toHaveBeenCalledTimes(1);
    } finally {
      shapes.mockRestore();
    }
  });

  it("preserves old links and normalizes new parameters", () => {
    expect(scenarioToQuery(s)).not.toMatch(/strategy|group/);
    const parsed = scenarioFromQuery(cfg, cfg.models, { strategy: "bad", group: "bad" });
    expect(parsed.scenario).toMatchObject({ strategy: "cost", group: "all" });
    expect(parsed.adjustments.map((a) => a.parameter)).toEqual(["strategy", "group"]);
  });

  it("round-trips the filtered strategy through API and export without changing reference confidence", async () => {
    const scenario = { ...s, strategy: "simplicity", group: "amd-dc" } as const;
    const report = buildReport(cfg, cfg.models, scenario, "en")!;
    expect(report.confidence).toEqual(buildReport(cfg, cfg.models, s, "en")!.confidence);
    const { rows, recommendations } = report.sizing;
    expect(rows).toContainEqual(recommendations.simplicity);
    expect(rows.every((r) => cfg.gpus.find((g) => g.id === r.gpuId)?.vendor === "amd")).toBe(true);
    const response = await GET(new Request("http://localhost/api/estimate?lang=en&" + scenarioToQuery(scenario)));
    expect((await response.json()).sizing).toEqual(report.sizing);
  });
});
