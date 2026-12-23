import path from "node:path";
import { describe, expect, it } from "vitest";
import plan from "../../benchmarks/plan.json";
import vllm from "../../benchmarks/vllm.json";
import { benchmark } from "./benchmark";
import { localize } from "./i18n";
import { parseConfigFile } from "./load-config";

describe("offline benchmarks", async () => {
  const result = await parseConfigFile(path.join(__dirname, "../../config/estimator.yaml"));
  if (!result.ok) throw new Error(result.error);
  const cfg = localize(result.config, "en");
  const [prefill, decode] = plan;
  const run = (data: unknown) => benchmark(cfg, data);

  it("compares public startup budgets without using either for calibration", () => {
    const [fp8, bf16] = run(vllm);
    expect(fp8.predicted).toBeCloseTo(55.245, 3);
    expect(fp8.rawErrorPct).toBeCloseTo(1.704, 3);
    expect(bf16.rawErrorPct).toBeCloseTo(7.502, 3);
    expect([fp8.calibration, bf16.calibration]).toEqual([null, null]);
  });

  it("isolates startup profiles by graph accounting and preserves the catalogue", () => {
    const [row] = vllm;
    const point = { ...row.point, cudaGraphsInBudget: true };
    const [before, after] = run([row, { id: "with-graphs", scenario: row.scenario, point }]);
    expect(before.predicted - after.predicted).toBeCloseTo(1);
    expect(() => run([{ ...row, point: { metric: row.point.metric, batch: 0 } }])).toThrow();
  });

  it("replays the plan with no observations, including the actual decode batch", () => {
    const rows = run(plan);
    expect(rows).toHaveLength(8);
    expect(rows.every((r) => r.predicted > 0 && r.rawErrorPct === null)).toBe(true);
    expect(rows[0].predicted).toBeCloseTo(161.87, 2);
    expect(rows[1].predicted).toBeCloseTo(5.594, 3);
  });

  // Synthetic samples only, with independent run identifiers.
  const sample = (id: string, value: number, split = "fit") => ({
    ...decode, id,
    observation: {
      source: `synthetic/${id}`, checkpoint: "synthetic", engineVersion: "test",
      environment: "test", statistic: "sample", split, value,
    },
  });
  const held = sample("held", 10, "validation");
  it("fits the median of training ratios only, independent of input order", () => {
    const [validation, comparison] = run([
      held, sample("external", 80, "compare"), sample("a", 7), sample("b", 9),
    ]);
    expect(validation.calibration?.fitCount).toBe(2);
    expect(validation.calibration?.factor).toBeCloseTo(8 / validation.predicted);
    expect(validation.calibration?.calibratedErrorPct).toBeCloseTo(-20);
    expect(comparison.calibration).toBeNull();
    expect(run([held, sample("a", 7), sample("b", 9), sample("c", 100)])[0].calibration?.calibrated).toBeCloseTo(9);
  });

  it.each([
    { point: prefill.point },
    { point: { ...decode.point, batch: 1 } },
    { scenario: { ...decode.scenario, ctx: 8192 } },
    { observation: { ...held.observation, engineVersion: "other" } },
    { observation: { ...held.observation, environment: "other" } },
    { observation: { ...held.observation, checkpoint: "other" } },
  ])("never transfers a fit to a different operating point %j", (change) => {
    expect(run([{ ...held, ...change }, sample("train", 4)])[0].calibration).toBeNull();
  });

  it.each([
    { model: "missing" }, { eng: "missing" }, { ctx: 1 }, { ctx: 999999 }, { n: 3, tp: 2 },
    { w: "missing" }, { kv: "missing" }, { n: 2, tp: 1 }, { mbt: 3 }, { r: 51 }, { off: 1 },
  ])("rejects invalid scenarios or implicit changes %j", (change) => {
    expect(() => run([{ ...decode, scenario: { ...decode.scenario, ...change } }])).toThrow();
  });

  it("rejects leakage, ambiguous measurements and impossible batches", () => {
    expect(() => run([held, held])).toThrow("duplicate id");
    expect(() => run([held, { ...held, id: "another" }])).toThrow("duplicate observation source");
    for (const change of [{ value: 0 }, { value: Infinity }, { statistic: "p99" }, { source: "" }])
      expect(() => run([{ ...held, observation: { ...held.observation, ...change } }])).toThrow();
    for (const point of [{ metric: "ttftMs", batch: 1 }, { ...prefill.point, batch: 2 }, { ...decode.point, batch: 8192 }])
      expect(() => run([{ ...held, point }])).toThrow();
  });
});
