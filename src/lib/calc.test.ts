import { describe, expect, it } from "vitest";
import path from "node:path";
import { parseConfigFile } from "./load-config";
import { collectIssues, CONTEXT_STEPS, estimate, GIB, kvSupport, memoryFormatFor, weightSupport, type EstimateInput } from "./calc";
import { estimatePerf, prefillFlops } from "./perf";
import { defaultTp, gpuCountOptions, maxContextFor, pickKvFormat, pickWeightFormat, sizeForTarget } from "./planning";
import { launchCommand } from "./scenario";
import type { AppConfig } from "./config-schema";
import { localize } from "./i18n";

const load = async (): Promise<AppConfig> => {
  const r = await parseConfigFile(path.join(__dirname, "../../config/estimator.yaml"));
  if (!r.ok) throw new Error(r.error);
  return localize(r.config, "fr");
};

type Overrides = { model?: string; gpu?: string; wf?: string; kf?: string; engine?: string } & Partial<
  Pick<EstimateInput, "gpuCount" | "contextTokens" | "reservePct" | "mode" | "tp" | "offloadGiBPerGpu" | "memoryGiBOverride" | "overheadGiBOverride" | "maxBatchedTokens">
>;

function find<T extends { id: string }>(xs: T[], id: string): T {
  const x = xs.find((v) => v.id === id);
  if (!x) throw new Error(id);
  return x;
}

function input(cfg: AppConfig, o: Overrides): EstimateInput {
  const n = o.gpuCount ?? 1;
  return {
    model: find(cfg.models, o.model ?? "qwen3-32b"),
    gpu: find(cfg.gpus, o.gpu ?? "h100"),
    engine: find(cfg.engines, o.engine ?? "vllm"),
    weightFormat: find(cfg.weightFormats, o.wf ?? "bf16"),
    kvFormat: find(cfg.kvCacheFormats, o.kf ?? "bf16"),
    gpuCount: n,
    mode: o.mode ?? "tp-pp",
    tp: o.tp ?? n,
    contextTokens: o.contextTokens ?? 32768,
    reservePct: o.reservePct ?? 10,
    offloadGiBPerGpu: o.offloadGiBPerGpu,
    memoryGiBOverride: o.memoryGiBOverride,
    overheadGiBOverride: o.overheadGiBOverride,
    maxBatchedTokens: o.maxBatchedTokens,
  };
}

describe("estimate", async () => {
  const cfg = await load();

  it("keeps diagnostic priority and insertion order across capacity, engine, context and offload checks", () => {
    const i = input(cfg, { memoryGiBOverride: 1, contextTokens: 1048576, offloadGiBPerGpu: 4 });
    i.lang = "en";
    i.engine = {
      ...i.engine,
      confidence: "medium",
      features: { ...i.engine.features, kvPaging: false, kvOffload: false },
    };
    const issues = collectIssues(i, estimate(i), cfg.weightFormats);
    expect(issues.map(({ severity, code }) => [severity, code])).toEqual([
      ["error", "weights-do-not-fit"],
      ["error", "context-above-max"],
      ["warning", "engine-profile-partial"],
      ["warning", "offload-unavailable"],
      ["info", "kv-not-paged"],
    ]);
    expect(issues[0].title).toBe("The weights do not fit in memory");
  });

  it("GQA: Qwen3-32B, 32k BF16 tokens = 64 layers × 8 heads × 256 × 2 B × 32768 = 8 GiB", () => {
    const e = estimate(input(cfg, {}));
    expect(e.kv.perRequestBytes).toBe(64 * 8 * 256 * 2 * 32768);
    expect(e.kv.perRequestBytes / GIB).toBe(8);
    expect(e.weights.totalBytes).toBeCloseTo(32.76e9 * 2, -6);
  });

  it("FP8 KV halves the cache", () => {
    const a = estimate(input(cfg, {}));
    const b = estimate(input(cfg, { kf: "fp8" }));
    expect(b.kv.perRequestBytes).toBe(a.kv.perRequestBytes / 2);
  });

  it.each([{ kf: "bf16", bytes: 2 }, { kf: "fp8", bytes: 1 }])("Qwen4 shards $kf KV but replicates the BF16 QSA index", ({ kf, bytes }) => {
    const ctx = 1048576;
    const e = estimate(input(cfg, { model: "qwen4-35b-a3b", kf, contextTokens: ctx, gpuCount: 2 }));
    const head = 2 * 256 * bytes;
    const index = (128 * 2) / 4;
    expect(e.kv.perTokenBytes).toBe(10 * (2 * head + index));
    expect(e.kv.constantBytes).toBe(30 * (524288 * 4 + 24576 * 2));
    expect(e.kv.perRequestPerGpuBytes).toBe(10 * (head + index) * ctx + e.kv.constantBytes / 2);
    expect(e.kv.perRequestClusterBytes).toBe(2 * e.kv.perRequestPerGpuBytes);
  });

  it.each([{ wf: "bf16", bytes: 2 }, { wf: "fp8", bytes: 1 }])("Qwen4 keeps its entire $wf n-gram table on one pipeline stage", ({ wf, bytes }) => {
    const e = estimate(input(cfg, { model: "qwen4-35b-a3b", wf, gpuCount: 2, tp: 1 }));
    expect(e.weights.perGpuBytes).toBeCloseTo((e.weights.totalBytes + 20.48e9 * bytes) / 2, 0);
  });

  it("keeps LongCat's 16-bit over-encoding tables on the first pipeline stage, even in INT4", () => {
    const e = estimate(input(cfg, { model: "longcat-2.5", gpu: "b200", wf: "int4", gpuCount: 2, tp: 1 }));
    expect(e.weights.perGpuBytes).toBeCloseTo((e.weights.totalBytes + 134.98e9 * 2) / 2, -3);
  });

  it.each([{ kf: "bf16", bytes: 2 }, { kf: "fp8", bytes: 1 }, { kf: "nvfp4", bytes: 0.5625 }])(
    "MiniMax M3.1 shards GQA but keeps one $kf index key per TP rank",
    ({ kf, bytes }) => {
      const e = estimate(input(cfg, { model: "minimax-m3.1-flash", gpu: "b200", wf: "nvfp4", kf, gpuCount: 4 }));
      expect(e.kv.perTokenBytes).toBe(60 * (4 * 256 + 128) * bytes);
      expect(e.kv.perRequestPerGpuBytes).toBe(60 * (256 + 128) * bytes * 32768);
      expect(e.kv.perRequestClusterBytes).toBe(4 * e.kv.perRequestPerGpuBytes);
    },
  );

  it("keeps embeddings at 16 bits when quantizing", () => {
    const e = estimate(input(cfg, { wf: "int4" }));
    const emb = 151936 * 5120 * 2;
    expect(e.weights.unquantizedParams).toBe(emb);
    expect(e.weights.totalBytes).toBeCloseTo((32.76e9 - emb) * (4.25 / 8) + emb * 2, 0);
  });

  it("uses the native checkpoint's actual bits (Kimi K2.5: INT4 groups of 32 ≈ 595 GB)", () => {
    const e = estimate(input(cfg, { model: "kimi-k2.5", gpu: "b200", wf: "int4", gpuCount: 8 }));
    expect(e.weights.bitsPerParam).toBe(4.5);
    expect(e.weights.totalBytes / 1e9).toBeGreaterThan(580);
    expect(e.weights.totalBytes / 1e9).toBeLessThan(610);
  });

  it("MLA: Kimi K2, 576 elements per layer and token, replicated in TP, not in DP-attention", () => {
    const tp = estimate(input(cfg, { model: "kimi-k2-instruct", gpu: "b200", wf: "fp8", gpuCount: 8 }));
    expect(tp.kv.perRequestBytes).toBe(61 * 576 * 2 * 32768);
    expect(tp.kv.perRequestPerGpuBytes).toBe(tp.kv.perRequestBytes);
    expect(tp.kv.perRequestClusterBytes).toBe(tp.kv.perRequestBytes * 8);

    const dp = estimate(input(cfg, { model: "kimi-k2-instruct", gpu: "b200", wf: "fp8", gpuCount: 8, mode: "dp-ep" }));
    expect(dp.kv.perRequestClusterBytes).toBe(dp.kv.perRequestBytes);
    expect(dp.weights.perGpuBytes).toBeGreaterThan(tp.weights.perGpuBytes);
    expect(dp.sessions).toBeGreaterThan(tp.sessions * 4);
  });

  it.each([{ kf: "fp8", bytes: 1 }, { kf: "bf16", bytes: 2 }])("shared MLA latents keep independent indexer storage with $kf KV", ({ kf, bytes }) => {
    const e = estimate(input(cfg, { model: "mistral-large-4", gpu: "b200", wf: "fp8", kf, gpuCount: 8 }));
    expect(e.kv.perTokenBytes).toBe(63 * 576 * bytes + 44 * 132);
    expect(e.kv.perRequestBytes).toBe(e.kv.perTokenBytes * 32768);
    expect(e.kv.perRequestPerGpuBytes).toBe(e.kv.perRequestBytes);
    expect(e.kv.perRequestClusterBytes).toBe(e.kv.perRequestBytes * 8);
    expect(e.kv.groups[2].bytes).toBe(9 * 132 * 32768);
    expect(e.kv.groups[2].detail).toContain("132");
  });

  it("TP × PP: whole layers, most loaded rank (61 layers on 2 stages → 31)", () => {
    const e = estimate(input(cfg, { model: "kimi-k2-instruct", gpu: "b200", wf: "fp8", gpuCount: 16, tp: 8 }));
    expect(e.pp).toBe(2);
    expect(e.layersPerStage).toBe(31);
    expect(e.kv.perRequestPerGpuBytes).toBeCloseTo((e.kv.perRequestBytes * 31) / 61, 0);
  });

  it("sliding window: capped in vLLM, counted in full when block freeing is not verified", () => {
    const perTok = 16 * 256 * 2;
    const v = estimate(input(cfg, { model: "gemma-3-27b", contextTokens: 131072 }));
    expect(v.kv.perRequestBytes).toBe(52 * perTok * 1024 + 10 * perTok * 131072);
    const z = estimate(input(cfg, { model: "gemma-3-27b", contextTokens: 131072, engine: "zml" }));
    expect(z.kv.perRequestBytes).toBe(62 * perTok * 131072);
  });

  it("Bienenelfe 1.1 shards sparse NVFP4 heads but replicates routing data, regardless of SWA precision", () => {
    for (const kf of ["bf16", "fp8"]) {
      const e = estimate(input(cfg, { model: "bienenelfe-1.1", kf, gpuCount: 2 }));
      const swa = 40 * 513 * 4 * 256 * (kf === "bf16" ? 2 : 1);
      expect(e.kv.perTokenBytes).toBe(4 * 84480 / 128);
      expect(e.kv.perRequestBytes).toBe(swa + 4 * 660 * 32768);
      expect(e.kv.perRequestPerGpuBytes).toBe(swa / 2 + 4 * (2 * 144 + 84) * 32768);
      expect(e.kv.perRequestClusterBytes).toBe(2 * e.kv.perRequestPerGpuBytes);
      expect(e.kv.groups[2].bytes).toBe(0);
    }
  });

  it.each([
    ["mistral-5-nano", 8, 32, 24],
    ["mistral-5-flash", 12, 40, 40],
  ] as const)("%s replicates MQA and DSA keys, shards constant GDP state", (model, attention, recurrent, heads) => {
    const state = recurrent * heads * (128 * 64 * 4 + 3 * (128 + 3 * (128 + 64)) * 2);
    for (const kf of ["fp8", "bf16"]) {
      const e = estimate(input(cfg, { model, kf, wf: "mxfp4", gpu: "b200", gpuCount: 2 }));
      const token = attention * (512 * (kf === "fp8" ? 1 : 2) + 132);
      expect(e.kv.perTokenBytes).toBe(token);
      expect(e.kv.constantBytes).toBe(state);
      expect(e.kv.perRequestPerGpuBytes).toBe(32768 * token + state / 2);
    }
  });

  it("keeps Nano GDP and latent projections in BF16 alongside MXFP4 experts", () => {
    const e = estimate(input(cfg, { model: "mistral-5-nano", wf: "mxfp4", gpu: "b200" }));
    expect(e.weights.totalBytes / 1e9).toBeCloseTo(56.7, 1);
  });

  it("ERNIE 5.5 retains a 128-token window only in HCA layers", () => {
    const e = estimate(input(cfg, { model: "ernie-5.5-flash-preview", kf: "fp8", wf: "mxfp4" }));
    expect(e.kv.perTokenBytes).toBe(37 * 512 / 128 + 6 * (512 + 64 + 68));
    expect(e.kv.perRequestBytes).toBe(e.kv.perTokenBytes * 32768 + 37 * 128 * 512);
    // The safetensors index includes 38.9M FP32 parameters counted at 16 bits here.
    expect(Math.abs(e.weights.totalBytes - 165_882_599_176)).toBeLessThan(0.1e9);
  });

  it("linear layers: constant SSM (FP32) + conv state", () => {
    const a = estimate(input(cfg, { model: "qwen3.5-35b-a3b", contextTokens: 8192 }));
    const b = estimate(input(cfg, { model: "qwen3.5-35b-a3b", contextTokens: 16384 }));
    expect(a.kv.constantBytes).toBe(30 * (524288 * 4 + 24576 * 2));
    expect(b.kv.perRequestBytes - b.kv.constantBytes).toBe(2 * (a.kv.perRequestBytes - a.kv.constantBytes));
  });

  it("compressed attention: DeepSeek-V4.1-Flash in NVFP4 = 890 published bytes per token, + 128-token window", () => {
    const ctx = 1048576;
    const e = estimate(input(cfg, { model: "deepseek-v4.1-flash", gpu: "b200", kf: "nvfp4", contextTokens: ctx, gpuCount: 8 }));
    const entry = 512 * 0.5625 + 68;
    expect(e.kv.perTokenBytes).toBeCloseTo(890, 6);
    expect(e.kv.perRequestBytes).toBe(3 * (ctx / 2) * entry + ctx * entry + 40 * 128 * 512 * 0.5625);
    // A single shared K = V head: each TP rank keeps the whole cache, as with MLA.
    expect(e.kv.perRequestClusterBytes).toBe(8 * e.kv.perRequestBytes);
  });

  it("compressed attention: DeepSeek-V4-Flash, entries rounded up and window bounded by the context", () => {
    const e = estimate(input(cfg, { model: "deepseek-v4-flash", kf: "fp8", contextTokens: 100 }));
    expect(e.kv.perRequestBytes).toBe(43 * 100 * 512 + 21 * 25 * (512 + 68) + 20 * 1 * 512);
  });

  it("TP beyond the KV head count: replication reported", () => {
    const i = input(cfg, { model: "qwen3-235b-2507", gpu: "h200", gpuCount: 8 });
    const e = estimate(i);
    expect(e.kv.groups[0].replication).toBe(2);
    expect(e.kv.perRequestClusterBytes).toBe(e.kv.perRequestBytes * 2);
    expect(collectIssues(i, e, cfg.weightFormats).some((x) => x.title.startsWith("KV répliqué ×2"))).toBe(true);
  });

  it("sessions = free memory / KV per request", () => {
    const e = estimate(input(cfg, { gpuCount: 2 }));
    expect(e.sessions).toBe(Math.floor(e.memory.freeForKvPerGpuBytes / e.kv.perRequestPerGpuBytes));
    expect(e.kv.perRequestPerGpuBytes).toBe(e.kv.perRequestBytes / 2);
  });

  it("custom visible memory", () => {
    const e = estimate(input(cfg, { memoryGiBOverride: 70 }));
    expect(e.memory.gpuBytes).toBe(70 * GIB);
  });

  it("CPU offload: parked sessions and reload time", () => {
    const e = estimate(input(cfg, { gpu: "gh200", offloadGiBPerGpu: 400 }));
    expect(e.offload.parkedSessions).toBe(Math.floor((400 * GIB) / e.kv.perRequestClusterBytes));
    expect(e.offload.reloadMs).toBeCloseTo(((8 * GIB) / 450e9) * 1000, 3);
    // Unverified offload in ZML/LLMD: counted with a warning.
    const zi = input(cfg, { gpu: "gh200", offloadGiBPerGpu: 400, engine: "zml" });
    expect(collectIssues(zi, estimate(zi), cfg.weightFormats).some((i) => i.title.startsWith("Offload KV non vérifié"))).toBe(true);
  });

  it("reports hardware and engine limitations", () => {
    const v100 = input(cfg, { gpu: "v100", wf: "bf16", kf: "fp8" });
    const titles = collectIssues(v100, estimate(v100), cfg.weightFormats).map((i) => `${i.severity}:${i.title}`);
    expect(titles).toEqual(
      expect.arrayContaining([expect.stringMatching(/^error:Poids BF16/), expect.stringMatching(/^error:KV cache FP8/), expect.stringMatching(/^warning:vLLM.*V100/)]),
    );
    const l40s = input(cfg, { gpu: "l40s", gpuCount: 4, model: "qwen3-8b" });
    expect(collectIssues(l40s, estimate(l40s), cfg.weightFormats).some((i) => i.title.includes("sans NVLink"))).toBe(true);
  });

  it("TP impossible when heads are not divisible", () => {
    const i = input(cfg, { gpuCount: 3 });
    expect(collectIssues(i, estimate(i), cfg.weightFormats)[0].title).toMatch(/TP=3 impossible/);
  });
});

describe("engine profiles", async () => {
  const cfg = await load();
  const zml = find(cfg.engines, "zml");
  const h100 = find(cfg.gpus, "h100");

  it("ZML / LLMD: INT4 and FP8 KV unsupported, FP8 unverified, automatic fallbacks", () => {
    expect(weightSupport(h100, zml, "int4").level).toBe("unsupported");
    expect(weightSupport(h100, zml, "fp8").level).toBe("unverified");
    expect(kvSupport(h100, zml, "fp8").level).toBe("unsupported");
    expect(pickKvFormat(cfg, h100, zml, "fp8")).toBe("bf16");
    expect(pickWeightFormat(cfg, find(cfg.models, "qwen3-32b"), h100, zml, "int4")).toBe("bf16");
  });

  it("unverified format: computed at the file format, BF16 alternative reported", () => {
    const i = input(cfg, { engine: "zml", wf: "fp8" });
    const issues = collectIssues(i, estimate(i), cfg.weightFormats);
    expect(issues.some((x) => x.title.startsWith("Format en mémoire non vérifié pour FP8"))).toBe(true);
  });

  it("in-memory format different from the file: VRAM follows the loaded format", () => {
    const eng = { ...zml, weightFormats: { ...zml.weightFormats, fp8: { level: "native" as const, memoryFormat: "bf16" } } };
    const fp8 = find(cfg.weightFormats, "fp8");
    const mem = memoryFormatFor(cfg.weightFormats, h100, eng, fp8);
    expect(mem.id).toBe("bf16");
    const i = { ...input(cfg, { wf: "fp8" }), engine: eng, memoryWeightFormat: mem };
    const e = estimate(i);
    expect(e.weights.totalBytes).toBeCloseTo(32.76e9 * 2, -6);
    expect(collectIssues(i, e, cfg.weightFormats).some((x) => x.title === "Fichier FP8 chargé en BF16 en mémoire")).toBe(true);
  });

  it("sliding window: savings only when block freeing is confirmed", () => {
    const i = input(cfg, { model: "gemma-3-27b", contextTokens: 131072, engine: "zml" });
    const issues = collectIssues(i, estimate(i), cfg.weightFormats);
    expect(issues.some((x) => x.title.includes("comptées au contexte complet"))).toBe(true);
    const off = { ...input(cfg, { model: "gemma-3-27b" }), engine: { ...zml, features: { ...zml.features, slidingWindowAttention: false as const } } };
    expect(collectIssues(off, estimate(off), cfg.weightFormats)[0].title).toMatch(/Attention glissante non supportée/);
  });
});

describe("capacity and recommendation rules", async () => {
  const cfg = await load();

  it("no recommendation beyond the model's maximum context", () => {
    const i = input(cfg, { model: "qwen3-8b", gpu: "h200", gpuCount: 8, kf: "fp8", contextTokens: 1048576 });
    expect(collectIssues(i, estimate(i), cfg.weightFormats).some((x) => x.severity === "error" && x.title.startsWith("Contexte"))).toBe(true);
    expect(maxContextFor(cfg, i, 1)).toBe(131072);
    const rows = sizeForTarget(cfg, { ...i, weightFormatId: "bf16", kvFormatId: "fp8" }, 1, "h200");
    expect(rows.every((r) => r.gpuCount === null)).toBe(true);
    expect(rows[0].note).toContain("contexte hors limite");
  });

  it("custom VRAM applies only to the card it was entered for", () => {
    const base = input(cfg, { model: "qwen3-8b", gpu: "h200", memoryGiBOverride: 140 });
    const withOv = sizeForTarget(cfg, { ...base, weightFormatId: "bf16", kvFormatId: "bf16" }, 20, "h200");
    const without = sizeForTarget(cfg, { ...base, memoryGiBOverride: undefined, weightFormatId: "bf16", kvFormatId: "bf16" }, 20, "h200");
    for (const id of ["v100", "l40s"]) {
      const a = withOv.find((r) => r.gpu.id === id)!;
      const b = without.find((r) => r.gpu.id === id)!;
      expect([a.gpuCount, a.sessions]).toEqual([b.gpuCount, b.sessions]);
      expect(a.gpuCount).not.toBe(1);
    }
  });

  it("PP: rejected beyond the layer count, limiting rank otherwise", () => {
    const i = input(cfg, { model: "qwen3-8b", gpu: "gb200", gpuCount: 72, tp: 1 });
    expect(collectIssues(i, estimate(i), cfg.weightFormats).some((x) => x.severity === "error" && x.title.startsWith("PP=72 supérieur"))).toBe(true);
    const e = estimate(input(cfg, { model: "qwen3-8b", gpuCount: 8, tp: 1 }));
    expect(e.layersPerStage).toBe(5);
    expect(e.kv.perRequestPerGpuBytes).toBe((e.kv.perRequestBytes * 5) / 36);
  });

  it("DP-attention: non-expert tensors replicated at their actual precision", () => {
    const e = estimate(input(cfg, { model: "kimi-k2.5", gpu: "b300", wf: "int4", gpuCount: 8, mode: "dp-ep" }));
    // Attention alone in BF16: 6.2 B x 2 bytes = about 11.55 GiB; total non-expert storage exceeds this.
    expect(e.weights.nonExpertBytes / GIB).toBeGreaterThan(11.55);
    expect(e.weights.perGpuBytes).toBeCloseTo(e.weights.nonExpertBytes + (e.weights.totalBytes - e.weights.nonExpertBytes) / 8, 0);
    const unknown = input(cfg, { model: "kimi-linear", gpuCount: 4, mode: "dp-ep" });
    expect(collectIssues(unknown, estimate(unknown), cfg.weightFormats).some((x) => x.severity === "error" && x.title.includes("experts inconnus"))).toBe(true);
  });

  it("DP-attention: FP4 experts sharded, other FP8 weights replicated (DeepSeek-V4.1-Flash)", () => {
    const e = estimate(input(cfg, { model: "deepseek-v4.1-flash", gpu: "b300", wf: "mxfp4", gpuCount: 8, mode: "dp-ep" }));
    const keep = 129280 * 5120 * 2 + 0.69e9;
    expect(e.weights.nonExpertBytes).toBeCloseTo((748e9 - keep - 543.6e9) + keep * 2, -6);
    expect(e.weights.totalBytes - e.weights.nonExpertBytes).toBeCloseTo((543.6e9 * 4.25) / 8, -6);
  });

  it("command: checkpoint to supply outside the native format", () => {
    const i = input(cfg, { model: "qwen3-8b", wf: "nvfp4", gpu: "b200" });
    const c = launchCommand(i, 1, 1)!;
    expect(c.matchesScenario).toBe(false);
    expect(c.text).toContain("<checkpoint-nvfp4-de-qwen3-8b>");
    expect(c.text).not.toMatch(/vllm serve Qwen\/Qwen3-8B/);
    expect(launchCommand(input(cfg, { model: "qwen3-8b" }), 1, 1)!.text).toContain("vllm serve Qwen/Qwen3-8B ");
    expect(launchCommand(input(cfg, { model: "qwen3-8b", wf: "int4" }), 1, 1)!.text).toContain("vllm serve Qwen/Qwen3-8B-AWQ");
  });

  it("model + 1 KV: physical footprint with MLA replication", () => {
    const e = estimate(input(cfg, { model: "kimi-k2-instruct", gpu: "b200", wf: "fp8", gpuCount: 8 }));
    expect(e.physicalOneRequestBytes).toBeCloseTo(e.weights.totalBytes + 8 * e.kv.perRequestBytes, 0);
    expect(e.physicalOneRequestBytes).toBeGreaterThan(e.modelPlusOneKvBytes);
  });
});

describe("free memory accounting", async () => {
  const cfg = await load();
  it("total physical free memory differs from the conservative budget in PP", () => {
    // Without runtime overhead, to keep the reference figures of the original accounting.
    const e = estimate(input(cfg, { model: "qwen3-8b", gpu: "h200", gpuCount: 8, tp: 1, overheadGiBOverride: 0 }));
    const physical = 8 * e.memory.usablePerGpuBytes - e.weights.totalBytes;
    expect(e.memory.freeForKvTotalBytes).toBeCloseTo(physical, 0);
    expect(e.memory.freeForKvTotalBytes / GIB).toBeCloseTo(995.62, 1);
    expect(e.memory.kvBudgetTotalBytes / GIB).toBeCloseTo(987.23, 1);
    expect(e.sessions).toBe(Math.floor(e.memory.freeForKvPerGpuBytes / e.kv.perRequestPerGpuBytes));
  });
  it("pure TP and DP-attention: both values coincide", () => {
    for (const o of [{ gpuCount: 8 }, { model: "qwen3-30b-a3b-2507", gpuCount: 8, mode: "dp-ep" as const }]) {
      const e = estimate(input(cfg, { gpu: "h200", ...o }));
      expect(e.memory.kvBudgetTotalBytes).toBeCloseTo(e.memory.freeForKvTotalBytes, 0);
    }
  });
});

describe("performance", async () => {
  const cfg = await load();
  it("uses the BF16 attention roofline even with NVFP4 weights at 128k", () => {
    const i = input(cfg, { gpu: "b200", wf: "nvfp4", contextTokens: 131072 });
    const p = estimatePerf(i, estimate(i), cfg.performance);
    const bf = input(cfg, { gpu: "b200", contextTokens: 131072 });
    const dense = estimatePerf(bf, estimate(bf), cfg.performance);
    expect(p.prefill.attention).toBe(dense.prefill.attention);
    expect(p.prefill.weights).toBeLessThan(dense.prefill.weights);
    expect(p.prefillSeconds).toBeCloseTo(19.91245, 4);
    expect(p.at(32, 0.999).seconds.attention).toBe(dense.at(32, 0.999).seconds.attention);
    expect(p).toMatchObject({ attentionLabel: "BF16", weightLabel: "FP4", attentionGpus: 1 });
  });

  it("keeps a Kimi K2 request on one DP rank and shares the experts", () => {
    const kimi = (gpuCount: number) => {
      const i = input(cfg, { gpu: "b200", model: "kimi-k2-instruct", wf: "fp8", gpuCount, mode: "dp-ep", contextTokens: 131072 });
      return estimatePerf(i, estimate(i), cfg.performance);
    };
    const eight = kimi(8), sixteen = kimi(16);
    expect(eight.attentionGpus).toBe(1);
    expect(eight.prefill.attention).toBe(sixteen.prefill.attention);
    expect(eight.prefill.weights).toBe(sixteen.prefill.weights);
    expect(eight.prefill.experts).toBeGreaterThan(sixteen.prefill.experts);
    expect(eight.prefillServiceSeconds).toBeGreaterThan(eight.prefillSeconds / 8);
    expect(eight.prefillServiceSeconds).toBeLessThan(eight.prefillSeconds);
    expect(eight.single.seconds.attention).toBe(eight.at(8).seconds.attention);
    expect(eight.at(9).seconds.attention).toBeCloseTo(2 * eight.single.seconds.attention, 9);
    expect(eight.at(8, 0.999).seconds.attention).toBe(eight.at(1, 0.999).seconds.attention);
    const volume = 120 * 131072 * 7168 * 2 * 8 / 16;
    expect(sixteen.prefill.communication).toBeCloseTo(120 * 40e-6 * 8 + volume * (7 / 900e9 + 8 / 50e9), 8);
    expect(eight.prefill.communication).toBeCloseTo(120 * (8e-6 * 8 + 131072 * 7168 * 2 * 7 / 900e9), 8);
  });

  it("charges GLM index owners once and caps every shared layer without shrinking KV", () => {
    const i = input(cfg, { gpu: "b200", model: "glm-5.3", contextTokens: 131072, gpuCount: 8, mode: "dp-ep", wf: "fp8" });
    const e = estimate(i);
    const p = estimatePerf(i, e, cfg.performance);
    const ctx = i.contextTokens;
    const scores = 21 * 4096 * ctx ** 2;
    const attention = 2 * 78 * 64 * (192 + 64 + 256) * 2048 * (ctx - 1024);
    expect(prefillFlops(i)).toBe(2 * 40e9 * ctx + scores + attention);
    expect(e.kv.perRequestBytes).toBe(ctx * (78 * 576 * 2 + 21 * 132));
    const dense = { ...i, model: { ...i.model, layers: i.model.layers.map(g => ({ ...g, topK: undefined })) } };
    expect(estimate(dense).sessions).toBe(e.sessions);
    expect(estimatePerf(dense, estimate(dense), cfg.performance).single.seconds.attention).toBeGreaterThan(p.single.seconds.attention);
    expect(p.assumptions.sparseTopK).toEqual([2048]);
  });

  it("charges latency plus per-rank ring volume within the actual scale-up domain", () => {
    for (const [gpu, n, latency, bandwidth] of [
      ["h100-nvl", 2, 8, 300], ["h100-nvl", 4, 30, 55], ["h100-nvl", 16, 40, 50], ["gb200", 16, 8, 900],
    ] as const) {
      const i = input(cfg, { gpu, gpuCount: n, contextTokens: 8192 });
      const p = estimatePerf(i, estimate(i), cfg.performance);
      const time = (batch: number) => 128 * (latency / 1e6 + 2 * (n - 1) / n * batch * 5120 * 2 / (bandwidth * 1e9));
      expect(p.single.seconds.communication).toBeCloseTo(time(1), 10);
      expect(p.at(16).seconds.communication).toBeCloseTo(time(16), 10);
      expect(p.prefill.communication).toBeCloseTo(time(8192), 10);
    }
  });

  it("streams only non-lookup weights and reads shared index keys without storing them twice", () => {
    const i = input(cfg, { gpu: "b200", model: "deepseek-v4.1-flash", wf: "mxfp4", gpuCount: 8, contextTokens: 131072 });
    const e = estimate(i);
    const p = estimatePerf(i, e, cfg.performance);
    const shared = e.weights.totalBytes - 543.6e9 * 4.25 / 8 - 196.6138496e9;
    const bw = i.gpu.bandwidthTBs * 1e12 * cfg.performance.memoryEfficiency;
    expect(p.single.seconds.weights).toBeCloseTo(shared / 8 / bw, 10);
    const data = (40 * 128 + 38 * 512) * 512 * 2;
    const index = (3 / 2 + 1 + 4) * 131072 * 68;
    expect(p.single.seconds.attention).toBeCloseTo((data + index) / bw, 10);
  });

  it("keeps shared FP8 projections native when Hopper emulates FP4 experts", () => {
    const i = input(cfg, { gpu: "h100", model: "deepseek-v4-pro", wf: "mxfp4", gpuCount: 8, contextTokens: 131072 });
    expect(estimatePerf(i, estimate(i), cfg.performance)).toMatchObject({
      weightLabel: "FP8", computeLabel: "BF16", attentionLabel: "BF16",
    });
  });

  it("keeps Hopper MXFP4 on BF16 even when LLMD loading is unverified", () => {
    const i = input(cfg, { gpu: "h100", engine: "zml", model: "mistral-5-nano", wf: "mxfp4", gpuCount: 2 });
    expect(weightSupport(i.gpu, i.engine, "mxfp4").level).toBe("unverified");
    const p = estimatePerf(i, estimate(i), cfg.performance);
    expect(p).toMatchObject({ computeLabel: "BF16", weightLabel: "FP8" });
    const vllm = { ...i, engine: find(cfg.engines, "vllm") };
    expect(p.prefill.experts).toBe(estimatePerf(vllm, estimate(vllm), cfg.performance).prefill.experts);
  });

  it("separates engine and vendor restrictions from the GPU path for experts and projections", () => {
    const i = input(cfg, { gpu: "mi355x", model: "deepseek-v4-pro", wf: "mxfp4", gpuCount: 8 });
    const limited = { level: "limited" } as const;
    i.engine = { ...i.engine, weightFormats: { ...i.engine.weightFormats, fp8: limited },
      vendorFormats: { amd: { weightFormats: { mxfp4: limited }, kvCacheFormats: {} } } };
    expect(weightSupport(i.gpu, i.engine, "mxfp4").level).toBe("limited");
    expect(estimatePerf(i, estimate(i), cfg.performance)).toMatchObject({ computeLabel: "FP4", weightLabel: "FP8" });
    i.gpu = { ...i.gpu, weightFormats: { ...i.gpu.weightFormats, fp8: limited } };
    i.engine = find(cfg.engines, "zml");
    expect(estimatePerf(i, estimate(i), cfg.performance)).toMatchObject({ computeLabel: "FP4", weightLabel: "BF16" });
    i.weightFormat = find(cfg.weightFormats, "nvfp4");
    i.engine = find(cfg.engines, "vllm");
    expect(weightSupport(i.gpu, i.engine, "nvfp4").level).toBe("unverified");
    expect(estimatePerf(i, estimate(i), cfg.performance).computeLabel).toBe("BF16");
  });

  it("never substitutes FP8 for an absent FP4 peak on a mounted GPU profile", () => {
    const i = input(cfg, { gpu: "b200", wf: "mxfp4" });
    i.gpu = { ...i.gpu, tflops: { ...i.gpu.tflops, fp4: undefined } };
    expect(estimatePerf(i, estimate(i), cfg.performance).weightLabel).toBe("BF16");
  });

  it("uses the resident format after a load-time conversion", () => {
    const i = input(cfg, { gpu: "h100", wf: "mxfp4" });
    i.memoryWeightFormat = find(cfg.weightFormats, "fp8");
    expect(estimatePerf(i, estimate(i), cfg.performance).weightLabel).toBe("FP8");
  });

  it("keeps the hardware rate for unverified FP8 projections in ZML", () => {
    const i = input(cfg, { gpu: "b200", engine: "zml", model: "deepseek-v4-pro", wf: "mxfp4", gpuCount: 16, contextTokens: 131072 });
    expect(estimatePerf(i, estimate(i), cfg.performance)).toMatchObject({
      weightLabel: "FP8", computeLabel: "FP4", attentionLabel: "BF16",
    });
  });

  it("separates mixed expert formats and adds the operation times at each concurrency", () => {
    const i = input(cfg, { gpu: "b200", model: "deepseek-v4-flash", wf: "mxfp4", gpuCount: 4, contextTokens: 131072 });
    const p = estimatePerf(i, estimate(i), cfg.performance);
    expect(p).toMatchObject({ weightLabel: "FP8", computeLabel: "FP4", attentionLabel: "BF16" });
    for (const b of [1, 2, 8, 32]) {
      const point = p.at(b);
      expect(point.stepMs).toBeCloseTo(Object.values(point.seconds).reduce((a, v) => a + v) * 1000, 9);
      expect(point.tokPerSecTotal).toBeCloseTo(b * point.tokPerSecPerSession, 8);
      expect(p.at(b + 1).stepMs).toBeGreaterThanOrEqual(point.stepMs);
    }
  });

  it.each([8191, 8192, 8193, 65536])("Scout prefill at %i tokens keeps the causal ramp in its 36 sliding layers", (ctx) => {
    const i = input(cfg, { model: "llama-4-scout" });
    const full = ctx ** 2 / 2;
    const sliding = full - Math.max(0, ctx - 8192) ** 2 / 2;
    expect(prefillFlops(i, ctx)).toBe(2 * 17e9 * ctx + 4 * 40 * 128 * (36 * sliding + 12 * full));
  });

  it.each([
    { mode: "tp-pp", tp: 4 },
    { mode: "tp-pp", tp: 2 },
    { mode: "dp-ep", tp: 1 },
  ] as const)("Scout $mode TP=$tp reads and computes only the window even when expired pages remain allocated", ({ mode, tp }) => {
    const i = input(cfg, { model: "llama-4-scout", gpuCount: 4, mode, tp, contextTokens: 65536 });
    const capped = estimate(i);
    const expected = estimatePerf(i, capped, cfg.performance);
    expect(expected.single.bound).toBe("memory");
    expect(expected.at(1, 0.9999).bound).toBe("compute");
    for (const slidingWindowFreesBlocks of [false, "unverified"] as const) {
      const retained = { ...i, engine: { ...i.engine, features: { ...i.engine.features, slidingWindowFreesBlocks } } };
      const est = estimate(retained);
      expect(est.kv.perRequestBytes).toBe(48 * 8 * 256 * 2 * 65536);
      expect(est.kv.perRequestPerGpuBytes).toBeGreaterThan(capped.kv.perRequestPerGpuBytes);
      const perf = estimatePerf(retained, est, cfg.performance);
      expect(perf.single.stepMs).toBeCloseTo(expected.single.stepMs, 9);
      expect(perf.at(1, 0.9999).stepMs).toBeCloseTo(expected.at(1, 0.9999).stepMs, 9);
      expect(perf.prefillSeconds).toBe(expected.prefillSeconds);
    }
  });

  it.each([false, "unverified"] as const)("uses full attention when window support is %s", (slidingWindowAttention) => {
    const i = input(cfg, { model: "llama-4-scout", contextTokens: 65536 });
    const fallback = { ...i, engine: { ...i.engine, features: { ...i.engine.features, slidingWindowAttention } } };
    const full = { ...i, model: { ...i.model, layers: [{ kind: "full" as const, count: 48, kvHeads: 8, headDim: 128 }] } };
    const expected = estimatePerf(full, estimate(full), cfg.performance);
    const perf = estimatePerf(fallback, estimate(fallback), cfg.performance);
    expect(perf.prefillSeconds).toBe(expected.prefillSeconds);
    expect(perf.single.stepMs).toBe(expected.single.stepMs);
    expect(perf.at(1, 0.9999).stepMs).toBe(expected.at(1, 0.9999).stepMs);
  });

  it("memory-bound decoding: ~ bandwidth / bytes read", () => {
    const i = input(cfg, { wf: "fp8", contextTokens: 8192 });
    const e = estimate(i);
    const p = estimatePerf(i, e, cfg.performance);
    const expected = (3.35e12 * 0.7) / (e.weights.totalBytes + e.kv.perRequestBytes);
    expect(p.single.bound).toBe("memory");
    expect(p.single.tokPerSecPerSession).toBeCloseTo(expected, 5);
    expect(p.full!.tokPerSecTotal).toBeGreaterThan(p.single.tokPerSecTotal);
  });
  it("MoE: a token reads only the active experts", () => {
    const i = input(cfg, { model: "qwen3-30b-a3b-2507", contextTokens: 8192 });
    const p = estimatePerf(i, estimate(i), cfg.performance);
    const dense = input(cfg, { model: "qwen3-32b", contextTokens: 8192 });
    expect(p.single.tokPerSecPerSession).toBeGreaterThan(3 * estimatePerf(dense, estimate(dense), cfg.performance).single.tokPerSecPerSession);
  });
});

describe("planning", async () => {
  const cfg = await load();
  it("default TP: largest valid divisor within the NVLink domain", () => {
    const m = find(cfg.models, "qwen3-32b");
    expect(defaultTp(m, find(cfg.gpus, "h100"), 8)).toBe(8);
    expect(defaultTp(m, find(cfg.gpus, "h100"), 16)).toBe(8);
    expect(defaultTp(m, find(cfg.gpus, "gb200"), 64)).toBe(8);
    expect(defaultTp(m, find(cfg.gpus, "h100"), 6)).toBe(2);
  });
  const counts = (gpu: string, model = "qwen3-32b", engine = find(cfg.engines, "vllm")) => gpuCountOptions(cfg, find(cfg.gpus, gpu), find(cfg.models, model), engine);
  it("72 GPUs offered only with NVL72", () => {
    expect(counts("gb200")).toContain(72);
    expect(counts("h100")).not.toContain(72);
  });
  it("intermediate sizes follow the card's topology: whole servers or one interconnect domain", () => {
    // NVL72 trays of 4 GPUs, one NVLink domain of 72.
    expect(counts("gb200")).toEqual([1, 2, 3, 4, 5, 6, 7, 8, 12, 16, 24, 32, 48, 64, 72]);
    expect(counts("gb300")).toContain(12);
    // GH200: 4 superchips per node.
    expect(counts("gh200")).toEqual(expect.arrayContaining([12, 24, 48]));
    // HGX 8-GPU servers: 12 would be one and a half servers.
    for (const gpu of ["h100", "h200", "b200", "mi300x"]) {
      expect(counts(gpu)).toEqual(expect.arrayContaining([24, 48]));
      expect(counts(gpu)).not.toContain(12);
    }
    // PCIe cards, 8 per server.
    expect(counts("l40s")).toEqual(expect.arrayContaining([24, 48]));
    expect(counts("l40s")).not.toContain(12);
  });
  it("hides an intermediate size without a valid layout for the model and engine", () => {
    const vllm = find(cfg.engines, "vllm");
    const noPp = { ...vllm, features: { ...vllm.features, pipelineParallel: false as const } };
    // Dense Qwen3-32B without PP: TP stays within the 8-GPU server on H100 and 64 heads rule out TP 12, 24 and 48 on GB200.
    expect(counts("h100", "qwen3-32b", noPp)).not.toContain(24);
    expect(counts("gb200", "qwen3-32b", noPp)).not.toContain(12);
    expect(counts("gb200", "qwen3-32b", noPp)).not.toContain(24);
    // Existing sizes are never filtered.
    expect(counts("h100", "qwen3-32b", noPp)).toContain(16);
    // A MoE model keeps the size through DP-attention + EP.
    expect(counts("h100", "kimi-k2-instruct", noPp)).toContain(24);
    expect(counts("h100", "kimi-k2-instruct", { ...noPp, features: { ...noPp.features, dpAttention: false as const } })).not.toContain(24);
  });
  it("catalogues without intermediate sizes keep the previous list", () => {
    const old = { ...cfg, intermediateGpuCounts: [] };
    expect(gpuCountOptions(old, find(cfg.gpus, "gb200"), find(cfg.models, "qwen3-32b"), find(cfg.engines, "vllm"))).toEqual([1, 2, 3, 4, 5, 6, 7, 8, 16, 32, 64, 72]);
  });
  it("inverse sizing: reaches the target with the fewest GPUs", () => {
    const base = input(cfg, { model: "llama-3.3-70b", contextTokens: 131072 });
    const rows = sizeForTarget(cfg, { ...base, weightFormatId: "fp8", kvFormatId: "fp8" }, 16);
    const h200 = rows.find((r) => r.gpu.id === "h200")!;
    expect(h200.gpuCount).not.toBeNull();
    expect(h200.sessions).toBeGreaterThanOrEqual(16);
  });
  it("inverse sizing can land on an intermediate size", () => {
    const base = input(cfg, { model: "llama-3.1-405b", contextTokens: 131072 });
    const rows = sizeForTarget(cfg, { ...base, weightFormatId: "bf16", kvFormatId: "bf16" }, 8);
    // BF16 Llama 3.1 405B needs more than 16 H100s for 8 sessions of 128k: three servers are enough.
    const h100 = rows.find((r) => r.gpu.id === "h100")!;
    expect(h100.gpuCount).toBe(24);
    expect(h100.sessions).toBeGreaterThanOrEqual(8);
    // Never a size the card does not offer.
    for (const r of rows) if (r.gpuCount !== null) expect(gpuCountOptions(cfg, r.gpu, base.model, base.engine)).toContain(r.gpuCount);
  });
  it("maximum context for N sessions", () => {
    const i = input(cfg, { gpuCount: 2 });
    const c = maxContextFor(cfg, i, 4);
    expect(c).not.toBeNull();
    expect(estimate({ ...i, contextTokens: c! }).sessions).toBeGreaterThanOrEqual(4);
  });
});

describe("full sweep", async () => {
  const cfg = await load();
  it("has models and GPUs to sweep", () => {
    expect(cfg.models.length).toBeGreaterThan(0);
    expect(cfg.gpus.length).toBeGreaterThan(0);
  });

  it.each(cfg.models)(
    "$id: no NaN or exception over GPUs × contexts × sizes × modes",
    (m) => {
      let n = 0;
      for (const g of cfg.gpus)
        for (const ctx of [CONTEXT_STEPS[0], CONTEXT_STEPS[4], CONTEXT_STEPS[7]])
          for (const count of [1, 3, 8, 16])
            for (const mode of ["tp-pp", "dp-ep"] as const) {
              const i: EstimateInput = {
                ...input(cfg, { gpuCount: count, contextTokens: ctx, mode }),
                model: m,
                gpu: g,
                tp: defaultTp(m, g, count),
              };
              const e = estimate(i);
              const p = estimatePerf(i, e, cfg.performance);
              collectIssues(i, e, cfg.weightFormats);
              for (const v of [e.weights.totalBytes, e.kv.perRequestBytes, e.sessions, p.single.tokPerSecPerSession, p.prefillSeconds])
                expect(Number.isFinite(v)).toBe(true);
              n++;
            }
      expect(n).toBe(cfg.gpus.length * 3 * 4 * 2);
    },
  );
});
