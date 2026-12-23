import { execFileSync } from "node:child_process";
import { chmodSync, existsSync, mkdtempSync, readdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { describe, expect, it } from "vitest";
import { GET } from "../app/api/estimate/route";
import { collectIssues, estimate, GIB, hardwareCompatible, hardwareSupport, isMoE, kvSupport, runtimeDefaults, weightSupport } from "./calc";
import { configSchema } from "./config-schema";
import { gpuGroupOf } from "./gpu-groups";
import { localize, type Lang } from "./i18n";
import { parseConfigFile } from "./load-config";
import { compatibleEngine, compatibleGpu, gpuCountOptions, pickKvFormat, pickWeightFormat, sizeForTarget } from "./planning";
import { buildReport } from "./report";
import { launchCommand, resolveScenario, scenarioFromQuery, sizingGroup, type QueryParams } from "./scenario";
import { analyzeWorkload } from "./workload";

const parsed = await parseConfigFile(path.join(__dirname, "../../config/estimator.yaml"));
if (!parsed.ok) throw new Error(parsed.error);
const catalogue = parsed.config;
const cfg = localize(catalogue, "en");
const engine = (id: string) => cfg.engines.find((e) => e.id === id)!;
const gpu = (id: string) => cfg.gpus.find((g) => g.id === id)!;
const parse = (q: QueryParams) => scenarioFromQuery(cfg, cfg.models, q);
const resolve = (q: QueryParams, lang: Lang = "en") => resolveScenario(cfg, cfg.models, parse(q).scenario, lang)!;
const report = (q: QueryParams) => buildReport(cfg, cfg.models, parse(q).scenario, "en")!;
const codes = (q: QueryParams) => {
  const input = resolve(q);
  return collectIssues(input, estimate(input), cfg.weightFormats).map((i) => i.code);
};

describe("engine and hardware compatibility", () => {
  it("limits MLX to Apple Silicon and TensorRT-LLM to supported NVIDIA cards", () => {
    const cards = (id: string) => cfg.gpus.filter((g) => hardwareCompatible(engine(id), g));
    expect(new Set(cards("mlx").map((g) => g.vendor))).toEqual(new Set(["apple"]));
    expect(new Set(cards("tensorrt-llm").map((g) => g.vendor))).toEqual(new Set(["nvidia"]));
    expect(cards("tensorrt-llm").map((g) => g.id)).not.toContain("v100");
    for (const id of ["vllm", "sglang", "zml"]) expect(cards(id).some((g) => g.vendor === "apple")).toBe(false);
    for (const id of ["llama-cpp", "ollama"]) expect(new Set(cards(id).map((g) => g.vendor)).size).toBe(3);
    expect(hardwareSupport(engine("mlx"), gpu("h100"), "en")).toMatchObject({ level: "unsupported", note: expect.stringContaining("Apple") });
  });

  it("gives every card an engine and every engine a card, with a usable format pair", () => {
    const model = cfg.models.find((m) => m.id === "qwen3-8b")!;
    for (const g of cfg.gpus) for (const e of cfg.engines) {
      const [card, chosen] = [compatibleGpu(cfg, e, g)!, compatibleEngine(cfg, g, e)!];
      expect(hardwareCompatible(e, card)).toBe(true);
      expect(hardwareCompatible(chosen, g)).toBe(true);
      expect(weightSupport(card, e, pickWeightFormat(cfg, model, card, e)).level).not.toBe("unsupported");
      expect(kvSupport(card, e, pickKvFormat(cfg, card, e)).level).not.toBe("unsupported");
      if (hardwareCompatible(e, g)) expect([card.id, chosen.id]).toEqual([g.id, e.id]);
    }
  });

  it("reads links in both directions: the explicit card wins, an engine alone picks its card", () => {
    const mlx = parse({ eng: "mlx", model: "qwen3-8b" });
    expect(gpu(mlx.scenario.gpuId).vendor).toBe("apple");
    expect(mlx.adjustments).toEqual([]);
    const mac = parse({ gpu: "m5-max-128", model: "qwen3-8b" });
    expect(engine(mac.scenario.engineId).vendors).toContain("apple");
    expect(mac.adjustments).toEqual([]);
    for (const q of [{ eng: "mlx", gpu: "h100" }, { eng: "tensorrt-llm", gpu: "mi300x" }, { eng: "tensorrt-llm", gpu: "v100" }, { eng: "vllm", gpu: "m5-max-128" }]) {
      const { scenario, adjustments } = parse({ model: "qwen3-8b", ...q });
      expect(scenario.gpuId).toBe(q.gpu);
      expect(adjustments).toContainEqual({ parameter: "eng", received: q.eng, retained: scenario.engineId, reason: "incompatible-hardware" });
      expect(hardwareCompatible(engine(scenario.engineId), gpu(scenario.gpuId))).toBe(true);
    }
  });

  it("drops a sizing filter without a compatible card", () => {
    expect(parse({ eng: "mlx", group: "nvidia-dc" }).adjustments).toContainEqual(
      { parameter: "group", received: "nvidia-dc", retained: "all", reason: "incompatible-hardware" });
    expect(sizingGroup(cfg, engine("mlx"), "apple")).toBe("apple");
    expect(sizingGroup(cfg, engine("tensorrt-llm"), "amd-dc")).toBe("all");
  });

  it("blocks a forced incompatible pair instead of sizing it", () => {
    const input = { ...resolve({ model: "qwen3-8b", eng: "mlx" }), gpu: gpu("h100") };
    const issues = collectIssues(input, estimate(input), cfg.weightFormats);
    expect(issues.some((i) => i.severity === "error" && i.detail?.includes("Apple"))).toBe(true);
  });

  it.each(["load", "sessions"] as const)("recommends only cards the engine runs on (%s)", (objective) => {
    const plan = (eng: string, model = "qwen3-8b") => {
      const q = { eng, model, ctx: "8192", obj: objective, ns: "4", rps: "0.05", ttft: "30", itl: "500" };
      const sizing = report(q).sizing!;
      return { sizing, vendors: new Set(sizing.rows.map((r) => gpu(r.gpuId).vendor)) };
    };
    const mlx = plan("mlx");
    expect(mlx.vendors).toEqual(new Set(["apple"]));
    expect(mlx.sizing.rows.some((r) => r.plan)).toBe(true);
    expect(mlx.sizing.rows.every((r) => !r.plan || r.plan.gpusPerInstance === 1)).toBe(true);
    expect(mlx.sizing.rows.every((r) => !r.plan?.disaggregatedGpus)).toBe(true);
    // Macs have no hourly price: no cost winner, the other strategies still answer.
    expect(mlx.sizing.recommendations.cost).toBeNull();
    expect(gpu(mlx.sizing.recommendations.simplicity!.gpuId).vendor).toBe("apple");
    expect(mlx.sizing.incompatibleGpus).toEqual(cfg.gpus.filter((g) => g.vendor !== "apple").map((g) => g.id));
    const trt = plan("tensorrt-llm");
    expect(trt.vendors).toEqual(new Set(["nvidia"]));
    expect(trt.sizing.incompatibleGpus).toContain("v100");
    expect(plan("vllm").vendors).toEqual(new Set(["nvidia", "amd"]));
  });

  it("applies the same rule to the minimum-session search", () => {
    const input = resolve({ model: "qwen3-8b", eng: "mlx" });
    const rows = sizeForTarget(cfg, { ...input, weightFormatId: input.weightFormat.id, kvFormatId: input.kvFormat.id }, 1);
    expect(rows.length).toBeGreaterThan(0);
    expect(rows.every((r) => r.gpu.vendor === "apple")).toBe(true);
  });
});

describe("Apple Silicon and MLX", () => {
  const mac = { eng: "mlx", gpu: "m5-max-128", model: "qwen3-8b", ctx: "8192" };

  it("keeps the GPU limit below physical memory minus the system reserve", () => {
    const macs = cfg.gpus.filter((g) => g.vendor === "apple");
    expect(macs).toHaveLength(10);
    for (const g of macs) {
      expect(gpuGroupOf(g)).toBe("apple");
      expect(g.memoryGiB).toBeCloseTo(0.74 * g.unifiedMemory!.totalGiB, 0);
      expect(g.memoryGiB).toBeLessThanOrEqual(g.unifiedMemory!.totalGiB - g.unifiedMemory!.systemReserveGiB);
      expect(gpuCountOptions(cfg, g, cfg.models[0], engine("mlx"))).toEqual([1]);
    }
  });

  it("falls back to the model's own 16-bit format and counts group scales", () => {
    expect(report({ ...mac, w: "int4", kv: "nvfp4" }).scenario).toMatchObject({ wf: "bf16", kf: "bf16" });
    const kv = (id: string) => estimate(resolve({ ...mac, kv: id })).kv.perRequestBytes;
    expect(kv("mlx-4bit") / kv("bf16")).toBeCloseTo(4.5 / 16);
    expect(kv("mlx-8bit") / kv("bf16")).toBeCloseTo(8.5 / 16);
  });

  it("serves one request at a time with a quantized KV cache and pays for its score matrix", () => {
    const at = (kv: string, ctx = "8192") => estimate(resolve({ ...mac, kv, ctx }));
    expect(runtimeDefaults(engine("mlx"), gpu("m5-max-128"), undefined, "mlx-4bit")).toEqual({ maxNumBatchedTokens: 512, maxNumSeqs: 1 });
    expect(at("mlx-4bit").activeSessions).toBe(1);
    expect(at("bf16").activeSessions).toBeGreaterThan(1);
    const heads = cfg.models.find((m) => m.id === "qwen3-8b")!.attentionHeads;
    expect(at("mlx-4bit", "32768").memory.overhead.totalBytes - at("mlx-4bit").memory.overhead.totalBytes).toBeCloseTo(512 * 24576 * heads * 2, -3);
    expect(at("bf16", "32768").memory.overhead.totalBytes).toBe(at("bf16").memory.overhead.totalBytes);
  });

  it("warns above the default Metal limit and refuses to use the system reserve", () => {
    expect(codes(mac)).not.toContain("unified-memory-limit-raised");
    expect(codes({ ...mac, mem: "110" })).toContain("unified-memory-limit-raised");
    expect(codes({ ...mac, mem: "121" })).toContain("unified-memory-exceeded");
    expect(report({ ...mac, mem: "121" }).results.valid).toBe(false);
  });

  it("refuses a quantized KV cache on sliding-window models", () => {
    const sliding = cfg.models.find((m) => m.layers.some((l) => l.kind === "sliding"))!;
    expect(codes({ ...mac, model: sliding.id, kv: "mlx-4bit" })).toContain("sliding-window-kv-format");
    expect(codes({ ...mac, model: sliding.id, kv: "bf16" })).not.toContain("sliding-window-kv-format");
  });

  it("sizes load on full contexts because the cache is not paged", () => {
    const q = { ...mac, ctx: "32768", in: "1000", out: "200", rps: "0.05" };
    const capacity = (link: QueryParams) => analyzeWorkload(cfg, resolve(link), parse(link).scenario.workload).model.kvCapacity;
    expect(capacity(q)).toBe(estimate(resolve(q)).sessions);
    const paged = { ...q, eng: "vllm", gpu: "h100" };
    expect(capacity(paged)).toBeGreaterThan(estimate(resolve(paged)).sessions);
  });
});

describe("TensorRT-LLM", () => {
  const q = { eng: "tensorrt-llm", gpu: "h200", model: "qwen3-32b", n: "2", ctx: "32768" };

  it("reserves a share of the memory left free after weights and buffers", () => {
    const e = estimate(resolve({ ...q, r: "10" }));
    const free = e.memory.gpuBytes - e.memory.overhead.totalBytes - e.weights.perGpuBytes;
    expect(e.memory.reservePerGpuBytes).toBeCloseTo(free * 0.1, 0);
    expect(e.memory.freeForKvPerGpuBytes).toBeCloseTo(free * 0.9, 0);
    const full = estimate(resolve({ ...q, r: "10", eng: "vllm" }));
    expect(full.memory.reservePerGpuBytes).toBeCloseTo(full.memory.gpuBytes * 0.1, 0);
    expect(estimate(resolve({ ...q, gpu: "l4", n: "1" })).memory.reservePerGpuBytes).toBe(0);
  });

  it("follows the quantization matrix by architecture", () => {
    const weights = (g: string, f: string) => weightSupport(gpu(g), engine("tensorrt-llm"), f).level;
    expect(weights("a100-80", "fp8")).toBe("unsupported");
    expect(weights("h100", "fp8")).toBe("native");
    expect(weights("h200", "nvfp4")).toBe("unsupported");
    expect(weights("b200", "nvfp4")).toBe("native");
    expect(weights("rtx-5090", "int4")).toBe("unsupported");
    // A per-card entry never raises what the card itself supports.
    for (const g of cfg.gpus) for (const f of cfg.weightFormats)
      if ((g.weightFormats[f.id]?.level ?? "unsupported") === "unsupported") expect(weights(g.id, f.id)).toBe("unsupported");
  });
});

describe("TensorRT-LLM models restricted to Blackwell", () => {
  const trt = engine("tensorrt-llm");
  const blackwell = cfg.gpus.filter((g) => g.architecture.startsWith("Blackwell")).map((g) => g.id);
  const restricted = ["deepseek-v4-flash", "deepseek-v4-pro", "deepseek-v4.1-flash", "kimi-k3", "kimi-k3.1-pro"];
  const model = (id: string) => cfg.models.find((m) => m.id === id)!;
  const cards = (m: (typeof cfg.models)[number]) => cfg.gpus.filter((g) => hardwareCompatible(trt, g, m)).map((g) => g.id);

  it("covers every variant and import, and no other model", () => {
    expect(blackwell).toEqual(expect.arrayContaining(["b200", "b300", "rtx-pro-6000"]));
    const all = cards(model("qwen3-8b"));
    for (const m of cfg.models) expect(cards(m), m.id).toEqual(restricted.includes(m.id) ? blackwell : all);
    const imported = { ...model("deepseek-v4-flash"), id: "custom", name: "Custom", source: "org/DeepSeek-V4-Flash-NVFP4" };
    expect(cards(imported)).toEqual(blackwell);
    expect(cards({ ...imported, source: "org/DeepSeek-V40" })).toEqual(all);
    for (const id of ["vllm", "sglang"]) expect(hardwareCompatible(engine(id), gpu("h200"), model("kimi-k3"))).toBe(true);
  });

  it.each(restricted)("blocks %s on H200, without a command", (id) => {
    const r = report({ eng: "tensorrt-llm", model: id, gpu: "h200", n: "8", ctx: "8192" });
    expect(r.results.valid).toBe(false);
    expect(r.issues).toContainEqual(expect.objectContaining({ code: "engine-gpu-support", severity: "error", detail: expect.stringContaining("Blackwell") }));
    expect(r.command).toBeNull();
  });

  it.each(["sessions", "load"])("sizes %s on Blackwell only", (obj) => {
    const r = report({ eng: "tensorrt-llm", model: "deepseek-v4-flash", gpu: "h200", n: "2", ctx: "8192", obj, ns: "1", rps: "0.05", ttft: "30", itl: "500" });
    expect(r.results.valid).toBe(false);
    expect(r.sizing.rows.map((x) => x.gpuId).sort()).toEqual([...blackwell].sort());
    expect(r.sizing.rows.some((x) => x.plan)).toBe(true);
    expect(r.sizing.incompatibleGpus).toEqual(expect.arrayContaining(["a100-80", "h100", "h200"]));
    for (const pick of Object.values(r.sizing.recommendations)) expect(blackwell).toContain(pick!.gpuId);
    const input = resolve({ eng: "tensorrt-llm", model: "deepseek-v4-flash", gpu: "h200", ctx: "8192" });
    const rows = sizeForTarget(cfg, { ...input, weightFormatId: input.weightFormat.id, kvFormatId: input.kvFormat.id }, 1);
    expect(rows.map((x) => x.gpu.id).sort()).toEqual([...blackwell].sort());
  });

  it("keeps a valid estimate and a command on B200", () => {
    const r = report({ eng: "tensorrt-llm", model: "deepseek-v4-flash", gpu: "b200", n: "2", ctx: "8192" });
    expect(r.results.valid).toBe(true);
    expect(r.command).toContain("trtllm-serve");
  });
});

describe("launch commands", () => {
  const command = (q: QueryParams, lang: Lang = "en") => {
    const input = resolve(q, lang);
    const { tp, pp } = estimate(input);
    return launchCommand(input, tp, pp);
  };

  it("writes the TensorRT-LLM options that only exist in YAML", () => {
    const text = command({ eng: "tensorrt-llm", gpu: "h200", model: "qwen3-32b", n: "2", ctx: "32768", kv: "fp8", off: "10" })!.text;
    expect(text).toContain("enable_chunked_prefill: true");
    expect(text).toContain(`host_cache_size: ${10 * GIB}`);
    expect(text).toMatch(/trtllm-serve .*Qwen\/Qwen3-32B/);
    for (const flag of ["--tp_size 2", "--max_seq_len 32768", "--free_gpu_memory_fraction 0.9", "--kv_cache_dtype fp8", "--max_num_tokens 8192", '--config "$config_dir/trtllm.yaml"']) expect(text).toContain(flag);
    const moe = cfg.models.find((m) => isMoE(m) && m.expertParamsB && m.family.startsWith("DeepSeek"))!;
    expect(command({ eng: "tensorrt-llm", gpu: "b200", model: moe.id, n: "8", mode: "dp-ep", ctx: "8192" })!.text).toContain("enable_attention_dp: true");
  });

  it("converts the MLX checkpoint and states what the server cannot limit", () => {
    const text = command({ eng: "mlx", gpu: "m5-max-128", model: "qwen3-8b", w: "mlx-4bit", kv: "mlx-8bit", ctx: "8192" })!.text;
    expect(text).toContain("mlx_lm.convert --hf-path Qwen/Qwen3-8B -q --q-bits 4");
    expect(text).toContain("--decode-concurrency 1");
    expect(text).toContain("--kv-bits 8 --kv-group-size 64 --quantized-kv-start 0".replace(/ --/g, " \\\n  --"));
    expect(text).toContain("keep requests within 8192 tokens");
    expect(text).not.toMatch(/--max-kv-size|--ctx-size/);
    expect(command({ eng: "mlx", gpu: "m5-max-128", model: "qwen3-8b", ctx: "8192" }, "fr")!.text).toContain("déconseillent en production");
  });

  it("sets Ollama's context, cache type and batch, and checks CPU placement", () => {
    const text = command({ eng: "ollama", gpu: "rtx-4090", model: "qwen3-8b", n: "2", w: "q4_0", kv: "q8_0", ctx: "8192" })!.text;
    expect(text).toContain("OLLAMA_CONTEXT_LENGTH=8192 OLLAMA_NUM_PARALLEL=1 OLLAMA_FLASH_ATTENTION=1 OLLAMA_KV_CACHE_TYPE=q8_0 OLLAMA_SCHED_SPREAD=1 ollama serve");
    expect(text).toContain("PARAMETER num_batch 512");
    expect(text).toContain("ollama ps");
  });

  it("gives no command for incompatible options, and keeps it when only memory is short", () => {
    const refused: [string, QueryParams][] = [
      ["sliding-window-kv-format", { eng: "mlx", model: "gemma-3-4b", kv: "mlx-4bit", ctx: "8192" }],
      ["tp-unsupported", { eng: "ollama", model: "qwen3-8b", n: "2", tp: "2", ctx: "8192" }],
      ["context-above-max", { eng: "vllm", model: "qwen3-8b", gpu: "h100", ctx: "1000000" }],
    ];
    for (const [code, q] of refused) {
      expect(codes(q)).toContain(code);
      expect(command(q)).toBeNull();
      expect(report(q).command).toBeNull();
    }
    const short = { eng: "vllm", model: "qwen3-32b", gpu: "l4", n: "1", ctx: "8192" };
    expect(codes(short)).toContain("weights-do-not-fit");
    expect(command(short)!.text).toContain("vllm serve");
  });

  /** Run the command in bash with stub servers that log their arguments. Existing files must survive. */
  const run = (text: string, failing?: string) => {
    const dir = mkdtempSync(path.join(tmpdir(), "kv command "));
    const bin = path.join(dir, "bin");
    execFileSync("mkdir", [bin]);
    const stub = (name: string, body: string) => {
      writeFileSync(path.join(bin, name), `#!/bin/sh\n${body}\n`);
      chmodSync(path.join(bin, name), 0o755);
    };
    for (const name of ["trtllm-serve", "ollama"]) stub(name, `printf '%s\\n' "${name} $*" >> calls`);
    if (failing) stub(failing, "exit 1");
    for (const file of ["trtllm.yaml", "Modelfile"]) writeFileSync(path.join(dir, file), "mine");
    try {
      try {
        execFileSync("bash", ["-c", text], { cwd: dir, env: { ...process.env, PATH: `${bin}:${process.env.PATH}` }, stdio: "pipe" });
      } catch {
        // A failed step is what the caller checks, through the calls that did not happen.
      }
      for (const file of ["trtllm.yaml", "Modelfile"]) expect(readFileSync(path.join(dir, file), "utf8")).toBe("mine");
      const calls = existsSync(path.join(dir, "calls")) ? readFileSync(path.join(dir, "calls"), "utf8") : "";
      const written = readdirSync(dir).filter((f) => /^(trtllm|Modelfile)\../.test(f) && f !== "trtllm.yaml");
      const content = written.map((f) => readFileSync(path.join(dir, f, ...(f.startsWith("trtllm") ? ["trtllm.yaml"] : [])), "utf8"));
      return { calls, written, content };
    } finally {
      rmSync(dir, { recursive: true });
    }
  };

  it("writes its files under new names and stops when a step fails", () => {
    const trt = command({ eng: "tensorrt-llm", gpu: "h200", model: "qwen3-32b", n: "2", ctx: "32768" })!.text;
    const served = run(trt);
    expect(served.content).toEqual(["enable_chunked_prefill: true\n"]);
    expect(served.calls).toContain(`--config ./${served.written[0]}/trtllm.yaml`);
    const ollama = command({ eng: "ollama", gpu: "rtx-4090", model: "qwen3-8b", w: "q4_0", ctx: "8192" })!.text;
    const created = run(ollama);
    // Next to model.gguf: Ollama resolves FROM from the directory of the Modelfile.
    expect(created.content).toEqual(["FROM ./model.gguf\nPARAMETER num_batch 512\n"]);
    expect(created.calls).toContain(`ollama create qwen3-8b -f ./${created.written[0]}\nollama run qwen3-8b`);
    expect(run(trt, "mktemp").calls).toBe("");
    expect(run(trt, "cat").calls).toBe("");
    expect(run(ollama, "mktemp").calls).not.toMatch(/ollama (create|run)/);
  });

  it("keeps llama.cpp on Apple Silicon with one slot", () => {
    const r = report({ eng: "llama-cpp", gpu: "m5-max-64", model: "qwen3-8b", w: "q8_0", ctx: "8192" });
    expect(r.results.valid).toBe(true);
    expect(r.command).toContain("--parallel 1 --ctx-size 8192");
  });
});

describe("API", () => {
  const get = async (q: string) => {
    const response = await GET(new Request(`http://localhost/api/estimate?${q}`));
    expect(response.status).toBe(200);
    return response.json();
  };

  it("returns unified memory, corrections and compatible plans", async () => {
    const mlx = await get("eng=mlx&model=qwen3-8b&w=mlx-4bit&ctx=8192&obj=sessions&ns=4&lang=fr");
    expect(mlx).toMatchObject({ adjustments: [], results: { valid: true }, gpu: { unifiedMemory: { systemReserveGiB: 8 } } });
    expect(mlx.command).toContain("mlx_lm.server");
    const h100 = await get("eng=mlx&gpu=h100&model=qwen3-8b");
    expect(h100.adjustments).toContainEqual({ parameter: "eng", received: "mlx", retained: "vllm", reason: "incompatible-hardware" });
    for (const q of ["eng=mlx&model=gemma-3-4b&kv=mlx-4bit&ctx=8192", "eng=ollama&model=qwen3-8b&n=2&tp=2", "eng=tensorrt-llm&model=deepseek-v4-flash&gpu=h200&n=2&ctx=8192&obj=sessions&ns=1"])
      expect(await get(q)).toMatchObject({ results: { valid: false }, command: null });
  });
});

describe("catalogue schema", () => {
  const issues = (change: (c: typeof catalogue) => object) => {
    const result = configSchema.safeParse({ ...catalogue, ...change(catalogue) });
    return result.success ? [] : result.error.issues.map((i) => i.path.join("."));
  };
  const engines = (id: string, change: object) => (c: typeof catalogue) => ({ engines: c.engines.map((e) => (e.id === id ? { ...e, ...change } : e)) });

  it("rejects impossible unified memory and unknown references", () => {
    expect(issues(() => ({}))).toEqual([]);
    expect(issues((c) => ({ gpus: c.gpus.map((g) => (g.id === "m5-max-128" ? { ...g, memoryGiB: 125 } : g)) })).join()).toContain("memoryGiB");
    expect(issues(engines("mlx", { gpuFormats: { missing: {} } })).join()).toContain("gpuFormats");
    expect(issues(engines("mlx", { slidingWindowExcludedKvFormats: ["missing"] })).join()).toContain("slidingWindowExcludedKvFormats");
    expect(issues(engines("mlx", { vendors: [] })).join()).toContain("vendors");
    const unknown = { weightFormats: { fp8: { level: "native", memoryFormat: "missing" } } };
    const at = catalogue.engines.findIndex((e) => e.id === "vllm");
    expect(issues(engines("vllm", { gpuFormats: { h100: unknown } }))).toEqual([`engines.${at}.gpuFormats.h100.weightFormats.fp8.memoryFormat`]);
    expect(issues(engines("vllm", { vendorFormats: { amd: unknown } }))).toEqual([`engines.${at}.vendorFormats.amd.weightFormats.fp8.memoryFormat`]);
  });

  it("keeps engines written before vendors existed on NVIDIA and AMD", () => {
    const { vendors: _vendors, ...legacy } = catalogue.engines.find((e) => e.id === "vllm")!;
    const reparsed = configSchema.parse({ ...catalogue, engines: catalogue.engines.map((e) => (e.id === "vllm" ? legacy : e)) });
    expect(reparsed.engines.find((e) => e.id === "vllm")!.vendors).toEqual(["nvidia", "amd"]);
  });
});
