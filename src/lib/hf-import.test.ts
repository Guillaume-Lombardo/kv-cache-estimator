import { describe, expect, it } from "vitest";
import { readdirSync, readFileSync } from "node:fs";
import path from "node:path";
import { convertHfConfig, modelToYaml } from "./hf-import";
import { parseConfigFile } from "./load-config";
import { modelSchema } from "./config-schema";
import { parse } from "yaml";

const upstream = path.join(__dirname, "../../config/upstream");
const files = readdirSync(upstream).filter((f) => f.endsWith(".json"));

describe("convertHfConfig", async () => {
  const r = await parseConfigFile(path.join(__dirname, "../../config/estimator.yaml"));
  if (!r.ok) throw new Error(r.error);
  const catalog = r.config.models;

  it.each(files)("%s : couches identiques au catalogue vérifié", (file) => {
    const json = JSON.parse(readFileSync(path.join(upstream, file), "utf8"));
    const { model } = convertHfConfig(json);
    expect(() => modelSchema.parse(model)).not.toThrow();
    const ref = catalog.find((m) => (json.revision && m.revision === json.revision) || (json.repo && m.source === json.repo));
    if (!ref) return; // Mistral params.json: no revision
    expect(modelSchema.parse(model).layers).toEqual(ref.layers);
    expect(model.lookupParamsB).toEqual(ref.lookupParamsB);
    expect(model.routing).toEqual(ref.routing);
    expect(model.hiddenSize).toBe(ref.hiddenSize);
    expect(model.attentionHeads).toBe(ref.attentionHeads);
    expect(model.nativeWeightFormat).toBe(ref.nativeWeightFormat);
    expect(model.paramsB).toBeGreaterThan(ref.paramsB * 0.95);
    expect(model.paramsB).toBeLessThan(ref.paramsB * 1.05);
  });

  it("keeps Nano's unscaled GDP and MoE projections in BF16 on import", () => {
    const json = JSON.parse(readFileSync(path.join(upstream, "mistralai__NemoChonk-Nano-95B-A7B-Preview.json"), "utf8"));
    expect(convertHfConfig(json).model.extraUnquantizedParamsB).toBe(2.15);
  });

  it("estimates parameters from a raw config.json (Qwen3-8B ≈ 8.19 B)", () => {
    const json = JSON.parse(readFileSync(path.join(upstream, "Qwen__Qwen3-8B.json"), "utf8"));
    const { model, paramsSource } = convertHfConfig(json.config, { source: "Qwen/Qwen3-8B" });
    expect(paramsSource).toBe("estimate");
    expect(model.paramsB).toBeCloseTo(8.19, 1);
  });

  it.each([
    ["Qwen4-35B-A3B", 56.82, 20.48, 32.2, 10],
    ["Qwen3.8-Flash-Next", 180, 51.2, 120.8, 12],
  ] as const)("imports %s with n-gram tables and a compressed QSA index", (name, total, ngrams, routed, count) => {
    const json = JSON.parse(readFileSync(path.join(upstream, `Qwen__${name}.json`), "utf8"));
    const { model, paramsSource } = convertHfConfig(json);
    // The 35 I64 hash constants are metadata. Checkpoint totals include MTP.
    expect(paramsSource).toBe("safetensors");
    expect(model.paramsB).toBe(total);
    expect(model.ngramParamsB).toBe(ngrams);
    expect(model.expertParamsB).toBe(routed);
    expect(model.layers[1]).toEqual({ kind: "full", count, kvHeads: 2, headDim: 256, extraBytesPerToken: 64, replicateExtra: true, topK: 2048, indexScoreDim: 128 });

    const raw = convertHfConfig(json.config, { source: json.repo });
    expect(raw.paramsSource).toBe("estimate");
    expect(raw.model.paramsB).toBeGreaterThan(total * 0.95);
    expect(raw.model.activeParamsB).toBe(model.activeParamsB);
  });

  it("imports shared MLA latents and FP8 weights from Mistral params.json", () => {
    const { model } = convertHfConfig({
      dim: 6144, n_layers: 4, n_heads: 64, vocab_size: 204800,
      kv_lora_rank: 512, qk_rope_head_dim: 64,
      dsa: { head_dim: 128, sharing: "full,shared,full,shared" },
      kv_sharing: { source_layers_str: "0,1,0,1" },
      quantization: { qformat_weight: "fp8_e4m3" },
    });
    expect(model.nativeWeightFormat).toBe("fp8");
    expect(model.layers).toEqual([
      { kind: "mla", count: 1, kvLoraRank: 512, ropeHeadDim: 64, extraBytesPerToken: 132 },
      { kind: "mla", count: 1, kvLoraRank: 512, ropeHeadDim: 64 },
      { kind: "mla", count: 1, kvLoraRank: 512, ropeHeadDim: 64, extraBytesPerToken: 132, kvShared: true },
      { kind: "mla", count: 1, kvLoraRank: 512, ropeHeadDim: 64, kvShared: true },
    ]);
  });

  it("imports cross-layer KV sharing without a sparse indexer", () => {
    const { model } = convertHfConfig({
      hidden_size: 4096, num_hidden_layers: 4, num_attention_heads: 32, vocab_size: 32000,
      kv_lora_rank: 512, qk_rope_head_dim: 64, kv_source_layers: [0, 1, 0, 1],
    });
    expect(model.layers).toEqual([
      { kind: "mla", count: 2, kvLoraRank: 512, ropeHeadDim: 64 },
      { kind: "mla", count: 2, kvLoraRank: 512, ropeHeadDim: 64, kvShared: true },
    ]);
  });

  it("counts only Kimi's DSA layers among the NoPE latent caches", () => {
    const { model } = convertHfConfig({
      hidden_size: 7168, num_hidden_layers: 4, num_attention_heads: 96, vocab_size: 163840,
      kv_lora_rank: 512, mla_use_nope: true, linear_attn_config: { kda_layers: [1, 2], full_attn_layers: [3, 4] },
      dsa_config: { dsa_layers: [4], index_head_dim: 128, index_topk: 2048 },
    });
    expect(model.layers.slice(1)).toEqual([
      { kind: "mla", count: 1, kvLoraRank: 512, ropeHeadDim: 0, extraBytesPerToken: 132, topK: 2048 },
      { kind: "mla", count: 1, kvLoraRank: 512, ropeHeadDim: 0 },
    ]);
  });

  it("keeps MiniMax's MSA mask independent of the dense FFN mask and detects mixed weights", () => {
    const json = JSON.parse(readFileSync(path.join(upstream, "MiniMaxAI__MiniMax-M3.1-Flash.json"), "utf8"));
    const { model } = convertHfConfig(json);
    expect(model.paramsB).toBe(427.05);
    expect(model.layers).toEqual([{ kind: "full", count: 60, kvHeads: 4, headDim: 128, indexHeadDim: 128, topK: 2176, indexScoreDim: 512 }]);
    expect(model.expertParamsB).toBeCloseTo(57 * 128 * 3 * 6144 * 3072 / 1e9, 1);
    expect(model.nativeWeightFormat).toBe("nvfp4");
    expect(model.nativeNonExpertBitsPerParam).toBe(8.25);
  });

  it("counts LongCat's paired MLA blocks, shared BF16 index and one copy of the N-gram tables", () => {
    const json = JSON.parse(readFileSync(path.join(upstream, "meituan-longcat__LongCat-2.5.json"), "utf8"));
    const { model } = convertHfConfig(json);
    expect(model.layers).toEqual([
      { kind: "mla", count: 38, kvLoraRank: 512, ropeHeadDim: 64, extraBytesPerToken: 256, qkNopeHeadDim: 128, vHeadDim: 128, topK: 3088, indexScoreDim: 4096 },
      { kind: "mla", count: 38, kvLoraRank: 512, ropeHeadDim: 64, qkNopeHeadDim: 128, vHeadDim: 128, topK: 3088 },
    ]);
    expect(model.expertParamsB).toBeCloseTo(38 * 768 * 3 * 8192 * 2048 / 1e9, 1);
    expect(model.paramsB).toBeGreaterThan(1630);
    expect(model.paramsB).toBeLessThan(1650);
    expect(model.tags).toContain("vision");
    expect(model.ngramParamsB).toBeCloseTo(134.98, 2);
  });

  it("includes resident DeepSeek Engram tables without activating all rows", () => {
    const json = JSON.parse(readFileSync(path.join(upstream, "deepseek-ai__DeepSeek-V4.1-Flash-1214.json"), "utf8"));
    const { model } = convertHfConfig(json);
    const text = json.config.text_config;
    const base = convertHfConfig({ ...text, engram_num_embeddings: [] }).model;
    expect(model.lookupParamsB).toBe((384006168 + 384016682) * 256 / 1e9);
    expect(model.paramsB - base.paramsB).toBeCloseTo((384006168 + 384016682) * 256 / 1e9, 1);
    expect(model.activeParamsB).toBe(base.activeParamsB);
  });

  it("imports DeepSeek V4 compressed attention, including V4.1 shared compressed caches", () => {
    const base = { hidden_size: 4096, num_hidden_layers: 4, num_attention_heads: 64, vocab_size: 129280, head_dim: 512, sliding_window: 128, index_head_dim: 128 };
    // V4: every layer with a ratio compresses its own KV; ratio-4 layers carry the indexer. The fifth entry is an MTP layer.
    const v4 = convertHfConfig({ ...base, compress_ratios: [0, 4, 128, 4, 0], expert_dtype: "fp4", quantization_config: { quant_method: "fp8" } }).model;
    expect(v4.nativeWeightFormat).toBe("mxfp4");
    expect(v4.nativeNonExpertBitsPerParam).toBe(8);
    expect(v4.layers).toEqual([
      { kind: "compressed", count: 1, headDim: 512, window: 128 },
      { kind: "compressed", count: 2, headDim: 512, compressRatio: 4, window: 128, extraBytesPerEntry: 68 },
      { kind: "compressed", count: 1, headDim: 512, compressRatio: 128, window: 128 },
    ]);
    // V4.1: only kv_source_layer_ids store compressed entries; the others keep their window.
    const v41 = convertHfConfig({ ...base, compress_ratios: [0, 2, 2, 1, 0], kv_source_layer_ids: [1, 3], index_source_layer_ids: [1, 2, 3] }).model;
    expect(v41.layers).toEqual([
      { kind: "compressed", count: 2, headDim: 512, window: 128 },
      { kind: "compressed", count: 1, headDim: 512, compressRatio: 2, window: 128, extraBytesPerEntry: 68 },
      { kind: "compressed", count: 1, headDim: 512, compressRatio: 1, window: 128, extraBytesPerEntry: 68 },
    ]);
  });

  it("alternates KDA and MLA in Ling's text decoder, excluding the vision tower and MTP", () => {
    const json = JSON.parse(readFileSync(path.join(upstream, "inclusionAI__Ling-3.2-air.json"), "utf8"));
    const { model } = convertHfConfig(json);
    expect(model.ssmStateBytes).toBe(4);
    expect(model.layers).toMatchObject([
      { kind: "linear", count: 35, ssmElements: 32 * 128 * 128, convElements: 3 * 3 * 32 * 128 },
      { kind: "mla", count: 7, kvLoraRank: 512, ropeHeadDim: 64 },
    ]);
  });

  it("keeps ERNIE's MLA-DSA layers separate from HCA and reads the logical MXFP4 expert count", () => {
    const json = JSON.parse(readFileSync(path.join(upstream, "baidu__ERNIE-5.5-Flash-Preview.json"), "utf8"));
    const { model, paramsSource } = convertHfConfig(json);
    expect(paramsSource).toBe("safetensors");
    expect(model).toMatchObject({ paramsB: 299.56, expertParamsB: 289.9, nativeWeightFormat: "mxfp4", nativeNonExpertBitsPerParam: 8 });
    expect(model.layers).toEqual([
      { kind: "compressed", count: 37, headDim: 512, window: 128, compressRatio: 128 },
      { kind: "mla", count: 6, kvLoraRank: 512, ropeHeadDim: 64, extraBytesPerToken: 68, qkNopeHeadDim: 192, vHeadDim: 256, topK: 2048, indexScoreDim: 8192 },
    ]);
  });

  it("counts Bienenelfe KV sources independently of the layers that select keys", () => {
    const json = JSON.parse(readFileSync(path.join(upstream, "Aleph-Alpha__Bienenelfe-1.1.json"), "utf8"));
    // Let one more layer read layer 4 without changing the indexer layout.
    json.config.kv_source_layers[24] = 4;
    const { model } = convertHfConfig(json);
    expect(model.layers).toMatchObject([
      { kind: "sliding", count: 40, window: 513 },
      { kind: "full", count: 3, fixedKv: { bytesPerHead: 144, replicatedBytesPerToken: 84 } },
      { kind: "full", count: 7, kvShared: true },
    ]);
  });

  it("sums per-block experts of NAS-pruned MoE (Nemotron 3.5 Bolt)", () => {
    const json = JSON.parse(readFileSync(path.join(upstream, "nvidia__NVIDIA-Nemotron-3.5-Bolt-74B-A9B-BF16.json"), "utf8"));
    const { model } = convertHfConfig(json);
    expect(model.expertParamsB).toBeGreaterThan(66.1 * 0.95);
    expect(model.expertParamsB).toBeLessThan(66.1 * 1.05);
  });

  it("recognizes ModelOpt mixed-precision NVFP4 checkpoints", () => {
    const json = JSON.parse(readFileSync(path.join(upstream, "mistralai__Mistral-Large-4-1T-A52B.json"), "utf8"));
    json.config.quantization_config = {
      quant_method: "modelopt", quant_algo: "MIXED_PRECISION",
      quantized_layers: { "model.layers.0.mlp.experts": { quant_algo: "NVFP4" } },
    };
    expect(convertHfConfig(json).model.nativeWeightFormat).toBe("nvfp4");
  });

  it("produces YAML that parses back under models:", () => {
    const json = JSON.parse(readFileSync(path.join(upstream, "google__gemma-4-31B.json"), "utf8"));
    const yaml = modelToYaml(convertHfConfig(json).model);
    expect(yaml).toMatch(/^ {2}- id: gemma-4-31b/);
    expect(yaml).toContain("{ kind: sliding, count: 50");
    const parsed = parse(`models:\n${yaml}`) as { models: unknown[] };
    expect(modelSchema.parse(parsed.models[0]).importProvenance?.params).toBe(convertHfConfig(json).paramsSource);
    const manual = convertHfConfig(json, { paramsB: 31, activeParamsB: 10 });
    expect(manual.model.importProvenance).toEqual({ params: "option", activeParams: "option" });
  });
});
