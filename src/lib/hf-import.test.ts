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
    expect(model.hiddenSize).toBe(ref.hiddenSize);
    expect(model.attentionHeads).toBe(ref.attentionHeads);
    expect(model.nativeWeightFormat).toBe(ref.nativeWeightFormat);
    expect(model.paramsB).toBeGreaterThan(ref.paramsB * 0.95);
    expect(model.paramsB).toBeLessThan(ref.paramsB * 1.05);
  });

  it("estimates parameters from a raw config.json (Qwen3-8B ≈ 8.19 B)", () => {
    const json = JSON.parse(readFileSync(path.join(upstream, "Qwen__Qwen3-8B.json"), "utf8"));
    const { model, paramsSource } = convertHfConfig(json.config, { source: "Qwen/Qwen3-8B" });
    expect(paramsSource).toBe("estimate");
    expect(model.paramsB).toBeCloseTo(8.19, 1);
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
      { kind: "mla", count: 6, kvLoraRank: 512, ropeHeadDim: 64, extraBytesPerToken: 68 },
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
    expect(() => modelSchema.parse(parsed.models[0])).not.toThrow();
  });
});
