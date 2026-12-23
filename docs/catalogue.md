# Catalogue

The catalogue (`config/estimator.yaml`) lists formats, engines, GPUs and models. This page covers its schema and how to add models. Back to the [README](../README.md).

## Loading and validation

The server reads `config/estimator.yaml` at startup. In development, it reads the file again on each request. Use a YAML or JSON override without rebuilding the application:

```bash
KV_ESTIMATOR_CONFIG=/etc/kv/estimator.yaml pnpm start
pnpm run check-config                         # Validate the default catalogue
pnpm run check-config /etc/kv/estimator.yaml    # Validate another file
```

Invalid configuration produces an error page. The schema is strict: unknown or misspelled keys are rejected.

## Configuration schema

Top-level sections are `defaults`, `performance`, `largeGpuCounts`, `intermediateGpuCounts`, `weightFormats`, `kvCacheFormats`, `engines`, `gpus` and `models`. See the English comments in `config/estimator.yaml` and the strict schema in [config-schema.ts](../src/lib/config-schema.ts).

The public schema assembles the sections, applies catalogue defaults and checks duplicate IDs and references across sections. The [schema modules](../src/lib/schema/) define formats, GPUs, engines and models (including layer groups). They share the localized text and support definitions in `common.ts`. Browser imports use the same `modelSchema` as catalogue validation. Only [load-config.ts](../src/lib/load-config.ts) reads the catalogue file for the estimator.

`largeGpuCounts` (default `[16, 32, 64, 72]`) are always offered above 8 GPUs, 72 only for NVL72 domains. `intermediateGpuCounts` (default `[12, 24, 48]`, optional) are offered only for cards whose servers or interconnect domain they fill, and when the model and engine have a valid layout at that size; set it to `[]` to keep the previous list. See [GPU counts](calculation.md#gpu-counts).

Example model entry to add under `models` in a complete catalogue:

```yaml
- id: qwen3-32b
  name: Qwen3-32B
  family: Qwen (Alibaba)
  source: Qwen/Qwen3-32B
  revision: 9216db5781bf21249d130ec9da846c4624c16137
  paramsB: 32.76
  hiddenSize: 5120
  vocabSize: 151936
  attentionHeads: 64
  layers:
    - { kind: full, count: 64, kvHeads: 8, headDim: 128 }
  maxContext: 32768
  maxContextExtended: 131072
  nativeWeightFormat: bf16
  officialWeightFormats: [bf16, fp8, int4]
```

Layer kinds are `full`, `sliding` (`window`), `mla` (`kvLoraRank`, `ropeHeadDim`, `extraBytesPerToken`, `kvShared`) and `linear` (`ssmElements`, `convElements`).

`full` layers also accept sparse-attention indexes: `extraBytesPerToken` with `replicateExtra` (a fixed-size index key kept on every TP rank, Qwen QSA), `indexHeadDim` (one index key at the selected KV precision, kept on every TP rank, MiniMax MSA), `fixedKv` (`bytesPerHead`, `replicatedBytesPerToken`: kernel-defined storage independent of the KV format, Bienenelfe 1.1) and `kvShared` (K/V read from an earlier layer). `ngramParamsB` declares a quantizable n-gram lookup table (Qwen4) included in `paramsB` and held by a single pipeline stage.

Optional performance fields come from the matching snapshots in `config/upstream`. They do not change cache or weight allocation.

- `lookupParamsB` excludes other lookup tables (Engram and LongCat 2.0) from streamed weight reads at non-expert precision. Unlike `ngramParamsB`, it makes no assumption about pipeline placement.
- `routing: { experts, topK, layers }` describes uniform routed experts and active fan-out per token. Variable per-block routing is left unspecified.
- MLA groups accept `qkNopeHeadDim` and `vHeadDim`. The importer uses the hybrid MLA dimensions for ERNIE and the regular attention dimensions elsewhere.
- `full`, `mla` and `compressed` accept `topK` and `indexScoreDim`. The latter is the number of elements scored per candidate, from index heads × dimension divided by pooling. It is omitted on layers reusing a selection. GLM-5.3 uses 2048 tokens on all 78 layers and scores keys on 21. GLM-5.3-Flash treats the budget as tokens and amortizes the key scan over four tokens. A partial Kimi DSA list only limits the indexed subset.
- Budgets approximate visible tokens. QSA treats indexer_budget as tokens. MSA converts blocks to tokens. Mandatory local and initial selections are added where supplied, assuming no overlap. For CSA, topK counts compressed entries and `sharedRatio` describes entries read from another layer. HCA without a selection budget scans all compressed entries.

GPU entries can set `family` and `variant` (picker grouping: the family is chosen first, then the variant), `segment` (`datacenter` or `pcie`), `vendor` (`nvidia`, `amd` or `apple`), `unifiedMemory` (see below), `interconnect.fabric` (the scale-up fabric name used in messages, `NVLink` by default) and `priceUsdPerHour`. Supply a positive indicative USD price per GPU-hour or omit the field if unknown. An optional `priceNote` (string or localized `{ fr, en }`) can record the source, date or limitations. The planner displays it only when that catalogue price applies. The bundled snapshot uses indicative on-demand rates from October 2026, including estimates and low-confidence entries flagged in the file. Prices are static and exclude host, network, storage and other charges. Verify them with your provider. `defaults.workload` sets the initial workload. All new fields are optional, so catalogues written for earlier versions still validate.

A card whose memory is shared with the CPU sets `unifiedMemory: { totalGiB, systemReserveGiB }`. Its `memoryGiB` is then the default GPU limit, at most `totalGiB − systemReserveGiB`.

Engine entries describe their hardware and its restrictions:

| Field | Meaning |
|---|---|
| `vendors` | Vendors the engine runs on, `[nvidia, amd]` when omitted. Other cards are incompatible |
| `gpus` | Support level of the engine on a given card, for example `unsupported` for TensorRT-LLM on V100 |
| `modelGpus` | Model series that run only on some GPU architectures: `models` (matched in the id, name or repository, variants included), `architectures` and an optional `note` |
| `vendorFormats`, `gpuFormats` | Format support for one vendor or one card. They can only lower the engine's general support |
| `features.disaggregation` | `false` skips prefill/decode disaggregation in sizing. Default `true` |
| `slidingWindowExcludedKvFormats` | KV formats refused for models with sliding-window layers |
| `memory.reserveFromFree` | The reserve is a share of the memory left after weights and overhead. Requires `overheadInBudget: true` |
| `memory.scoreMatrixKvFormats` | KV formats whose attention stores its score matrix in the activations |
| `runtime.byKvFormat` | Scheduler defaults imposed by a KV format, ahead of the memory tiers |

All of these are optional. See the [engine profiles](calculation.md#engine-profiles) for how they are used.

Text shown in the interface (descriptions, notes, support notes, labels, GPU names) accepts either one string for both languages or one string per language:

```yaml
notes:
  - Same text in both languages.
  - { fr: "Licence Mistral Research (usage commercial soumis à accord).", en: "Mistral Research License (commercial use requires an agreement)." }
```

The catalogue contains 107 models across Mistral, Z.ai (GLM), Moonshot (Kimi), Xiaomi (MiMo), Qwen, NVIDIA, Google (Gemma), DeepSeek, OpenAI (gpt-oss), Meta (Llama and Muse), MiniMax, Reflection AI, Aleph Alpha, StepFun, Meituan (LongCat), inclusionAI (Ling), Tencent (Hunyuan), Baidu (ERNIE), Cohere, IBM (Granite) and Microsoft (Phi). Entries with a verified configuration revision have upstream snapshots in `config/upstream/`, originally collected on `feat/kv-cache-estimator`. Other entries use public architecture information with a `confidence` level (`high`, `medium`, `low`); the UI marks medium and low confidence. Some active parameter counts, including Kimi K3, GLM-5.3, MiMo-V2.6-Pro and Ring-2.6-1T, are estimates. Muse Spark Open's official repository is gated, so its architecture comes from a public republication of its `config.json`.

## Import a model

Convert a Hugging Face `config.json` or Mistral `params.json` into a catalogue entry:

```bash
pnpm run import-model --hf Qwen/Qwen3-8B          # download config.json and the parameter count from the Hub
pnpm run import-model path/config.json
pnpm run import-model path/config.json --append
pnpm run import-model config.json --source org/repo --params 235 --active 22 --id my-model
```

Without `--append`, the command prints YAML. With `--append`, it validates both the original catalogue and the proposed YAML or JSON before replacing the file atomically. The directory must be writable and the CLI must be able to preserve the file owner, group and permissions. If an import is interrupted, check that no other import is running before removing a leftover `<catalogue>.import.tmp`. Duplicate IDs leave the catalogue untouched. Use `--id` to choose another ID. With `--hf org/name --revision main`, the entry records the commit SHA returned by the Hub.

The web importer (`/api/hf-model?repo=org/name`) now fetches public repositories anonymously, even if the server has `HF_TOKEN` set. Remove that variable from the server. For gated or private repositories, set `HF_TOKEN` in the CLI environment and run `pnpm run import-model --hf org/name` locally. You can also paste or upload JSON directly in the browser. Repeated conversions use the first available ID (`-import`, `-import-2`, …) so saved imports stay available in that browser.

The converter recognizes GQA/MHA, sliding windows (`layer_types`, `hybrid_layer_pattern`, `sliding_window_pattern`), Llama 4 chunked attention, MLA and DSA indexers (including IndexShare and pooling), cross-layer KV sharing (`kv_source_layers`), Mamba-2, Gated DeltaNet, KDA, NAS-pruned `block_configs`, and Mistral's `params.json` structure.

It also recognizes DeepSeek V4 compressed attention (`compress_ratios`, including V4.1 shared compressed caches) and Nemotron-H `layers_block_type`, Qwen4 n-gram tables and QSA indexes, MiniMax MSA indexes and NVFP4-packed experts, Kimi K3.1 DSA, LongCat double blocks and over-encoding tables, Ling hybrid KDA/MLA groups, ERNIE 5.5 MXFP4 experts and MLA-DSA, and Bienenelfe 1.1 sparse caches.

Parameter counts use this priority:

1. The explicit `--params` option.
2. Safetensors metadata from a `{repo, revision, config, parameterMetadata}` envelope, as stored in `config/upstream/`.
3. An estimate from architecture dimensions: attention, MLPs, experts and linear layers.
4. The repository name when a dimension-based estimate is unreliable, for example with packed tensors.

New imports persist optional `importProvenance` in YAML, JSON and browser storage. Its `params` field identifies the source of the total count (`option`, `safetensors`, `repo-name` or `estimate`). For active parameters, `activeParams` distinguishes a user option from an estimate. Older entries remain readable and their count provenance stays unknown. A revision identifies a declared configuration and does not attest to its contents.

Active MoE parameters are estimated unless supplied. The native format comes from `quantization_config`; SSM state uses FP32 when the configuration requires it (`mamba_ssm_cache_dtype`). The 56 upstream snapshots include source revisions. Tests check that the converter reproduces the catalogue's layer definitions for each snapshot.
