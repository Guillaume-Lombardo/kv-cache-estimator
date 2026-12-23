# KV cache estimator

**How much GPU memory, how many GPUs and what budget to serve an open-weight LLM.** Weights, KV cache, runtime overhead, throughput and latency-target sizing for vLLM / llm-d, SGLang, ZML / LLMD, TensorRT-LLM, llama.cpp, Ollama and MLX, on 33 NVIDIA, AMD and Apple Silicon GPUs and 107 models.

![Estimator overview: model and GPU choice, memory per GPU, sessions by context](docs/images/overview.png)

French and English interface · light, dark or system theme · shareable URLs · JSON API and CLI · no GPU needed to run it.

## What it answers

| Question | Where |
|---|---|
| Does the model fit? How much KV cache per request, how many concurrent sessions? | Indicators, memory bar, **Detail** tab |
| Which inputs can I check? What happens if memory peaks coincide or the GPU reaches its theoretical peak? | [Ranges and confidence](docs/calculation.md#ranges-and-confidence) |
| How fast? Tokens per second per session, in aggregate and per GPU; prefill time | **Throughput** tab |
| How many GPUs for N requests per second within TTFT and ITL targets, at what cost? Aggregated or prefill/decode disaggregated (llm-d)? | **Sizing → Load and latency** (or **What hardware do I need?**) |
| Cheapest deployment or fewest GPUs for N full-context sessions, including replicas | **Sizing → Concurrent sessions** |
| Which of several setups is best? | **Comparison** tab (up to six pinned scenarios) |
| What about a model that is not in the list? | **Import a model** tab, by Hugging Face repository |

| Load-first sizing | Unusual attention layouts (DeepSeek V4, 8 × B200, DP-attention) |
|---|---|
| ![Load-first sizing: workload inputs and replica-aware card recommendations ranked by cost](docs/images/load-slos.png) | ![Results for DeepSeek V4 Flash: compressed attention layers, sessions by context, launch command](docs/images/results.png) |

## Quick start

Node.js 22.13 or newer with Corepack (`package.json` pins pnpm):

```bash
corepack enable && pnpm install --frozen-lockfile
pnpm run dev                          # http://localhost:3000
pnpm run build && pnpm start          # production
```

Or the image of the latest release (`linux/amd64` and `linux/arm64`; features merged since then arrive with the next release):

```bash
docker run --rm -p 3000:3000 ghcr.io/guillaume-lombardo/kv-cache-estimator:latest
```

Mounting your own catalogue, serving under a URL prefix such as `/kv-estimator`, health checks, Traefik and releases are covered in [docs/deployment.md](docs/deployment.md).

## API and CLI

The additive `confidence` object records sources, overrides, limitations and sensitivity to assumptions for the reference instance. It uses no measured correction. Browser-only models require the local JSON export unless also installed in the server catalogue.

Every scenario is a URL. The same parameters return the full JSON report, with every issue carrying a stable `code`:

```bash
curl 'http://localhost:3000/api/estimate?model=qwen3-32b&gpu=h100&n=2&ctx=65536&rps=4&lang=en'
pnpm run estimate model=qwen3-32b gpu=h100 n=2 ctx=65536 rps=4    # same report, offline
```

| Parameter | Meaning | Parameter | Meaning |
|---|---|---|---|
| `model`, `gpu`, `eng` | Catalogue identifiers | `in`, `out` | Average prompt and output tokens |
| `n`, `tp`, `mode` | GPU count, TP degree (PP = n / TP), `tp-pp` or `dp-ep` | `rps` | Requests per second |
| `w`, `kv` | Weight and KV cache formats | `ttft`, `itl` | Targets: seconds to first token, ms between tokens |
| `ctx` | Context length in tokens | `usd` | Price per GPU-hour |
| `r` | Reserve outside the engine, % | `mbt`, `ovh` | Tokens per scheduling step, measured overhead in GiB |
| `mem`, `off` | Visible GiB per GPU, CPU offload GiB per GPU | `lang` | `fr` or `en` |
| `start` | Entry path: `hardware` (default) or `load` | `tab` | `detail`, `perf`, `sizing`, `compare`, `import`; legacy `workload` means `sizing` |
| `obj` | Sizing objective: `load` (default) or `sessions` | `ns` | Target concurrent full-context sessions, positive integer (default 32) |
| `strategy` | `cost` (default), `simplicity` or `headroom` | `group` | `all` (default), `nvidia-dc`, `amd-dc`, `pcie` or `apple` |

For llama.cpp, try `pnpm run estimate eng=llama-cpp model=qwen3-8b n=1 w=q4_0 kv=q8_0 ctx=8192`. The profile assumes a fully GPU-resident GGUF on one host. It models layer splitting as pipeline parallelism, with up to four active slots and a 512-token microbatch. The example command starts one slot. For multiple slots, multiply the per-session context by the slot count for `--ctx-size` and set `--parallel` accordingly. Check the actual GGUF size and backend support before deployment. CPU inference and partial weight offload are outside this profile.

Engines and cards that do not work together are never combined. `eng=mlx` alone selects a Mac, and `gpu=m5-max-128` alone selects an engine that runs on it. When a link names both, the card is kept and the engine is replaced, with an `incompatible-hardware` entry in `adjustments`. Sizing leaves incompatible cards out and lists them in `sizing.incompatibleGpus`:

```bash
pnpm run estimate eng=mlx model=qwen3-8b w=mlx-4bit ctx=8192 obj=sessions ns=4       # Macs only
pnpm run estimate eng=tensorrt-llm model=qwen3-32b gpu=h200 n=2 ctx=32768            # NVIDIA only
pnpm run estimate eng=ollama model=qwen3-8b gpu=rtx-4090 w=q4_0 kv=q8_0 ctx=8192
```

For repeated parameters the last value wins on the page, in the API and across CLI arguments. For example, `ctx=4096&ctx=8192` selects 8192 tokens.

The JSON export, API and CLI include [`sizing` version 1](docs/calculation.md#deployment-plans-in-json), the deployment recommendations for the active objective in the selected group. The existing `results` and `workload` still describe the selected instance and its load analysis. For example, `pnpm run estimate model=qwen3-32b gpu=h100 n=2 ctx=65536 obj=sessions ns=32` selects a two-GPU instance and recommends 10 H100s for 32 full-context sessions.

The URL includes the selected tab and sizing objective/inputs when copying a link. Default view values are omitted: `start=hardware`, `obj=load`, `ns=32`, and an unspecified tab (`detail`, or `sizing` for `start=load`). An explicitly selected tab is always kept, including `tab=detail`, so it also overrides the recipient’s browser preference. An explicit `tab` takes priority over the tab saved in this browser; without it, the saved tab is used for the hardware entry path.

The report adds `adjustments`, an array of nonblocking query corrections with `parameter`, `received`, `retained` (strings, or `null` when removing an optional override), and a stable `reason`. For example, `n=3&tp=2` keeps three GPUs and adjusts TP to a divisor. Reasons are `unknown-identifier`, `gpu-count-not-offered`, `invalid-tp`, `context-out-of-bounds`, `unsupported-format`, `dp-unavailable`, `incompatible-hardware`, and `invalid-value` (including rounded numbers). A valid query returns an empty array. Existing report fields are preserved.

Unknown identifiers return HTTP 400 (exit code 2 for the CLI). The interface instead falls back and explains each correction in the messages panel, in the selected language. Models imported in this browser are resolved before checking the link; they remain unavailable to the API and CLI unless added to their catalogue.

Compare offline measurements with `pnpm run benchmark benchmarks/vllm.json`. The [benchmark protocol](docs/benchmarks.md) includes a collection plan, metric definitions and independent validation of local calibration factors.

## How it works

Each GPU's memory is split the way the engine splits it. KV memory determines how many sessions can stay resident. The scheduler sets an additional limit on simultaneous decoding.

```mermaid
flowchart LR
  G["Visible GPU memory<br/>nvidia-smi / amd-smi"] --> R["Reserve<br/>outside the engine"]
  G --> B["Engine budget<br/>--gpu-memory-utilization"]
  B --> W["Weights<br/>params × bits ÷ TP, PP, EP"]
  B --> O["Runtime overhead<br/>activation peak, logits,<br/>CUDA graphs"]
  B --> K["KV pool"]
  K --> S["KV-resident sessions<br/>per scheduler"]
  S --> A["Active sessions<br/>smaller of the two limits"]
  L["Scheduler limit<br/>maxNumSeqs"] --> A
```

vLLM pays the runtime overhead from its budget. SGLang's `--mem-fraction-static` covers weights and KV only, so the overhead must fit in the reserve. TensorRT-LLM's `--free_gpu_memory_fraction` applies to what weights and buffers leave free. On Apple Silicon, the visible memory is the default Metal limit, a share of the memory the Mac also uses for macOS and applications.

KV per request follows each model's attention layout:

| Layers | KV per token and layer |
|---|---|
| GQA / MHA | KV heads × (K dim + V dim) × bytes |
| Sliding window | Same, capped at the window when the engine frees expired blocks |
| MLA (DeepSeek, Kimi, GLM) | (latent rank + RoPE dim) × bytes, plus sparse-indexer keys |
| Compressed (DeepSeek V4) | One shared K = V entry per `compressRatio` tokens, plus a raw window |
| Linear / SSM (Mamba, DeltaNet) | Constant state per request, whatever the context |

Parallelism changes where it lands. TP shards KV heads and replicates them beyond their count, and replicates MLA latents. PP sizes the most loaded stage. DP-attention keeps each request on one GPU and shards only routed experts.

Choose **How much fits on my hardware?** to inspect an instance, or **What hardware do I need?** (`?start=load`) to enter a model, average prompt/output lengths, request rate and latency targets. Switching paths keeps the model, context, engine, formats and both sets of targets. The **Reference instance** section holds the selected cards. The first matching deployment reflects the current sort and filter. Applying a row returns to hardware mode with one instance configured; the table's replicas describe the complete deployment.

Use the arrow keys to browse hardware, engine and format choices. Press Space or Enter to select one. In sizing fields, press Enter, Tab or leave the field to apply an edit. Escape cancels it. An empty or invalid required field restores its previous value. Use whole tokens and sessions, and positive rates and latencies such as `0.01` req/s and `0.18` seconds. Clear a custom price to return to the catalogue price.

Use **Pin** to save a snapshot in this browser, change the settings, then open **Compare** to inspect differences or load a saved scenario. To try a new model, select **Import a model** beside the model picker. Fetch a public repository, choose a JSON file or paste JSON and select **Convert**. Check the preview and select **Use in the estimator**. Editing the input clears the preview. A link to a local import requires the same model on the receiving side.

The five result tabs are **Detail**, **Throughput**, **Sizing**, **Comparison** and **Import a model**. Sizing has two objectives sharing one table: **Load and latency** (average requests, SLOs, aggregated versus P/D deployment) and **Concurrent sessions** (worst-case full contexts, with replicas). Compare **Cost** across all replicas, **Simplicity** for the fewest servers (even with a distributed pipeline), and **Headroom** for spare capacity at each card’s minimum GPU count. Select a strategy to see its plan for each card. The [ranking rules](docs/calculation.md#recommendation-strategies) account for missing prices and latency targets. Sort by hourly cost (default) or total GPUs without changing the winners. Share the strategy and card group in a link or run `pnpm run estimate obj=sessions ns=32 strategy=simplicity group=nvidia-dc`. Memory errors link directly to the minimum one-session plan at the current context.

The workload model is first order. Each request holds its prompt plus half its output in KV on average. Prefills take a share of compute and slow decoding. Little's law gives the concurrency, then replicas share the traffic. Formulas, engine profiles and assumptions are in [docs/calculation.md](docs/calculation.md).

## Hardware, engines and models

| Group | GPUs |
|---|---|
| NVIDIA data center | V100 · A100 (SXM 40/80 GB, PCIe 80 GB) · H100 (SXM, NVL) · H200 (SXM, NVL) · GH200 (96/144 GB) · B200 (HGX, GB200 NVL72) · B300 (HGX, GB300 NVL72) |
| AMD data center | MI300X · MI325X · MI355X |
| PCIe: inference and workstations | L4 · A10 / A10G · L40S · RTX PRO 6000 · RTX 4090 · RTX 5090 |
| Apple Silicon: unified memory | M5 Max (36/64/128 GB) · M5 Ultra (96/256/512 GB) · M5 Pro (64 GB) · M4 Max (64/128 GB) · M3 Ultra (96 GB) |

In the interface, pick a family in one of these groups, then a variant (memory size, form factor, rack).

| Engine | Hardware | Profile |
|---|---|---|
| vLLM / llm-d | NVIDIA, AMD | Reference: memory accounting and defaults from vLLM v0.32 source |
| SGLang | NVIDIA, AMD | 0.5.22 documentation and source, partially verified |
| ZML / LLMD | NVIDIA, AMD | LLMD documentation and ZML library code, partially verified |
| TensorRT-LLM | NVIDIA (not V100) | `trtllm-serve` 1.3.0 documentation and source, partially verified |
| MLX | Apple Silicon | `mlx_lm.server` 0.32.2 source; one Mac, not intended for production by its authors |
| llama.cpp | NVIDIA, AMD, Apple Silicon | `llama-server` 1.2.0 with a fully GPU-resident GGUF |
| Ollama | NVIDIA, AMD, Apple Silicon | 0.40.25, GGUF models, one request at a time; low confidence |

None of these four profiles has been compared with a measurement. See [what each one assumes](docs/calculation.md#tensorrt-llm).

**Formats:** BF16, FP16, FP8, INT8, INT4, MXFP4 and NVFP4 weights; BF16, FP16, FP8 and NVFP4 KV cache. GGUF Q4_0 and Q8_0 for llama.cpp and Ollama, and MLX 4-bit and 8-bit for MLX, as weights and KV cache. A format needs both the GPU and the engine; limited or unverified ones carry a warning.

**Models:** 107 open-weight models from Mistral, Qwen, DeepSeek, Kimi, GLM, MiMo, Gemma, Llama, NVIDIA and more. Add one from Hugging Face in the UI, or with `pnpm run import-model --hf org/name --append`. The web importer is anonymous. For gated or private repositories, set `HF_TOKEN` for the CLI only.

Everything lives in `config/estimator.yaml`, read at startup. Point `KV_ESTIMATOR_CONFIG` at another YAML or JSON file to replace it without rebuilding. Run `pnpm run check-config` to validate a file. Schema and import details are in [docs/catalogue.md](docs/catalogue.md).

## Limits

These are capacity and first-order performance estimates, not benchmarks. Validate a model, engine and hardware combination before relying on it for production. Not modelled:

- prefix-cache reuse, speculative decoding and LoRA adapters;
- distribution across several Macs, and CPU or partially offloaded inference;
- encoder activations for vision and audio models;
- queueing before prefill, and network latency between prefill and decode pools.

## Development

```bash
pnpm run check-config && pnpm run typecheck && pnpm test && pnpm run build
```

CI runs the same checks, then builds and smoke-tests the container at the root and under `/kv-estimator`.

Write documentation, comments and docstrings in English. Do not edit the snapshots in `config/upstream/`, which are copies of external `config.json` files. Every UI string and catalogue message exists in French and English: `t("…", "…")` in components, `tr(lang)` in `src/lib`, `{ fr, en }` in the catalogue.
