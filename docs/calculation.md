# Calculation model and engine profiles

What the estimator computes, the formulas behind each figure, and how engine profiles change them. Back to the [README](../README.md).

## Code structure

The UI, API and CLI share [calc.ts](../src/lib/calc.ts). It re-exports the public functions and types from [estimator/](../src/lib/estimator/). Internal modules import each other directly to keep dependencies one-way.

- `estimate.ts` combines weight placement, KV storage and runtime overhead into memory, session and offload budgets. Weight placement supplies the layer count for the busiest pipeline stage to the KV calculation.
- `weights.ts`, `kv.ts` and `runtime.ts` own those three calculations. They share model geometry, context helpers and GPU/engine support rules from `model.ts`, `context.ts` and `support.ts`.
- `diagnostics.ts` checks the input and completed estimate in a fixed order. The first occurrence of each localized title survives, then issues are sorted by severity with ties in insertion order.

The estimator uses only types from the [catalogue schema](catalogue.md#configuration-schema). File access stays in the server and CLI loader.

## Ranges and confidence

The **Ranges and confidence** panel, JSON export, API and CLI share [one assessment](../src/lib/confidence.ts). The top-level `confidence` object describes the selected instance at full context. Workload feasibility and each sizing row retain their own diagnostics. The planner never uses range endpoints to select hardware.

- `status` is `invalid` on any blocking issue, with `sensitivity: null` even if raw arithmetic yields positive throughput. Otherwise it is `conditional` for warnings, an uncertain architecture, imports, missing revision or checkpoint, or fallback assumptions about routing, MLA dimensions or sparse selection. Inspect `reasons` and the existing issue codes. Even `theoretical` means uncalibrated.
- `provenance` separates catalogue profiles (including mounted files), browser imports, [parameter sources](catalogue.md#import-a-model) and user overrides. Architecture and engine confidence describe those inputs only and default to high in the schema. The architecture revision does not pin an alternate checkpoint. Optional overrides are null when absent. Reserve counts as an override when different from the configured default, offload when positive. A manually entered value carries no measurement guarantee.
- `assumptions` records the loading and GPU paths, configured efficiencies and the binding capacity limit. The performance endpoints also report the dominant decode cost. The two comparisons below vary independently. They are sensitivity checks, with no probability or error coverage. Real workloads can be slower or use more memory than either case.

| Sensitivity | Configured endpoint | Alternative endpoint |
|---|---|---|
| `memory` | Fixed runtime and graphs plus the larger of activation and sampler peaks | `simultaneousPeaks` adds both peaks, as if both sets of buffers remained live. Recompute the busiest GPU’s KV budget and scheduler-capped active sessions. A manual runtime replaces both estimates, so this endpoint is null. |
| `performance` | Catalogue memory and compute efficiencies at batch one and the configured full batch, plus one idle prefill | `peakComputeAndBandwidth` sets both efficiencies to 1. GPU counts, context, batch, communication times and lack of overlap stay fixed. This is an ideal hardware scenario. |

For a static memory fraction, simultaneous peaks can exceed the reserve while the nominal KV budget stays unchanged. In that case `fitsReserve` is false and the alternate active count is null. With runtime inside the budget, losing the last session yields zero. Neither outcome changes the configured estimate.

`evidence.failedStartupsBeforeGraphs` contains the two [offline comparisons](benchmarks.md#public-observations) with their original environments and source links. These are separate examples, even when identifiers match. Both vLLM startups failed after profiling KV memory and before serving requests. They establish neither usable capacity nor a throughput or latency correction.

### Compute precision and engine support

The GPU entry for the resident weight format selects the rate. A limited GPU path uses the 16-bit proxy, as does a missing peak for the requested precision. The catalogue can distinguish MXFP4 and NVFP4 on the same GPU. An engine or vendor restriction still affects compatibility and can block a scenario. It does not by itself imply dequantization. Explicit load-time conversions select the resident format first. Native mixed projections use their own GPU path. These are modelling choices, not a trace of a running kernel.

For H100 and ZML, the pinned [dispatcher](https://github.com/zml/zml/blob/3500e88cf84e0e98d37b0f6048e6af9d33bc6108/zml/moe/moe.zig#L96-L101) falls through to [generic Triton with BF16 activations](https://github.com/zml/zml/blob/3500e88cf84e0e98d37b0f6048e6af9d33bc6108/zml/moe/triton.zig#L43-L45) for MXFP4 experts. LLMD loading remains unverified. Previously this uncertainty hid the GPU limitation and selected FP8 (1,979 TFLOPS). The corrected proxy uses BF16 (989 TFLOPS) while keeping packed MXFP4 storage.

Reproduce with `pnpm run estimate model=mistral-5-nano gpu=h100 n=2 tp=2 eng=zml w=mxfp4 kv=bf16 ctx=32768`. Against the previous calculation, expert prefill rises from 64.82 to 129.71 ms and total prefill from 331.00 to 395.89 ms. Shared FP8 projections stay at 181.71 ms. Active capacity (150) and decode (306.97 tok/s alone, 8,718.20 tok/s at full load) are unchanged for this example. All figures are predictions.

## Inputs

| Input | Control |
|---|---|
| Model | Search by name, family or architecture keyword |
| Context | Any length (`200k`, `1.5M`, `131072`), doubling presets from 8k to 1M, and the model's native and extended limits; extended and unsupported contexts are marked |
| GPU | A family, then a variant. NVIDIA data center: V100, A100 (SXM 40 / 80 GB, PCIe 80 GB), H100 (SXM, NVL), H200 (SXM, NVL), GH200 (96 / 144 GB), B200 (HGX, GB200 NVL72), B300 (HGX, GB300 NVL72). AMD data center: MI300X, MI325X, MI355X. PCIe: L4, A10 / A10G, L40S, RTX PRO 6000, RTX 4090, RTX 5090. Apple Silicon: M5 Max, M5 Ultra, M5 Pro, M4 Max, M3 Ultra. Choosing a card the engine does not support switches the engine, with a notice |
| GPU count | 1 to 8, then 16, 32, 64; 72 for NVL72 domains. 12, 24 and 48 appear only when usable (see [GPU counts](#gpu-counts)) |
| Parallelism | TP/PP with selectable TP degree (PP = GPU count / TP), or DP-attention + EP for MoE |
| Engine | vLLM / llm-d, ZML / LLMD, SGLang, TensorRT-LLM, MLX, llama.cpp or Ollama. Choosing an engine that does not support the card switches the card, with a notice; both GPU and engine must support the format |
| Formats | BF16, FP16, FP8, INT8, INT4, MXFP4, NVFP4 weights; BF16, FP16, FP8, NVFP4 KV; Q4_0 and Q8_0 (GGUF), MLX 4-bit and 8-bit for both. Formats unknown to both the card and the engine are hidden |
| Reserve | Percentage of each GPU left outside the engine: `1 − --gpu-memory-utilization` (vLLM) or `1 − --mem-fraction-static` (SGLang). TensorRT-LLM: share of the memory left free by weights and buffers, `1 − --free_gpu_memory_fraction` |
| Advanced | Visible memory per GPU from `nvidia-smi` / `amd-smi` (Mac: `iogpu.wired_limit_mb` ÷ 1024), tokens per scheduling step, measured activation and runtime memory, KV offload to CPU RAM |
| Workload | Average prompt and output tokens, request rate, TTFT and ITL targets, price per GPU-hour (Sizing → Load and latency, also available in the load-first sidebar) |

The URL stores the scenario settings for sharing. Models imported only into browser storage must also be available in the receiving browser.

### GPU counts

1 to 8 and the large sizes (`largeGpuCounts`, 72 only for NVL72 domains) are always offered. The intermediate sizes (`intermediateGpuCounts`, 12, 24 and 48 by default) appear only when both conditions hold:

1. **Topology**: the count fills whole servers (a multiple of `maxGpusPerNode`) or fits in one scale-up domain (`nvlinkDomain`). 12, 24 and 48 on GB200 and GB300 NVL72 (trays of 4) and GH200 (4 per node); 24 and 48 on 8-GPU servers, HGX or PCIe.
2. **Layout**: at least one layout the sizing tables would test, a valid TP degree that divides the count (within the scale-up domain or the server) with the rest in PP, or DP-attention + EP for a MoE, has no blocking parallelism error for the model and engine: TP or PP unsupported, heads not divisible, PP above the layer count, DP-attention unavailable or expert parameters unknown.

Format, context and capacity errors do not hide a size: they do not depend on the layout, or they change with the context and the reserve, and a larger instance is often what makes the model fit. A link or a model, card or engine change that lands on a size no longer offered falls back to the default count (links) or to 8 (interface, with a notice). Both sizing objectives walk the same list, so they can recommend 12, 24 or 48.

## Results and limitations

The main indicators show model weights (total and per GPU), logical and replicated KV per request, model plus one KV cache, free KV memory in GiB, KV-resident sessions, the scheduler limit and active sessions. Other panels provide:

- Per-layer KV details, sessions at each context step and an indicative `vllm serve` command.
- Estimated per-session and aggregate throughput, prefill time, memory/compute limits and CPU offload.
- Sizing → Load and latency: concurrency needed against capacity at the average request length, TTFT, ITL, replicas, aggregated versus prefill/decode-disaggregated serving with the KV traffic between pools, cost per hour and per million tokens, and the cheapest instance shape on every card.
- Sizing → Concurrent sessions: replica-aware deployment for a target number of full-context sessions. Both objectives share the same card table, group filters and cost/GPU sort selector.
- Up to six pinned scenarios for comparison, and a JSON export.

Unsupported options are disabled with a reason on hover. Limited or unverified options remain selectable with warnings. Format choices adjust when switching model, GPU or engine, with a notice explaining the fallback. Loading a link also reports corrected identifiers, GPU counts, TP, context, formats, modes and numeric inputs; imported models are resolved from browser storage first. The API and CLI expose the same nonblocking corrections as `adjustments` while continuing to reject unknown identifiers. Warnings are ordered by severity.

Any blocking error marks the configuration invalid. The UI retains theoretical memory figures but removes success indicators. Invalid configurations are excluded from sizing recommendations and comparison winners.

### Session counts in JSON exports, the API and the CLI

`results.sessions` keeps its original meaning of full-context KV residency. `results.schedulerLimit` is the instance-wide sequence limit. `results.activeSessions` is the maximum concurrent batch used for `results.decodeTokPerSecFullLoad`. The scheduler limit models `maxNumSeqs` only. A lower vLLM token budget per step (`mbt`) can further restrict decoding, so throughput may be optimistic in that case. The separate `workload.capacityPerInstance` applies the same two limits at the average resident length, which can allow more active requests. Without KV paging, it stays at the full context.

For example, `pnpm run estimate eng=vllm model=qwen3-8b gpu=a100-80 n=1 ctx=1024 in=1023 out=1` gives 386 resident sessions and a scheduler limit of 256. Up to 256 sessions can decode at once. A target of 300 requires two one-GPU replicas with a combined active capacity of 512.

### Deployment plans in JSON

The JSON export, API and CLI add a `sizing` object independently of the visible tab. Version 1 has `version: 1`, `objective` (`sessions` or `load`), `targetSessions` (the effective `ns` for sessions, otherwise `null`), `rows` and `incompatibleGpus` (IDs of the cards of the selected group on which the engine does not run the model, absent from `rows`). The inputs for load sizing are in `scenario.workload`. The separate top-level `workload` always analyzes the selected instance shape, even in sessions mode.

The additive fields `strategy` and `group` default to `cost` and `all`. The `rows` array keeps the selected strategy’s shape per card in the selected group, in cost order regardless of the browser sort. The `recommendations` object maps `cost`, `simplicity` and `headroom` to their respective winning rows, or `null` when none qualify. A different strategy can choose a different shape for the same card.

Each row contains `gpuId`, a localized `note` or `null`, and the best `plan` or `null` if unreachable. Its `pricing` records `source` (`catalogue`, `override` or `missing`), `usdPerGpuHour` or `null`, and the applicable catalogue `note` or `null`. Each plan includes the following fields.

- `headroom` as a fraction from 0 to 1, `limitingFactor` (`capacity`, `prefill`, `ttft` or `itl`) and estimated server counts (`nodes` for the deployment and `nodesPerInstance` for one replica).
- `gpus` = `replicas` × `gpusPerInstance`, with `mode`, `tp`, `pp`, `weightFormat` and `kvFormat` for one replica, including format fallbacks.
- `concurrency` (required across replicas, unrounded for load) and `capacity` (replicas times the smaller of `kvCapacityPerInstance` and `schedulerLimitPerInstance`). KV capacity uses the full context for sessions. For load, it uses the average resident length, or the full context when the engine does not page its KV cache.
- `ttftSeconds`, `itlMs` and `cost` for the deployment. Missing prices give `cost: null`. Otherwise cost contains `usdPerHour`, `usdPerMillionOutput` and `usdPerMillionTotal`. Sessions count only decoded tokens, so both token costs are equal.
- `disaggregatedGpus` for a separate prefill/decode deployment of the same shape when available for load, otherwise `null`.

## Calculation model

- Weights use parameter counts and effective bits, including quantization scales (for example INT4 g128 = 4.25 bits and NVFP4 = 4.5 bits). Embeddings, lm_head and designated unquantized parameters stay at 16 bits. `nativeBitsPerParam` handles specific native checkpoints, such as Kimi K2.5 INT4 g32 at 4.5 bits. `nativeNonExpertBitsPerParam` keeps the other quantized weights at their own precision when a native checkpoint quantizes only the experts further, such as DeepSeek V4 (FP4 experts, FP8 elsewhere); DP-attention replicates them at that precision.
- GQA/MHA KV = layers x KV heads x (K dimension + V dimension) x bytes x tokens.
- Sliding-window KV is capped only when the engine both applies the window and frees expired blocks.
- MLA KV = layers x (latent rank + RoPE dimension) x bytes x tokens, plus DSA indexer storage and scales where applicable. Layers that read an earlier layer's latent (cross-layer KV sharing, `kvShared`) store only their indexer keys.
- Linear/SSM cache is recurrent state plus convolution state, constant per request. `ssmStateBytes` can require FP32.
- Compressed attention (DeepSeek V4 CSA/HCA, `compressed` layers) stores one shared K = V vector per `compressRatio` tokens, plus the most recent `window` tokens uncompressed and the sparse indexer keys per compressed entry (`extraBytesPerEntry`). TP replicates it like an MLA latent. The compressors' FP32 state is not counted.
- TP shards KV heads and replicates them when TP exceeds their count. Each TP rank stores a full MLA latent.
- PP uses whole layers and sizes for the most heavily loaded stage: ceil(layers / PP), selecting the most expensive cache layers because exact ordering is unknown. Input/output embeddings are included; tied embeddings are copied at both ends. PP greater than the decoder layer count is invalid.
- DP-attention + EP shards only routed experts (`expertParamsB`). All non-expert tensors remain on every GPU at their respective precisions. Unknown expert parameter counts block capacity validation. Each request resides on one GPU.
- Usable memory per GPU = visible memory − reserve − runtime overhead when the engine budget includes it (vLLM). Runtime overhead = max(activation peak, sampler logits) + fixed runtime memory + CUDA graphs. The activation peak covers one scheduling step of `maxNumBatchedTokens` tokens: the gated MLP's gate/up and activated outputs (3 × width × 2 bytes per token, sharded by TP) plus a few hidden-size buffers. The MLP width comes from the parameters per decoder layer (active experts for MoE). Sampler logits are `maxNumSeqs` × vocabulary × 4 bytes. A measured value from the engine's startup log can replace the estimate.
- KV-resident sessions = floor((usable memory on the limiting GPU − its weights) / its KV per request). DP-attention sums the per-GPU counts. Each session uses the full selected context without prefix reuse. The memory bar and cumulative token count reflect this capacity.
- Active sessions = min(KV-resident sessions, scheduler limit). TP×PP shares one scheduler. DP-attention has one scheduler per GPU, so the instance limit is GPU count × `maxNumSeqs`. Full-load decode throughput and its comparison cost use active sessions.
- Total physical free KV memory = total usable memory - physical weights, including replicas. A separate conservative budget multiplies the limiting GPU's free memory by GPU count. This budget drives session capacity and is shown when it differs from physical free memory.
- Model plus one KV reports physical usage, including replication. Its fit verdict uses the limiting GPU; a logical sum is also shown when different.
- Recommendations exclude blocking format, parallelism, context and capacity errors. A visible-memory override applies only to its original GPU type.
- Launch commands use the native repository or a format-specific `checkpoints` mapping. Missing checkpoints are explicitly marked as required input. No command is given (`command: null`) when the engine, card, model, formats or parallel layout are incompatible. A lack of memory alone does not remove it. Files that a command writes get a new name, so existing ones are never overwritten.
- CPU offload parks queued, preempted or reusable sessions. It does not increase simultaneous decoding capacity. Reload time = per-GPU KV / CPU-to-GPU bandwidth.

### Prefill and decode

Each pass sums four times. For non-routed weights, routed experts and attention separately, use the larger of bytes / effective HBM bandwidth and FLOPs / effective compute. Add communication without overlap. The decode bound names the largest contribution after grouping operations by memory or compute and comparing with communication. Catalogue efficiencies apply throughout. These estimates have no measured calibration.

- Weight projections use two FLOPs per active parameter per token and the effective weight format. Native mixed checkpoints use the non-expert precision for shared projections. Attention, index scores and recurrent work use the BF16 rate (FP16 on V100), independently of weight and cache formats. KV precision affects bytes. Prefill HBM accounts for weight reads per scheduler chunk and one resident KV write, omitting temporary buffers and repeated tile reads.
- For length L, causal attention visits about L²/2 pairs per head. With a confirmed sliding window or a sparse limit, V = min(L, limit) gives V × (L − V/2) pairs and V decode reads even when expired pages remain resident. Sparse selection never shrinks allocated KV. MLA prefill uses the expanded QK and V dimensions, with 128 per missing non-RoPE or V dimension for legacy entries. Absorbed decode uses twice the latent rank plus the RoPE dimension. Shared latents still incur reads.
- Sparse layers with known budgets attend to at most topK tokens or compressed entries, plus the raw window for compressed attention. Index owners scan the candidate keys, even when other layers reuse their selections. Where dimensions are known, approximate each score by a dot product per index head. Pooling amortizes this cost. Selection, sorting, candidate pruning, gathers, overlap with local blocks and irregular memory accesses are omitted. Missing limits retain dense attention. See [catalogue assumptions](catalogue.md).
- TP splits projection and attention work over the stage and respects KV replication. PP models balanced stages, one prompt traversing them in series, and ceil(batch / PP) decode sequences per microbatch. The balanced approximation ignores stage skew and bubbles at saturation. DP-attention keeps each prompt and shared projections on one rank. Decode uses ceil(batch / DP) local sequences. Only routed experts span EP ranks. Uniform independent routing with fraction f = topK / experts touches a fraction 1 − (1 − f)^tokens of expert weights, with at least one expert on the busiest rank. Absent routing data, estimate f from residual active parameters or the global active fraction. Ignore n-gram lookup traffic and expert imbalance.
- Each communication costs configured startup latency per chunk or decode step plus payload / one-way bandwidth. For a two-byte hidden vector, charge two ring all-reduces per TP layer (each moves 2 × (TP − 1) / TP vectors per token), one handoff per PP boundary, or EP dispatch and combine per routed layer (each moves topK × (EP − 1) / EP vectors per local token). Missing routing uses one remote-vector opportunity per decoder layer in each direction. Contiguous ranks use the scale-up link within its domain, including NVL72. Beyond a bridge in the same node, use PCIe latency and host-link bandwidth. PCIe-only cards use their interconnect bandwidth. Other transfers use network latency and networkGBsPerGpu. EP charges one startup at the widest scope and sums the local and remote byte shares at their respective bandwidths on the last rank. No topology contention, collective algorithm selection or overlap is simulated.
- The JSON export, API and CLI keep the existing scalar results. `results.performance` adds per-operation seconds, precision, attention participants and assumptions. Idle prefill latency is for one prompt. Service seconds per prompt divide a balanced wave (one prompt per DP rank, experts processing the whole wave) by DP × PP. Its reciprocal is an ideal aggregate prefill rate before memory and scheduler constraints. The workload fields use the actual input length.

### Workload and limits

- Workload (first order, no queueing): each request holds input + output/2 KV tokens on average. When the engine does not page its KV cache (`kvPaging: false`: MLX, llama.cpp, Ollama), it reserves its full context instead. Concurrency is capped by that capacity and `maxNumSeqs`. Prefills take a share u = rate × prefill service seconds; compute-bound steps slow down by 1/(1 − u). TTFT = single-prompt prefill / (1 − u), ITL = step time at the solved concurrency, concurrency = rate × (TTFT + output × ITL) by Little's law. Replicas share the rate evenly. Costs use `priceUsdPerHour` from the catalogue (indicative on-demand prices, October 2026) or the price entered for the selected card.
- In prefill/decode disaggregation, each instance has bandwidth B = GPUs per instance × `performance.networkGBsPerGpu` × 10⁹ bytes/s. Prefill TTFT includes one prompt's KV bytes (including replication) divided by B. The decode pool runs without prefill interference. Both pools must sustain the full KV stream of requests/s × KV bytes per prompt. It must fit within prefill replicas × B outbound and decode replicas × B inbound, in addition to the memory and latency constraints.
- Not modelled: prefix-cache reuse, speculative decoding, LoRA adapters, vision/audio encoder activations, DeepSeek V4 compressor state, allocator fragmentation beyond the reserve, queueing before prefill, and network latency between prefill and decode pools. The report and the UI list these items.

These are capacity and first-order performance estimates, not deployment benchmarks. Validate the chosen model, backend and hardware combination before relying on the result for production sizing.

## Engine profiles

Each profile declares weight and KV format support (`native`, `limited`, `unverified`, `unsupported`). An unverified format remains selectable but carries a warning.

`memoryFormat` describes a conversion performed at load time, such as an FP8 file dequantized into BF16 GPU memory. Memory estimates use the loaded format. When the loaded precision is unverified, the estimate assumes the file format and also reports the BF16 alternative.

Capabilities use three states: `true`, `false`, or `unverified`. They cover KV paging, pool preallocation, prefix caching, continuous batching, sliding-window attention, block reclamation, TP, PP, DP-attention and offload. Paging and pool preallocation can coexist.

Sliding-window memory savings require both `slidingWindowAttention: true` and `slidingWindowFreesBlocks: true`. Missing attention support is a blocking error because model outputs would be incorrect. Unverified block reclamation means allocating the full context.

`vendorFormats` restricts formats for one GPU vendor within an engine, for example AWQ/GPTQ, which vLLM does not support on ROCm.

`memory` describes how the engine sizes its KV pool. With `overheadInBudget: true` (vLLM), the memory fraction also pays for the profiled activation peak, non-PyTorch memory and CUDA graphs; with `false` (SGLang), `--mem-fraction-static` covers weights and KV only, and the overhead must fit in the reserve. `runtime` gives the scheduler defaults, optionally by GPU memory (`byMemory`); vLLM uses 16384 tokens per step and 1024 sequences from 160 GiB, 8192 / 1024 from 70 GiB except A100, and 2048 / 256 otherwise. `reserveFromFree: true` (TensorRT-LLM) applies the reserve to the memory left after weights and overhead instead of the whole card. `flags` provides the launch command and options for the indicative command line.

### SGLang

The profile follows SGLang 0.5.22: server arguments, quantization documentation and `memory_hook.py` for memory accounting. RadixAttention, the hybrid sliding-window pool, pipeline parallelism, DP-attention with expert parallelism (`--attn-dp-size`, `--ep-size`) and HiCache offloading are supported. The chunked-prefill size follows GPU memory (2048 to 16384 tokens). By default SGLang reserves at least 10 GiB outside its static fraction on GPUs above 60 GiB; a reserve smaller than the estimated activations raises a warning. The profile has medium confidence: it is sourced from documentation and code, not measured.

### ZML / LLMD

The profile distinguishes ZML's LLMD server from llm-d, the vLLM orchestrator.

Server capabilities (PagedAttention, continuous batching, tensor parallelism and prefix caching) come from the [LLMD documentation](https://zml.ai/llmd/). Format, KV precision and sliding-window observations refer to the CUDA backend of [ZML at revision 3500e88](https://github.com/zml/zml/tree/3500e88cf84e0e98d37b0f6048e6af9d33bc6108), dated October 9, 2026. They do not establish that LLMD exposes every library capability:

- FP8, MXFP4 and NVFP4 weights exist in the library and remain quantized in memory; LLMD loading support is unverified.
- INT4 and INT8 are TODOs in `zml/nn.zig`.
- FP8 KV is rejected by FA2/FA3 and disabled in the Triton wrapper.
- Kernels apply sliding-window attention, but the library does not reclaim pages outside the window, so the profile applies no VRAM savings.

Pool preallocation, PP, DP-attention and offload remain unverified in this profile.

### TensorRT-LLM

NVIDIA only. The profile follows `trtllm-serve` 1.3.0 with the PyTorch backend: [supported hardware](https://github.com/NVIDIA/TensorRT-LLM/blob/v1.3.0/docs/source/supported-hardware.md), [quantization matrix](https://github.com/NVIDIA/TensorRT-LLM/blob/v1.3.0/docs/source/features/quantization.md) and [memory accounting](https://github.com/NVIDIA/TensorRT-LLM/blob/v1.3.0/tensorrt_llm/_torch/pyexecutor/_util.py).

- KV budget = `--free_gpu_memory_fraction` × (visible memory − weights − activations − fixed memory). The same 10% reserve therefore leaves more KV memory than in vLLM.
- Formats follow the matrix by architecture: no FP8 weights on Ampere (FP8 KV cache remains available there), NVFP4 on Blackwell only, no AWQ/GPTQ on sm120. V100 is refused. Cards of a supported architecture that are missing from the official list are unverified.
- DeepSeek V4 and Kimi K3, variants included, run on Blackwell only. Other cards raise a blocking error and are left out of sizing.
- Chunked prefill is assumed. It is off by default, so the suggested command turns it on in a `trtllm.yaml` written to a new directory, along with attention DP and the host cache, which have no command-line option.
- The 0.5 GiB of fixed memory and 1 GiB of CUDA graphs per GPU are assumptions. Compare them with the startup log.

### Apple Silicon and MLX

MLX runs on Apple Silicon only. The profile follows [`mlx_lm.server`](https://github.com/ml-explore/mlx-lm/blob/v0.32.2/mlx_lm/SERVER.md) 0.32.2. Its authors do not recommend it for production.

**Memory.** CPU and GPU share the memory. A Mac counts as one GPU whose visible memory is the default Metal limit, taken as 74% of physical memory. That ratio is `recommendedMaxWorkingSetSize` measured on a single 24 GB M2 with macOS 27.3 and extended to the other sizes, because Apple documents none. The rest is left to macOS, applications and the CPU. A higher value entered as visible memory raises a warning with the `iogpu.wired_limit_mb` setting it needs, and an error when less than 8 GiB would remain for the system. The reserve is a margin below the limit.

**KV cache.** Caches are contiguous and there is no paging or admission control: each request counts its full context, including in the load analysis. No option limits the context, so exceeding the calculated capacity can make the process swap or fail. Quantized KV (4.5 or 8.5 bits per element with group scales) turns batching off, uses 512-token prefill steps and adds the attention score matrix of one layer (step × context × heads × 2 bytes) to the activations. It is refused for sliding-window models.

**Throughput.** Bandwidth comes from Apple's specifications. Apple publishes no TFLOPS: the catalogue value is the equivalent that reproduces, at the estimator's prefill efficiency, the LLaMA 7B F16 prefills [reported by llama.cpp users](https://github.com/ggml-org/llama.cpp/discussions/4167). The 32-core M5 Max and 64-core M5 Ultra are scaled by core count. Treat prefill times as an order of magnitude; they ignore thermal throttling and MLX's own kernels.

There is no hourly price, so a Mac never wins the cost strategy unless you enter one. Several Macs working together are not modelled.

### llama.cpp and Ollama

Both run GGUF models on NVIDIA, AMD and Apple Silicon, with the model fully on GPU. Layer splitting is modelled as pipeline parallelism, and each slot reserves its full context. Q4_0 and Q8_0 store one 16-bit scale per block of 32 values (4.5 and 8.5 bits). Quantized KV requires Flash Attention, which some models or backends refuse.

- [llama.cpp](https://github.com/ggml-org/llama.cpp/blob/v1.2.0/tools/server/README.md) 1.2.0: up to four slots and a 512-token microbatch. The suggested command starts one slot.
- [Ollama](https://github.com/ollama/ollama/blob/v0.40.25/docs/faq.mdx) 0.40.25: one request at a time, its documented default (`OLLAMA_NUM_PARALLEL`). Its KV types are `f16`, `q8_0` and `q4_0`. When memory runs short, it places layers on the CPU instead of failing and throughput collapses, so check `ollama ps`. Its separate MLX runner is not covered. Confidence is low.

## Unified sizing and entry paths

The default entry path starts from hardware. `start=load` is URL-serializable and opens Sizing immediately, placing the shared workload fields and context in the left column, with hardware settings collapsed. The card table comes before the current-instance and aggregated/P/D analysis in this path. Applying a card configures **one instance**, returns to hardware mode and displays a notice; replicas remain a deployment plan, not the instance's GPU count. The URL parameter `tab` selects `detail`, `perf`, `sizing`, `compare` or `import` and takes precedence over the saved tab. Legacy URL/saved tabs `workload` and `sizing` both open Sizing. `obj=sessions` selects the full-context sessions objective, and `ns` sets its target (default 32); `obj=load` is the default. Default view values are omitted from shared URLs when unspecified; an explicitly selected tab is always kept, even `detail` or the default `sizing` tab for the load entry path, to override the recipient’s browser preference. Existing workload URL parameters and JSON report fields are preserved.

Both objectives enumerate the same valid TP×PP and DP-attention instance shapes. Load and latency uses the existing average-resident-KV and fixed-point load model, finding the minimum replica count that meets TTFT and ITL. Concurrent sessions instead uses full-context KV capacity (capped by the engine's sequence limit per scheduler), with `replicas = ceil(target / capacityPerInstance)` and total capacity `replicas × capacityPerInstance`. It does not apply the workload SLOs or arrival rate. The displayed required concurrency and capacity cover all replicas.

For full-context sessions, TTFT is the idle prefill time for a whole context. ITL and output token cost use decode throughput at `ceil(target / replicas)` concurrent sessions per instance, without competing prefills. Hourly cost is total GPUs times the card's indicative hourly price. Output token cost is hourly cost divided by the aggregate decode tokens per hour, multiplied by one million. Load objective token cost instead uses the requested output traffic. The entered price and visible-memory override apply only to the selected card type.

### Recommendation strategies

Strategies compare aggregated deployments in the selected group, on the cards the engine supports. They use the minimum replicas for each feasible layout, keep supported formats and flag fallbacks. P/D counts are informational. The selected instance’s confidence and sensitivity ranges do not enter the ranking.

- **Cost** minimizes GPUs across all replicas times [price per GPU-hour](catalogue.md). Cards with missing prices still have a minimum-GPU row but cannot win cost. If none are priced, there is no cost winner.
- **Simplicity (fewest servers)** minimizes servers across the deployment. A server fits `floor(maxGpusPerNode / gpusPerInstance)` whole local replicas. Larger instances each get `ceil(gpusPerInstance / maxGpusPerNode)` dedicated servers. This assumes free placement and ignores availability and other tenants. At equal server counts, prefer each replica to fit on one node, then avoid PP and DP-attention + EP, then minimize total GPUs and finally replica count. This criterion measures fleet size. It can favor a distributed pipeline over independent instances when that saves a server. For example, with `model=qwen2.5-72b&ctx=32768&obj=sessions&ns=500&group=pcie`, a TP4×PP16 pipeline fits on eight servers. Ten independent TP8 replicas would use ten servers but avoid inter-node pipeline traffic.
- **Headroom** keeps only the minimum total GPU count **per card** before maximizing the unused fraction. For sessions this is `1 − target / capacity`. For load it is `1 − max(concurrency / capacity, prefill utilization, TTFT / target TTFT, ITL / target ITL)`. The first maximum in this order sets the limiting factor. This is slack at the requested load, not a forecast of additional requests per second. Prices and minimum GPU counts can differ across cards.

Remaining ties prefer lower known hourly cost, fewer GPUs, no PP, then GPU ID in code unit order, smaller instance, TP×PP before DP-attention, and lower TP. Strategies can agree. The table sort independently ranks by hourly cost (unknown last) or total GPUs, then the other metric, no PP and card name. Unreachable cards come last. A priced PP plan flags a TP-only alternative within ±10% cost.

For Qwen3-32B in BF16 with BF16 KV, vLLM, 10% reserve and 32 sessions at 32,768 tokens on H100 SXM, TP1×PP5 remains the cheapest modeled option: 5 GPUs, capacity 34, $16.50/h. TP2 serves nine sessions per instance. TP-only deployments need at least 8 GPUs ($26.40/h, 60% more), so the ±10% note does not apply. At equal total GPUs and price, TP without PP wins; for example, 80 sessions select three TP4 instances (12 GPUs, capacity 81) for cost. Headroom instead picks two TP2×PP3 instances (also 12 GPUs, capacity 84). This is a memory/cost recommendation, not a latency guarantee: the sessions objective exposes TTFT and ITL for that reason.
