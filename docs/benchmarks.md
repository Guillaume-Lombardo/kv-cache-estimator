# Offline benchmarks

Run from the checkout after installing dependencies. The CLI uses the same catalogue
(`KV_ESTIMATOR_CONFIG` supported), capacity rules and operation timings as the estimator.
It reads a local JSON array and writes JSON to stdout. It never follows source links,
launches workloads, writes coefficients or changes defaults.

```bash
pnpm run benchmark benchmarks/vllm.json
pnpm run benchmark benchmarks/plan.json
pnpm --silent run benchmark my-runs.json > report.json
```

## Public observations

[vllm.json](../benchmarks/vllm.json) transcribes the **Available KV cache memory**
line from each EngineCore startup log. Each is one pre-allocation profile on one
NVIDIA H100 80GB HBM3 (catalogue H100 SXM), Llama 3.1 8B Instruct BF16,
TP/PP/DP 1, no speculation, 131072 maximum tokens, 8192 scheduled tokens,
zero serving requests. The non-default arguments leave GPU utilization at 0.90
([0.11.0 defaults](https://github.com/vllm-project/vllm/blob/v0.11.0/vllm/config/cache.py),
[0.14.1 defaults and auto KV](https://github.com/vllm-project/vllm/blob/v0.14.1/vllm/config/cache.py)).
The worker subtracts profiled non-KV memory from its requested budget.

| Source and worker implementation | KV | Observed GiB | Estimated GiB | Signed error |
|---|---|---:|---:|---:|
| [27604](https://github.com/vllm-project/vllm/issues/27604), [0.11.0](https://github.com/vllm-project/vllm/blob/v0.11.0/vllm/v1/worker/gpu_worker.py#L279-L301) | FP8 | 54.32 | 55.245 | +1.70% |
| [42510](https://github.com/vllm-project/vllm/issues/42510), [0.14.1](https://github.com/vllm-project/vllm/blob/v0.14.1/vllm/v1/worker/gpu_worker.py#L341-L365) | auto → BF16 | 51.39 | 55.245 | +7.50% |

To audit the transcription against the live issue bodies, run this optional
network check separately from the offline CLI. Compare the first budget line
with the JSON and check the configuration in each source before reuse.

```bash
for issue in 27604 42510; do
  gh api "repos/vllm-project/vllm/issues/$issue" --jq .body |
    grep -m1 -oE 'Available KV cache memory: [0-9.]+ GiB'
done
```

Both workers capture graphs later. The CLI excludes the catalogue's 1 GiB
CUDA graph allowance for these two profiles. For the KV metric, set
`point.cudaGraphsInBudget` to true only if the worker deducts graph memory
at profiling time (see [vLLM 0.21.0](https://github.com/vllm-project/vllm/blob/v0.21.0/vllm/v1/worker/gpu_worker.py#L400-L446)).
Check version and flags. The two accounting methods never share factors.

Both engines failed **after** profiling (FlashInfer compilation and block size 1,
respectively). These are comparison-only observations. Neither proves usable
capacity or serving speed. The checkpoint revisions and exact visible VRAM were
unreported. The latter checkpoint came from a ModelScope mirror. The estimator
uses catalogue memory and overhead, so it predicts the same free bytes for both
KV formats. Storage per token differs. Never infer a KV format effect from these
two different environments.

No public phase timing was accepted. [vLLM Buildkite](https://github.com/vllm-project/vllm/tree/2b62252d5a986fda1f90082bcc34bde331adf714/.buildkite/performance-benchmarks)
lists test definitions including dummy-weight latency runs. The [dashboard](https://perf.vllm.ai/)
returned HTTP 522 during collection. [Lambda's serving sweep](https://github.com/LambdaLabsML/vllm-benchmark/blob/3d11da2a5d69b51ddeac2a703396d2e0fc35a902/benchmark_v0.md)
varies asynchronous request counts. [SGLang 22355](https://github.com/sgl-project/sglang/pull/22355)
reports four-prompt prefill and median decode over a growing context.
None provides a verified isolated single-prompt or fixed-step sample for this corpus.

## Collect a run

[plan.json](../benchmarks/plan.json) has eight **unmeasured** points on H200.
It covers dense Qwen3, routed Qwen3, DeepSeek MLA and hybrid Qwen3-Next.
An absent `observation` requests predictions only. Copy the desired row for each
repetition, give it a unique `id`, and add an `observation` following the public
file. Keep the estimator commit and catalogue with your raw artifacts.

1. Pin the checkpoint repository and revision in `checkpoint`, the exact build in
   `engineVersion` and the machine, GPU variant, interconnect, driver, runtime,
   kernels, flags and input generation procedure in `environment`. Use a unique
   `source` URI or artifact path per sample. Keep the log, command and trace.
   The CLI checks structure and exact labels. The collector verifies their truth
   and independence, including aliases of the same artifact.
2. Use one idle node, contiguous ranks and pure tensor parallelism (`n = tp`).
   Match catalogue IDs `gpu`, `model`, `eng`, weight format `w`, KV format `kv`,
   reserve percentage `r` and max batched tokens `mbt`. Disable prefix reuse,
   offload, adapters and speculation. For timing, use fixed token IDs, warm up
   the same shape, synchronize all ranks around the phase and record elapsed
   wall time once per repetition. Exclude queues, tokenization and transport.
3. Choose exactly one point per row. Enter one positive numeric `value` in the
   named unit with `statistic` set to `sample`. Reject means, percentiles,
   streaming TTFT, TPOT and total serving throughput at collection time.

| `point.metric` | `point.batch` | Measurement and meaning of `scenario.ctx` |
|---|---:|---|
| `kvBudgetGiBPerGpu` | 0 | vLLM startup budget before block rounding, minimum across ranks in GiB (2³⁰ bytes). Use configured max length. |
| `prefillMs` | 1 | Idle prefill of one uncached prompt of exactly ctx tokens, including all its chunks, in ms. |
| `decodeStepMs` | ≥1 | One synchronized decode iteration in ms, one token per active sequence, each attending to ctx positions including the current position. No concurrent prefill. |

The CLI rejects unknown fields, corrections, unsupported layouts, estimator
errors and batches above modeled capacity. Invalid input exits 2. Inspect
warnings, timing assumptions and per-operation seconds before using a result.

## Fit and validate

Assign `split` before measuring. Use `compare` for raw comparisons only.
Collect several independent `fit` samples and separate `validation` repetitions.
Put them in the same array in any order. For each identical scenario, point,
checkpoint, engine version and environment, the factor is the median of
**measured / predicted** over fit rows only. Multiply the baseline by that
factor. Both errors use 100 × (prediction − measurement) / measurement.

Only validation rows test the correction. A single fit exactly reproduces
its own observation. With no matching fit, calibration is null. A factor
describes repeatability at that point only. It cannot identify individual
operation efficiencies or establish accuracy on another shape or machine.
