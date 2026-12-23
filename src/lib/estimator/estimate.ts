import { kvStorage } from "./kv";
import { runtimeDefaults, runtimeOverhead } from "./runtime";
import { GIB, type Estimate, type EstimateInput } from "./types";
import { placedWeights } from "./weights";

export function estimate(input: EstimateInput): Estimate {
  const { gpu, engine, gpuCount: n, mode } = input;
  const tp = mode === "dp-ep" ? 1 : input.tp;
  const pp = mode === "dp-ep" ? 1 : Math.max(1, Math.round(n / tp));
  const { weights, layersPerStage } = placedWeights(input, tp, pp);
  const kv = kvStorage(input, tp, layersPerStage);
  const { totalBytes, perGpuBytes: weightsPerGpu, replicatedBytes } = weights;
  const { perRequestBytes, perRequestClusterBytes, perRequestPerGpuBytes } = kv;

  // --- Memory
  const gpuBytes = (input.memoryGiBOverride ?? gpu.memoryGiB) * GIB;
  const overhead = runtimeOverhead(input, tp);
  const reserveShare = input.reservePct / 100;
  // Either a share of the card, or a share of what weights and overhead leave free (TensorRT-LLM).
  const fromFree = engine.memory.reserveFromFree;
  const reservePerGpuBytes = reserveShare * (fromFree ? Math.max(0, gpuBytes - overhead.totalBytes - weightsPerGpu) : gpuBytes);
  const usablePerGpuBytes = gpuBytes - reservePerGpuBytes - (overhead.inBudget ? overhead.totalBytes : 0);
  const freeForKvPerGpuBytes = Math.max(0, usablePerGpuBytes - weightsPerGpu);
  const fitsWeights = weightsPerGpu <= usablePerGpuBytes;

  const sessionsPerGpu = perRequestPerGpuBytes > 0 ? Math.floor(freeForKvPerGpuBytes / perRequestPerGpuBytes) : 0;
  const schedulers = mode === "dp-ep" ? n : 1;
  const sessions = sessionsPerGpu * schedulers;
  const schedulerLimit = runtimeDefaults(engine, gpu, input.memoryGiBOverride, input.kvFormat.id).maxNumSeqs * schedulers;

  // --- CPU offload
  const offloadTotal = engine.features.kvOffload !== false ? (input.offloadGiBPerGpu ?? 0) * GIB * n : 0;
  const parkedSessions = perRequestClusterBytes > 0 ? Math.floor(offloadTotal / perRequestClusterBytes) : 0;
  const reloadMs = (perRequestPerGpuBytes / (gpu.hostLinkGBs * 1e9)) * 1000;

  return {
    tp,
    pp,
    layersPerStage,
    weights,
    kv,
    memory: {
      gpuBytes,
      reservePerGpuBytes,
      overhead,
      usablePerGpuBytes,
      freeForKvPerGpuBytes,
      freeForKvTotalBytes: fromFree
        ? Math.max(0, (gpuBytes - overhead.totalBytes) * n - (totalBytes + replicatedBytes)) * (1 - reserveShare)
        : Math.max(0, usablePerGpuBytes * n - (totalBytes + replicatedBytes)),
      kvBudgetTotalBytes: freeForKvPerGpuBytes * n,
    },
    offload: { totalBytes: offloadTotal, parkedSessions, reloadMs },
    modelPlusOneKvBytes: totalBytes + perRequestBytes,
    physicalOneRequestBytes: totalBytes + replicatedBytes + perRequestClusterBytes,
    fitsWeights,
    fitsOneRequest: fitsWeights && sessions >= 1,
    sessions,
    sessionsPerGpu,
    schedulerLimit,
    activeSessions: Math.min(sessions, schedulerLimit),
  };
}
