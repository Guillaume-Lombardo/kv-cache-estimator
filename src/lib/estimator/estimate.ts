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
  const reservePerGpuBytes = gpuBytes * (input.reservePct / 100);
  const overhead = runtimeOverhead(input, tp);
  const usablePerGpuBytes = gpuBytes - reservePerGpuBytes - (overhead.inBudget ? overhead.totalBytes : 0);
  const freeForKvPerGpuBytes = Math.max(0, usablePerGpuBytes - weightsPerGpu);
  const fitsWeights = weightsPerGpu <= usablePerGpuBytes;

  const sessionsPerGpu = perRequestPerGpuBytes > 0 ? Math.floor(freeForKvPerGpuBytes / perRequestPerGpuBytes) : 0;
  const schedulers = mode === "dp-ep" ? n : 1;
  const sessions = sessionsPerGpu * schedulers;
  const schedulerLimit = runtimeDefaults(engine, gpu, input.memoryGiBOverride).maxNumSeqs * schedulers;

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
      freeForKvTotalBytes: Math.max(0, usablePerGpuBytes * n - (totalBytes + replicatedBytes)),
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
