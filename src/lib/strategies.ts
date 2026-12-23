import type { DeploymentSizingRow } from "./workload";

export const STRATEGIES = ["cost", "simplicity", "headroom"] as const;
export type Strategy = typeof STRATEGIES[number];

type Row = DeploymentSizingRow;
const pipeline = (r: Row) => r.pp > 1;

/** Pack whole local replicas together. Multi-node replicas get dedicated nodes. */
export function deploymentNodes(r: Row) {
  const size = r.gpuCount!;
  const slots = r.gpu.maxGpusPerNode;
  return size <= slots
    ? Math.ceil(r.replicas / Math.floor(slots / size))
    : r.replicas * Math.ceil(size / slots);
}

function simplicity(a: Row, b: Row) {
  const multiNode = (r: Row) => Number(r.gpuCount! > r.gpu.maxGpusPerNode);
  const distributed = (r: Row) => Number(pipeline(r) || r.mode === "dp-ep");
  return deploymentNodes(a) - deploymentNodes(b) || multiNode(a) - multiNode(b) || distributed(a) - distributed(b) ||
    a.gpus! - b.gpus! || a.replicas - b.replicas;
}

/** Compare feasible plans only. Keep the legacy shape order for cost ties.
 * For headroom, compare minimum-footprint layouts per card before comparing cards. */
export function comparePlans(a: Row, b: Row, strategy: Strategy) {
  const price = (r: Row) => r.cost?.usdPerHour ?? Infinity;
  const priceDiff = price(a) === price(b) ? 0 : price(a) - price(b);
  const byId = a.gpu.id < b.gpu.id ? -1 : a.gpu.id > b.gpu.id ? 1 : 0;
  return (strategy === "simplicity" ? simplicity(a, b) :
    strategy === "headroom" ? b.headroom! - a.headroom! : 0) ||
    priceDiff || a.gpus! - b.gpus! || Number(pipeline(a)) - Number(pipeline(b)) ||
    byId || a.gpuCount! - b.gpuCount! || Number(a.mode === "dp-ep") - Number(b.mode === "dp-ep") || a.tp - b.tp;
}

export function recommend(rows: Row[], strategy: Strategy) {
  let best: Row | null = null;
  for (const row of rows) {
    if (row.gpus === null || (strategy === "cost" && !row.cost)) continue;
    if (!best || comparePlans(row, best, strategy) < 0) best = row;
  }
  return best;
}
