import type { ModelSpec } from "../config-schema";

export function isMoE(m: ModelSpec): boolean {
  return m.activeParamsB !== undefined && m.activeParamsB < m.paramsB * 0.8;
}

/** Cache-bearing layers. */
export function totalLayers(m: ModelSpec): number {
  return m.layers.reduce((a, g) => a + g.count, 0);
}

/** Decoder layers (used to distribute weights in PP). */
export function decoderLayers(m: ModelSpec): number {
  return Math.max(m.numLayers ?? 0, totalLayers(m));
}

/** TP degree compatible with the model's heads (vLLM constraints). */
export function isValidTp(m: ModelSpec, tp: number): boolean {
  if (tp === 1) return true;
  if (m.attentionHeads % tp !== 0) return false;
  return m.layers.every((g) => (g.kind !== "full" && g.kind !== "sliding") || g.kvHeads % tp === 0 || tp % g.kvHeads === 0);
}
