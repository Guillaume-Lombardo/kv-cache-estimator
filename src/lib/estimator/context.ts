import type { ModelSpec } from "../config-schema";

/** 8k to 1M in doubling steps (powers of 2): presets and chart rows. Any context length can be entered. */
export const CONTEXT_STEPS = [8, 16, 32, 64, 128, 256, 512, 1024].map((k) => k * 1024);

/** Accepted context lengths, in tokens. */
export const MIN_CONTEXT = 256;
export const MAX_CONTEXT = 16 * 1024 * 1024;

/** Short label: binary units for multiples of 1024 (131072 → 128k), decimal otherwise (200000 → 200k). */
export function contextLabel(tokens: number): string {
  const binary = tokens % 1024 === 0;
  const m = binary ? 1024 * 1024 : 1e6;
  const k = binary ? 1024 : 1000;
  if (tokens >= m) return `${+(tokens / m).toFixed(2)}M`;
  if (tokens >= k) return `${+(tokens / k).toFixed(1)}k`;
  return String(tokens);
}

/** "131072", "128k", "200 k", "1.5M", "1,5M" → tokens (k = 1024 when the result is whole, else 1000). */
export function parseContext(text: string): number | null {
  const m = text.trim().replace(",", ".").match(/^(\d+(?:\.\d+)?)\s*([kKmM]?)$/);
  if (!m) return null;
  const x = Number(m[1]);
  const unit = m[2].toLowerCase();
  if (!unit) return Math.round(x);
  const binary = unit === "k" ? 1024 : 1024 * 1024;
  const decimal = unit === "k" ? 1000 : 1e6;
  // "128k" means 131072 (power-of-two contexts); "200k" with a fraction-free decimal reading stays 200000.
  return Number.isInteger(x) && Number.isInteger(Math.log2(x)) ? x * binary : Math.round(x * decimal);
}

/** Preset context lengths up to `limit`, plus the model limits and `extra` values, sorted without duplicates. */
export function contextCandidates(m: ModelSpec, extra: number[] = []): number[] {
  const limit = m.maxContextExtended ?? m.maxContext;
  const all = [...CONTEXT_STEPS.filter((t) => t <= limit), m.maxContext, ...(m.maxContextExtended ? [m.maxContextExtended] : []), ...extra];
  return [...new Set(all)].sort((a, b) => a - b);
}

export function windowLabel(window: number): string {
  return window < 1024 ? `${window} tok.` : contextLabel(window);
}
