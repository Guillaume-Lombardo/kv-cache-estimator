import type { EngineSpec, LayerGroup } from "../config-schema";
import { tr } from "../i18n";
import { windowLabel } from "./context";
import { slidingWindowSaves } from "./support";
import type { Estimate, EstimateInput, GroupBreakdown } from "./types";

function groupLabel(g: LayerGroup, t: ReturnType<typeof tr>): string {
  switch (g.kind) {
    case "full":
      if (g.kvShared) return t("Attention globale (KV partagé)", "Global attention (shared KV)");
      if (g.fixedKv) return t("Attention parcimonieuse", "Sparse attention");
      return t("Attention globale", "Global attention");
    case "sliding":
      return t("Fenêtre glissante", "Sliding window");
    case "mla":
      return g.kvShared ? t("MLA (latent partagé)", "MLA (shared latent)") : t("MLA (latent compressé)", "MLA (compressed latent)");
    case "linear":
      return g.label ?? t("Linéaire / SSM (état constant)", "Linear / SSM (constant state)");
    case "compressed":
      return g.compressRatio
        ? t(`Attention compressée (1/${g.compressRatio})`, `Compressed attention (1/${g.compressRatio})`)
        : t("Fenêtre glissante seule", "Sliding window only");
  }
}

/** Tokens retained by a sliding-window layer, depending on the engine. */
export function storedTokens(g: LayerGroup, ctx: number, engine: EngineSpec): number {
  if (g.kind === "sliding" && slidingWindowSaves(engine)) return Math.min(ctx, g.window);
  if (g.kind === "compressed") return compressedEntries(g, ctx) + Math.min(ctx, g.window);
  return ctx;
}

/** Compressed entries stored by a compressed-attention layer for ctx tokens. */
export function compressedEntries(g: Extract<LayerGroup, { kind: "compressed" }>, ctx: number): number {
  return g.compressRatio ? Math.ceil(ctx / g.compressRatio) : 0;
}

/** Shard a layer group's cache across GPUs in TP. */
function tpSharding(g: LayerGroup, tp: number, kvB: number): { perGpu: number; replication: number } {
  if (tp === 1) return { perGpu: 1, replication: 1 };
  switch (g.kind) {
    case "full":
    case "sliding": {
      const headsPerGpu = Math.ceil(g.kvHeads / tp);
      if (g.kind === "full" && g.fixedKv) {
        const { bytesPerHead, replicatedBytesPerToken } = g.fixedKv;
        const perGpu = (headsPerGpu * bytesPerHead + replicatedBytesPerToken) / (g.kvHeads * bytesPerHead + replicatedBytesPerToken);
        return { perGpu, replication: perGpu * tp };
      }
      // Indexer keys shared by all KV heads are stored once per TP rank: a fixed-size
      // extra (Qwen QSA, replicateExtra) or one key at the selected KV precision (MiniMax MSA).
      const index = (g.kind === "full" ? (g.indexHeadDim ?? 0) * kvB : 0) + (g.replicateExtra ? (g.extraBytesPerToken ?? 0) : 0);
      const perHead = (g.headDim + (g.headDimV ?? g.headDim)) * kvB + (g.replicateExtra ? 0 : (g.extraBytesPerToken ?? 0) / g.kvHeads);
      const perGpu = (headsPerGpu * perHead + index) / (g.kvHeads * perHead + index);
      return { perGpu, replication: perGpu * tp };
    }
    case "mla":
    case "compressed":
      // The MLA latent (or single shared KV head) has no head dimension: each TP rank keeps the whole cache.
      return { perGpu: 1, replication: tp };
    case "linear":
      return { perGpu: 1 / tp, replication: 1 };
  }
}

/** Cache storage for one request, including the most expensive pipeline stage. */
export function kvStorage(input: EstimateInput, tp: number, layersPerStage: number): Estimate["kv"] {
  const { model: m, engine, gpuCount: n, contextTokens: ctx, kvFormat, mode } = input;
  const kvB = kvFormat.bytesPerElement;
  const t = tr(input.lang ?? "fr");
  const B = t("o", "B");
  const groups: GroupBreakdown[] = [];
  const perLayer: { cost: number; group: number }[] = [];
  let perTokenBytes = 0;
  let constantBytes = 0;
  m.layers.forEach((g, gi) => {
    let bytes: number;
    let detail: string;
    switch (g.kind) {
      case "full":
      case "sliding": {
        const dv = g.headDimV ?? g.headDim;
        const tokens = storedTokens(g, ctx, engine);
        const indexDim = g.kind === "full" ? g.indexHeadDim ?? 0 : 0;
        let perTok = (g.kvHeads * (g.headDim + dv) + indexDim) * kvB + (g.extraBytesPerToken ?? 0);
        detail = t(`${g.kvHeads} têtes KV × (${g.headDim}+${dv})`, `${g.kvHeads} KV heads × (${g.headDim}+${dv})`);
        if (g.extraBytesPerToken) detail += t(` + ${g.extraBytesPerToken} o/tok (indexeur)`, ` + ${g.extraBytesPerToken} B/tok (indexer)`);
        if (indexDim) detail += t(` + ${indexDim} (clé d'index)`, ` + ${indexDim} (index key)`);
        if (g.kind === "full" && g.kvShared) {
          perTok = 0;
          detail = t("KV d'une couche précédente, non dupliqué", "K/V reused from an earlier layer");
        } else if (g.kind === "full" && g.fixedKv) {
          const { bytesPerHead, replicatedBytesPerToken } = g.fixedKv;
          perTok = g.kvHeads * bytesPerHead + replicatedBytesPerToken;
          detail = t(`${g.kvHeads} têtes KV × ${bytesPerHead} o + ${replicatedBytesPerToken} o d'index par GPU`, `${g.kvHeads} KV heads × ${bytesPerHead} B + ${replicatedBytesPerToken} B of index data per GPU`);
        }
        bytes = g.count * perTok * tokens;
        if (tokens === ctx) perTokenBytes += g.count * perTok;
        if (g.kind === "sliding")
          detail += slidingWindowSaves(engine)
            ? t(` · fenêtre ${windowLabel(g.window)}`, ` · ${windowLabel(g.window)} window`)
            : t(` · fenêtre ${windowLabel(g.window)}, blocs non libérés`, ` · ${windowLabel(g.window)} window, blocks not freed`);
        break;
      }
      case "mla": {
        // A layer sharing an earlier layer's latent stores only its own indexer keys.
        const perTok = (g.kvShared ? 0 : (g.kvLoraRank + g.ropeHeadDim) * kvB) + (g.extraBytesPerToken ?? 0);
        bytes = g.count * perTok * ctx;
        perTokenBytes += g.count * perTok;
        detail = g.kvShared
          ? t("latent d'une couche précédente, non stocké", "earlier layer's latent, not stored")
          : `latent ${g.kvLoraRank}${g.ropeHeadDim ? ` + RoPE ${g.ropeHeadDim}` : " (NoPE)"}`;
        if (g.extraBytesPerToken) detail += t(` + ${g.extraBytesPerToken} o/tok (indexeur)`, ` + ${g.extraBytesPerToken} B/tok (indexer)`);
        break;
      }
      case "linear": {
        bytes = g.count * (g.ssmElements * m.ssmStateBytes + g.convElements * m.convStateBytes);
        constantBytes += bytes;
        detail = `${t("état", "state")} ${(g.ssmElements / 1e6).toFixed(2)} M × ${m.ssmStateBytes} ${B}${g.convElements ? ` + conv ${(g.convElements / 1e3).toFixed(0)} k × ${m.convStateBytes} ${B}` : ""}`;
        break;
      }
      case "compressed": {
        const perEntry = g.headDim * kvB + (g.extraBytesPerEntry ?? 0);
        bytes = g.count * (compressedEntries(g, ctx) * perEntry + Math.min(ctx, g.window) * g.headDim * kvB);
        if (g.compressRatio) perTokenBytes += (g.count * perEntry) / g.compressRatio;
        detail = g.compressRatio
          ? g.compressRatio > 1
            ? t(`KV ${g.headDim} (K = V) pour ${g.compressRatio} tokens`, `KV ${g.headDim} (K = V) per ${g.compressRatio} tokens`)
            : t(`KV ${g.headDim} (K = V) par token`, `KV ${g.headDim} (K = V) per token`)
          : t(`KV ${g.headDim} (K = V)`, `KV ${g.headDim} (K = V)`);
        if (g.extraBytesPerEntry) detail += t(` + ${g.extraBytesPerEntry} o/entrée (indexeur)`, ` + ${g.extraBytesPerEntry} B/entry (indexer)`);
        detail += t(` · fenêtre ${windowLabel(g.window)}`, ` · ${windowLabel(g.window)} window`);
        break;
      }
    }
    const s = mode === "dp-ep" || n === 1 ? { perGpu: 1, replication: 1 } : tpSharding(g, tp, kvB);
    for (let k = 0; k < g.count; k++) perLayer.push({ cost: (bytes / g.count) * s.perGpu, group: gi });
    groups.push({ kind: g.kind, label: groupLabel(g, t), count: g.count, detail, bytes, perGpuBytes: 0, replication: s.replication });
  });
  // Most heavily loaded rank: at most ceil(L / pp) layers, choosing the most expensive (conservative bound,
  // since the exact layer order is unknown).
  perLayer.sort((a, b) => b.cost - a.cost);
  for (const l of perLayer.slice(0, Math.min(layersPerStage, perLayer.length))) groups[l.group].perGpuBytes += l.cost;
  const perRequestBytes = groups.reduce((a, g) => a + g.bytes, 0);
  const perRequestPerGpuBytes = groups.reduce((a, g) => a + g.perGpuBytes, 0);
  const perRequestClusterBytes = mode === "dp-ep" || n === 1 ? perRequestBytes : groups.reduce((a, g) => a + g.bytes * g.replication, 0);
  return { perRequestBytes, perRequestClusterBytes, perRequestPerGpuBytes, perTokenBytes, constantBytes, groups };
}
