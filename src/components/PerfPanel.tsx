"use client";

import { useMemo } from "react";
import { contextLabel, type Estimate, type EstimateInput } from "@/lib/calc";
import type { PerformanceSettings } from "@/lib/config-schema";
import { estimatePerf, type DecodePoint } from "@/lib/perf";
import { usePrefs } from "./Prefs";

export function PerfPanel({ input, est, perf }: { input: EstimateInput; est: Estimate; perf: PerformanceSettings }) {
  const { t, fmt } = usePrefs();
  const p = useMemo(() => estimatePerf(input, est, perf), [input, est, perf]);
  const boundLabel = (b: DecodePoint["bound"]) => b === "communication" ? t("communications", "communication")
    : b === "memory" ? t("mémoire", "memory") : t("calcul", "compute");
  // Throughput/concurrency curve: powers of 4 up to the maximum session count.
  const batches = useMemo(() => {
    const out: number[] = [];
    for (let b = 1; b < est.activeSessions; b *= 4) out.push(b);
    if (est.activeSessions >= 1) out.push(est.activeSessions);
    return out;
  }, [est.activeSessions]);
  const rows = useMemo(() => batches.map((b) => p.at(b)), [batches, p]);

  return (
    <div>
      <h3>{t("Débit de décodage estimé", "Estimated decoding throughput")}</h3>
      <div className="perf-grid">
        <div className="perf-card">
          <span className="perf-label">{t("1 session seule", "1 session alone")}</span>
          <strong>{fmt.rate(p.single.tokPerSecPerSession)}</strong>
          <span className="muted">
            {fmt.num(p.single.stepMs)} ms/token ·{" "}
            {boundLabel(p.single.bound)}
          </span>
        </div>
        <div className="perf-card">
          <span className="perf-label">
            {t("Pleine charge", "Full load")} ({fmt.int(est.activeSessions)} {t("sessions actives", "active sessions")})
          </span>
          <strong>{p.full ? fmt.rate(p.full.tokPerSecTotal) : "—"}</strong>
          <span className="muted">
            {p.full
              ? `${fmt.rate(p.full.tokPerSecPerSession)} ${t("par session", "per session")} · ${
                  boundLabel(p.full.bound)
                }`
              : t("aucune session", "no session")}
          </span>
        </div>
        <div className="perf-card">
          <span className="perf-label">{t(`Prefill de ${contextLabel(input.contextTokens)} tokens`, `Prefill of ${contextLabel(input.contextTokens)} tokens`)}</span>
          <strong>{fmt.duration(p.prefillSeconds)}</strong>
          <span className="muted">
            {t(`1 requête · attention ${p.attentionLabel} sur ${p.attentionGpus} GPU · poids ${p.weightLabel}`,
              `1 request · ${p.attentionLabel} attention on ${p.attentionGpus} GPU${p.attentionGpus > 1 ? "s" : ""} · ${p.weightLabel} weights`)}
            {est.pp > 1 && t(" par étage PP", " per PP stage")}
            {p.prefill.experts > 0 && ` · experts ${p.computeLabel}`}
          </span>
        </div>
      </div>
      <p className="hint">
        {t("Prefill seul", "Idle prefill")} · attention {fmt.duration(p.prefill.attention)}
        {" · "}{t("poids et experts", "weights and experts")} {fmt.duration(p.prefill.weights + p.prefill.experts)}
        {" · "}{t("communications", "communication")} {fmt.duration(p.prefill.communication)}
        {p.assumptions.sparseTopK.length > 0 && ` · top-k ${p.assumptions.sparseTopK.map(fmt.int).join(" / ")}`}
        {p.assumptions.fallbackMlaDimensions && t(" · Dimensions MLA absentes estimées à 128.", " · Missing MLA dimensions assumed to be 128.")}
        {p.assumptions.uncappedIndex && t(" · Budget de sélection inconnu, attention dense.", " · Unknown selection budget, dense attention assumed.")}
        {p.assumptions.unknownRouting && t(" · Routage des experts approximatif.", " · Approximate expert routing.")}
      </p>
      {rows.length > 1 && (
        <div className="table-wrap">
          <p className="hint">
            {t(
              "Compromis débit par GPU / vitesse par utilisateur selon la concurrence (front de Pareto de cette configuration).",
              "Trade-off between throughput per GPU and speed per user by concurrency (Pareto front of this configuration).",
            )}
          </p>
          <table className="table compact">
            <thead>
              <tr>
                <th className="num">{t("Sessions actives", "Active sessions")}</th>
                <th className="num">{t("tok/s par session", "tok/s per session")}</th>
                <th className="num">{t("tok/s agrégés", "Aggregate tok/s")}</th>
                <th className="num">{t("tok/s par GPU", "tok/s per GPU")}</th>
                <th>{t("Limite", "Bound")}</th>
              </tr>
            </thead>
            <tbody>
              {rows.map((r) => (
                <tr key={r.batch}>
                  <td className="num">{fmt.int(r.batch)}</td>
                  <td className="num">{fmt.rate(r.tokPerSecPerSession)}</td>
                  <td className="num">{fmt.rate(r.tokPerSecTotal)}</td>
                  <td className="num">{fmt.rate(r.tokPerSecTotal / input.gpuCount)}</td>
                  <td className="muted">{boundLabel(r.bound)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
      <p className="hint">
        {t(
          `Contexte plein, sans prefill concurrent. Bande passante mémoire × ${perf.memoryEfficiency}, calcul × ${perf.computeEfficiency}. Les communications incluent la latence et le transfert des activations. Réglages dans `,
          `Full context, no concurrent prefill. Memory bandwidth × ${perf.memoryEfficiency}, compute × ${perf.computeEfficiency}. Communication includes latency and activation transfers. Settings in `,
        )}
        <code>performance</code>
        {t(" du YAML.", " in the YAML.")}
      </p>

      {est.offload.totalBytes > 0 && (
        <>
          <h3>{t("Offload du KV vers la mémoire CPU", "KV offload to CPU memory")}</h3>
          <p>
            {fmt.bytes(est.offload.totalBytes)} {t("côté CPU : ", "on the CPU side: ")}
            <strong>
              {fmt.int(est.offload.parkedSessions)} sessions
            </strong>{" "}
            {t(
              `en réserve en plus des ${fmt.int(est.sessions)} résidentes en KV sur GPU. Rechargement d'une session : ≈ ${fmt.duration(est.offload.reloadMs / 1000)} via ${input.gpu.hostLinkLabel}.`,
              `parked in addition to the ${fmt.int(est.sessions)} KV-resident sessions on GPU. Reloading one session: ≈ ${fmt.duration(est.offload.reloadMs / 1000)} over ${input.gpu.hostLinkLabel}.`,
            )}
          </p>
        </>
      )}
    </div>
  );
}
