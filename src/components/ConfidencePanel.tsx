import { supportLevelLabel } from "@/lib/calc";
import type { Confidence } from "@/lib/confidence";
import { usePrefs } from "./Prefs";

export function ConfidencePanel({ data }: { data: Confidence }) {
  const { t, fmt, lang } = usePrefs();
  const { status, reasons, sensitivity, provenance, assumptions, evidence } = data;
  const { engine, model, overrides } = provenance;
  const { performance, capacityBound } = assumptions;
  const levels = { high: t("élevée", "high"), medium: t("moyenne", "medium"), low: t("faible", "low") };
  const labels = {
    memoryGiB: "VRAM", overheadGiB: "runtime", batchedTokens: t("tokens par étape", "tokens per step"),
    reservePct: t("réserve", "reserve"), offloadGiB: "offload", priceUsdPerHour: t("tarif", "price"),
  };
  const changed = (Object.keys(labels) as (keyof typeof labels)[]).flatMap((key) => {
    const value = overrides[key];
    if (value === null) return [];
    const unit = key === "batchedTokens" ? "" : key === "reservePct" ? "%" : key === "priceUsdPerHour" ? "$/h" : fmt.gib;
    return [`${labels[key]} ${fmt.num(value)} ${unit}`.trim()];
  });
  const countSources = {
    option: t("saisie utilisateur", "user input"), estimate: t("estimation", "estimate"),
    "repo-name": t("nom du dépôt", "repository name"), safetensors: t("métadonnées safetensors", "safetensors metadata"),
  };
  const bound = { compute: t("calcul", "compute"), memory: t("mémoire", "memory"), communication: t("communications", "communication") };
  const runtime = sensitivity?.memory;
  const overlap = runtime?.simultaneousPeaks;
  const speed = sensitivity?.performance;
  const peak = speed?.peakComputeAndBandwidth;
  const gib = (n: number) => `${fmt.num(n)} ${fmt.gib}`;
  const pair = (a: string, b: string) => a === b ? a : `${a} → ${b}`;
  return (
    <details className="panel confidence">
      <summary>
        {t("Fourchettes et confiance", "Ranges and confidence")} · {status === "invalid" ? t("instance invalide", "invalid instance")
          : status === "conditional" ? t("hypothèses à vérifier", "check assumptions") : t("estimation théorique", "theoretical estimate")}
      </summary>
      <p><strong>{data.gpuCount} × {provenance.gpu.id} · {fmt.int(data.contextTokens)} tokens. </strong>{t("Instance de référence au contexte plein, hors plans de déploiement. Aucune calibration. Les résultats réels peuvent sortir de ces fourchettes.",
        "Reference instance at full context, excluding deployment plans. No calibration. Actual results may fall outside these ranges.")}</p>
      {reasons.length > 0 && <ul>{reasons.map((r) => <li key={r}>{r}</li>)}</ul>}
      {!sensitivity && <p>{t("Corrigez les erreurs pour obtenir des fourchettes.", "Resolve errors to see ranges.")}</p>}
      {runtime && <>
        <h3>{t("Mémoire par GPU", "Memory per GPU")} · {t("limite", "limit")} {capacityBound === "kv" ? "KV" :
          capacityBound === "scheduler" ? t("ordonnanceur", "scheduler") : t("KV et ordonnanceur", "KV and scheduler")}</h3>
        {overlap ? <>
          <p>{t("Pics des activations et des logits séparés → simultanés. Seule leur contribution passe du maximum à la somme.",
            "Separate → simultaneous activation and logit peaks. Only their contribution changes from maximum to sum.")}</p>
          <dl>
            <dt>{t("Activations et runtime", "Activations and runtime")}</dt><dd>{pair(gib(runtime.configured.overheadGiBPerGpu), gib(overlap.overheadGiBPerGpu))}</dd>
            <dt>{t("Budget KV", "KV budget")}</dt><dd>{pair(gib(runtime.configured.kvBudgetGiBPerGpu), gib(overlap.kvBudgetGiBPerGpu))}</dd>
            <dt>{t("Sessions actives par instance", "Active sessions per instance")}</dt>
            <dd>{pair(fmt.int(runtime.configured.activeSessions!), overlap.activeSessions === null ? "—" : fmt.int(overlap.activeSessions))}</dd>
          </dl>
          {!overlap.fitsOneRequest && <strong>{overlap.fitsReserve ? t("Pics simultanés impossibles avec une requête.", "One request does not fit with simultaneous peaks.")
            : t("Les pics simultanés dépassent la réserve.", "Simultaneous peaks exceed the reserve.")}</strong>}
        </> : <p>{t("Runtime saisi, aucun pic alternatif calculé.", "Runtime entered manually, no alternate peak calculated.")}</p>}
      </>}
      {speed && peak && <>
        <h3>{t("Débit et prefill", "Throughput and prefill")}</h3>
        <p>{t(`Rendements du catalogue (mémoire × ${fmt.num(performance.memoryEfficiency)}, calcul × ${fmt.num(performance.computeEfficiency)}) → plafond théorique à 100 %, communications inchangées.`,
          `Catalogue efficiencies (memory × ${fmt.num(performance.memoryEfficiency)}, compute × ${fmt.num(performance.computeEfficiency)}) → theoretical peak at 100%, unchanged communication.`)}</p>
        <dl>
          <dt>1 session · {bound[speed.configured.singleBound]}</dt><dd>{pair(fmt.rate(speed.configured.decodeTokPerSecSingle), fmt.rate(peak.decodeTokPerSecSingle))}</dd>
          {speed.fullLoadBatch > 1 && speed.configured.decodeTokPerSecFullLoad !== null && peak.decodeTokPerSecFullLoad !== null && <>
            <dt>{fmt.int(speed.fullLoadBatch)} sessions · {bound[speed.configured.fullLoadBound!]}</dt>
            <dd>{pair(fmt.rate(speed.configured.decodeTokPerSecFullLoad), fmt.rate(peak.decodeTokPerSecFullLoad))}</dd>
          </>}
          <dt>{t("Prefill seul", "Idle prefill")}</dt><dd>{pair(fmt.duration(speed.configured.prefillSeconds), fmt.duration(peak.prefillSeconds))}</dd>
        </dl>
      </>}
      <h3>{t("Provenance et confiance des entrées", "Input sources and confidence")}</h3>
      <ul>
        <li>{model.origin === "local-import" ? t("Import local", "Local import") : "Catalogue"} · architecture · {levels[model.architectureConfidence]}
          {" · "}{model.source ?? t("source inconnue", "unknown source")}{model.revision && ` @${model.revision}`}</li>
        {model.importProvenance && <li>Import · {fmt.params(model.paramsB)} ({countSources[model.importProvenance.params]})
          {model.activeParamsB && model.importProvenance.activeParams && ` · ${fmt.params(model.activeParamsB)} ${t("actifs", "active")} (${countSources[model.importProvenance.activeParams]})`}</li>}
        {model.checkpoint && <li>Checkpoint · {model.checkpoint}</li>}
        <li>{t("Catalogue GPU et moteur", "GPU and engine catalogue")} · {provenance.gpu.id} · {engine.id} {engine.version} · {t("confiance du profil moteur", "engine profile confidence")} {levels[engine.confidence]}</li>
        <li>{t("Poids en mémoire", "Resident weights")} {assumptions.residentWeights} · GPU {supportLevelLabel(assumptions.gpuResidentSupport, lang)}
          {" · "}{t("chargement moteur", "engine loading")} {assumptions.weightFile} {supportLevelLabel(assumptions.engineFileSupport, lang)} · KV {assumptions.kvFormat} {supportLevelLabel(assumptions.kvSupport, lang)}</li>
        <li>{t("Calcul supposé", "Assumed compute")} · projections {assumptions.weightCompute}
          {assumptions.expertCompute && ` · experts ${assumptions.expertCompute}`}</li>
        <li>{t("Surcharges utilisateur", "User overrides")} · {changed.join(" · ") || t("aucune", "none")}</li>
      </ul>
      <h3>{t("Observations de référence", "Separate observations")}</h3>
      <p>{t("Deux démarrages vLLM sur H100 avec Llama 3.1 8B ont échoué. Les budgets KV relevés avant la capture des graphes ne valident pas la capacité. Aucun débit ni latence mesurés.",
        "Two vLLM startups on H100 with Llama 3.1 8B failed after profiling KV budgets before graph capture. Capacity remains unproven. No throughput or latency measurements.")}</p>
      {evidence.failedStartupsBeforeGraphs.map(({ id, observation, scenario }) =>
        <a key={id} href={observation.source} target="_blank" rel="noreferrer">vLLM {observation.engineVersion} · KV {scenario.kv} · {gib(observation.value)}</a>)}
    </details>
  );
}
