"use client";

import { useMemo, useState } from "react";
import { flushSync } from "react-dom";
import { contextLabel, hardwareCompatible, vendorLabel, type EstimateInput, type ParallelMode } from "@/lib/calc";
import type { AppConfig } from "@/lib/config-schema";
import { GPU_GROUPS } from "@/lib/gpu-groups";
import { DEFAULT_TARGET_SESSIONS, sizingGroup, type Scenario } from "@/lib/scenario";
import { sizeScenario, sortSizingRows, type SizingObjective, type SizingSort } from "@/lib/workload";
import { usePrefs } from "./Prefs";
import { PlanStrategies } from "./PlanStrategies";
import { NumberField } from "./NumberField";
import { WorkloadFields, WorkloadPanel } from "./WorkloadPanel";

export interface SizingChoice {
  gpuId: string;
  gpuCount: number;
  mode: ParallelMode;
  tp: number;
  wf: string;
  kf: string;
}

type SizingProps = {
  input: EstimateInput;
  scenario: Scenario;
  onUpdate: (patch: Partial<Scenario>) => void;
};

export function SizingFields({ input, scenario, onUpdate }: SizingProps) {
  const { t } = usePrefs();
  const { sizingObjective: objective = "load", targetSessions: target = DEFAULT_TARGET_SESSIONS } = scenario;
  return (
    <div className="sizing-fields">
      <div className="inline-form">
        <label htmlFor="sizing-objective">{t("Objectif", "Objective")}</label>
        <select id="sizing-objective" value={objective} onChange={(e) => onUpdate({ sizingObjective: e.target.value as SizingObjective })}>
          <option value="load">{t("Charge et latence", "Load and latency")}</option>
          <option value="sessions">{t("Sessions simultanées", "Concurrent sessions")}</option>
        </select>
      </div>
      {objective === "sessions" && <>
        <label className="inline-form" htmlFor="target">
          {t("Sessions simultanées", "Concurrent sessions")}
          <NumberField id="target" integer max={100000} value={target} onCommit={(targetSessions: number) => onUpdate({ targetSessions })} />
          <span>{t("au contexte courant", "at current context")} <strong>{contextLabel(input.contextTokens)}</strong></span>
        </label>
        <p className="hint">{t("Chaque réplique sert des sessions au contexte maximal, dans les limites du KV et du moteur. TTFT : prefill d'un contexte entier ; ITL et coût par token : décodage à la concurrence demandée, sans SLO ni trafic imposés.", "Each replica serves full-context sessions up to its KV and scheduler limits. TTFT: prefill of a full context; ITL and token cost: decoding at the requested concurrency, without SLOs or an imposed arrival rate.")}</p>
      </>}
      <div className="workload-form">
        {objective === "load" && <WorkloadFields workload={scenario.workload} onChange={(workload) => onUpdate({ workload })} />}
        <label>
          {t("Prix par GPU", "Price per GPU")}
          <NumberField value={scenario.priceUsd}
            placeholder={input.gpu.priceUsdPerHour ? String(input.gpu.priceUsdPerHour) : "—"}
            onCommit={(priceUsd: number | undefined) => onUpdate({ priceUsd })} />
          <span className="muted">{t(`USD/h (${input.gpu.name})`, `USD/h (${input.gpu.name})`)}</span>
        </label>
      </div>
      <p className="hint">{t("Entrée ou Tab pour valider, Échap pour annuler.", "Enter or Tab to apply, Escape to cancel.")}</p>
    </div>
  );
}

export function SizingPanel({ config, input, scenario, onUpdate, onApply, loadFirst }: SizingProps & {
  config: AppConfig;
  onApply: (c: SizingChoice) => void;
  loadFirst: boolean;
}) {
  const { lang, t, fmt } = usePrefs();
  const [sort, setSort] = useState<SizingSort>("cost");
  const { workload, priceUsd } = scenario;
  const { objective, group, strategy, recommendations, rows: plans, incompatible } = useMemo(
    () => sizeScenario(config, input, scenario), [config, input, scenario],
  );

  const rows = sort === "cost" ? plans : sortSizingRows(plans, sort);
  const analysis = objective === "load" && <WorkloadPanel config={config} input={input} workload={workload} priceUsd={priceUsd} />;
  const tooLong = objective === "load" && workload.inputTokens + workload.outputTokens > input.contextTokens;
  // Cards of a covered vendor that the engine still refuses (V100 with TensorRT-LLM), for this model or for all.
  const excluded = incompatible.filter((g) => input.engine.vendors.includes(g.vendor)).map((g) => g.name).join(", ");
  const byModel = incompatible.some((g) => hardwareCompatible(input.engine, g));
  return (
    <div className="unified-sizing">
      {!loadFirst && <SizingFields input={input} scenario={scenario} onUpdate={onUpdate} />}
      {!loadFirst && analysis}
      <h3>{t("Cartes pour cet objectif", "Cards for this objective")}</h3>
      <div className="filter-row">
        {(["all", ...GPU_GROUPS.map((g) => g.id)] as const).map((id) => (
          <button key={id} type="button" aria-pressed={group === id} className={`btn${group === id ? " primary" : ""}`}
            disabled={sizingGroup(config, input.engine, id) !== id}
            title={sizingGroup(config, input.engine, id) !== id ? t(`Aucune carte prise en charge par ${input.engine.name}`, `No card supported by ${input.engine.name}`) : undefined}
            onClick={() => onUpdate({ group: id })}>
            {id === "all" ? t("Toutes", "All") : GPU_GROUPS.find((g) => g.id === id)![lang]}
          </button>
        ))}
        <label className="sizing-sort">{t("Trier par", "Sort by")} <select aria-label={t("Trier par", "Sort by")} value={sort} onChange={(e) => setSort(e.target.value as SizingSort)}>
          <option value="cost">{t("Coût", "Cost")}</option><option value="gpus">GPUs</option>
        </select></label>
      </div>
      {incompatible.length > 0 && <p className="hint">{t(
        `${incompatible.length} carte${incompatible.length > 1 ? "s" : ""} non prise${incompatible.length > 1 ? "s" : ""} en charge par ${input.engine.name}${byModel ? ` avec ${input.model.name}` : ""} (matériel couvert : ${input.engine.vendors.map(vendorLabel).join(", ")}${excluded && ` sauf ${excluded}`}).`,
        `${incompatible.length} card${incompatible.length > 1 ? "s" : ""} not supported by ${input.engine.name}${byModel ? ` with ${input.model.name}` : ""} (hardware covered: ${input.engine.vendors.map(vendorLabel).join(", ")}${excluded && ` except ${excluded}`}).`,
      )}</p>}
      <PlanStrategies strategy={strategy} recommendations={recommendations} objective={objective} onChange={(strategy) => onUpdate({ strategy })} />
      {!recommendations.simplicity && <p role="status" className="error-box">
        {!rows.length ? t("Aucune carte dans ce groupe. Choisissez Toutes.", "No cards in this group. Select All.")
          : tooLong ? t("Prompt et sortie dépassent le contexte. Augmentez la fenêtre ou réduisez la requête.", "Prompt and output exceed the context. Increase the window or shorten the request.")
          : t("Aucun plan compatible. Vérifiez le contexte, les objectifs et le filtre de cartes.", "No matching plan. Check the context, targets and card filter.")}
      </p>}
      <div className="table-wrap" role="region" tabIndex={0} aria-label={t("Plans de déploiement", "Deployment plans")}>
        <table className="table compact clickable sizing-table">
          <thead><tr>
            <th>{t("Carte", "Card")}</th><th className="num">{t("GPUs au total", "Total GPUs")}</th><th>{t("Instance", "Instance")}</th>
            <th className="num">{objective === "sessions" ? "Sessions" : t("Requêtes simultanées", "Concurrent requests")}</th>
            <th className="num">TTFT</th><th className="num">ITL</th><th className="num">$/h</th><th className="num">{t("$/M tokens sortie", "$/M output tokens")}</th><th className="num">{t("Marge", "Headroom")}</th><th>{t("Remarque", "Note")}</th>
          </tr></thead>
          <tbody>{rows.map((r) => {
            const apply = () => r.gpuCount !== null && onApply({ gpuId: r.gpu.id, gpuCount: r.gpuCount, mode: r.mode, tp: r.tp, wf: r.weightFormat, kf: r.kvFormat });
            return <tr key={r.gpu.id} className={r.gpuCount === null ? "row-disabled" : r.gpu.id === input.gpu.id ? "row-current" : ""}
              // Blurring a draft can reorder the rows between mousedown and mouseup.
              // Wait for a real click, then commit before this keyed row handles it.
              onMouseDown={(e) => {
                if (e.button === 0 && document.activeElement instanceof HTMLInputElement) e.preventDefault();
              }}
              onClickCapture={(e) => {
                const field = document.activeElement;
                if (field instanceof HTMLInputElement) {
                  if (r.gpuCount === null) e.stopPropagation();
                  flushSync(() => field.blur());
                }
              }}
              onClick={apply}>
              <td>{r.gpuCount === null ? r.gpu.name : <button type="button" className="link sizing-apply" aria-label={t(`Appliquer une instance · ${r.gpu.name}`, `Apply one instance · ${r.gpu.name}`)}>{r.gpu.name}</button>}{r === recommendations[strategy] && <strong> · {t("Choix", "Pick")}</strong>}</td>
              <td className="num">{r.gpus ?? "—"}</td>
              <td>{r.gpuCount === null ? "—" : <>{r.replicas} × {r.gpuCount} GPUs<br /><span className="muted">{r.mode === "dp-ep" ? "DP-attention + EP" : `TP ${r.tp} × PP ${r.pp}`}</span></>}</td>
              <td className="num">{r.gpuCount === null ? "—" : `${fmt.int(Math.ceil(r.concurrency))} / ${fmt.int(r.capacity)}`}</td>
              <td className="num">{r.ttftSeconds === null ? "—" : fmt.duration(r.ttftSeconds)}</td>
              <td className="num">{r.itlMs === null ? "—" : `${fmt.num(r.itlMs)} ms`}</td>
              <td className="num">{r.cost ? fmt.num(r.cost.usdPerHour) : "—"}</td>
              <td className="num">{r.cost ? fmt.num(r.cost.usdPerMillionOutput) : "—"}</td>
              <td className="num">{r.headroom === null ? "—" : `${fmt.num(100 * r.headroom)} %`}</td>
              <td className="muted">{[r.note, r.priceSource === "override" ? t("Prix saisi", "Price override") : r.priceSource === "catalogue" && r.gpu.priceNote].filter(Boolean).join(" · ")}</td>
            </tr>;
          })}</tbody>
        </table>
      </div>
      <p className="hint">{t("Capacité : nécessaire / disponible sur toutes les répliques. Prix indicatifs ; prix absents en fin de tri par coût. À GPUs et coût égaux, préférence au TP sans PP. Cliquez une carte pour appliquer la forme d'une instance ; les répliques restent un plan de déploiement.", "Capacity: required / available across replicas. Indicative prices; missing prices follow known prices in cost order. At equal GPU count and cost, TP without PP is preferred. Click a card to apply one instance shape; replicas remain a deployment plan.")}</p>
      {loadFirst && analysis}
    </div>
  );
}
