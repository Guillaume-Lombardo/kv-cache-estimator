import { deploymentNodes, STRATEGIES, type Strategy } from "@/lib/strategies";
import type { DeploymentSizingRow, SizingObjective } from "@/lib/workload";
import { usePrefs } from "./Prefs";

export function PlanStrategies({ strategy, recommendations, objective, onChange }: {
  strategy: Strategy;
  recommendations: Record<Strategy, DeploymentSizingRow | null>;
  objective: SizingObjective;
  onChange: (strategy: Strategy) => void;
}) {
  const { t, fmt } = usePrefs();
  const labels = { cost: t("Coût", "Cost"), simplicity: t("Simplicité · moins de serveurs", "Simplicity · fewest servers"), headroom: t("Marge", "Headroom") };
  const reasons = {
    cost: t("Coût horaire connu le plus bas, toutes répliques comprises. À égalité, moins de GPU puis absence de PP.",
      "Lowest known hourly cost across all replicas. Ties favor fewer GPUs, then no PP."),
    simplicity: t("Un minimum de serveurs, même si cela impose une instance distribuée. À égalité, priorité aux instances locales, puis sans PP ni EP, puis à moins de GPU et de répliques.",
      "Minimize servers even when this requires a distributed instance. At equal server counts, prefer local instances, then no PP or EP, fewer GPUs and fewer replicas."),
    headroom: t("Marge maximale parmi les plans utilisant le minimum de GPU pour chaque carte. Le coût peut augmenter.",
      "Most headroom among plans using the fewest GPUs for each card. This can cost more."),
  };
  const limits = { capacity: t("capacité", "capacity"), prefill: "prefill", ttft: "TTFT", itl: "ITL" };
  const selected = recommendations[strategy];
  return <>
    <div className="plan-options" role="group" aria-label={t("Stratégie", "Strategy")}>
      {STRATEGIES.map((id) => {
        const r = recommendations[id];
        return <button key={id} type="button" className="btn" aria-pressed={id === strategy} onClick={() => onChange(id)}>
          <strong>{labels[id]}</strong>
          {r ? <>
            <span>{r.gpu.name} · {r.replicas} × {r.gpuCount} GPUs</span>
            <span>{r.cost ? `${fmt.num(r.cost.usdPerHour)} $/h` : t("Prix inconnu", "Price unknown")} · {t("marge", "headroom")} {fmt.num(100 * r.headroom!)} %</span>
          </> : <span>{id === "cost" && recommendations.simplicity ? t("Aucun prix connu", "No known price") : "—"}</span>}
        </button>;
      })}
    </div>
    <div role="status" className="plan-summary">
      <strong>{labels[strategy]}</strong> — {reasons[strategy]}
      {selected && <>
        <br /><strong>{selected.gpu.name} · {selected.gpus} GPUs</strong> · {selected.mode === "dp-ep" ? "DP-attention + EP" : `TP ${selected.tp} × PP ${selected.pp}`}
        {" · "}{deploymentNodes(selected)} {t("nœud(s) au total", "node(s) in total")}
        {" · "}{selected.weightFormat} / KV {selected.kvFormat}
        <br />{labels.headroom} {fmt.num(100 * selected.headroom!)} % ({limits[selected.limitingFactor!]})
        {" · "}{selected.cost ? `${fmt.num(selected.unitPriceUsdPerHour!)} $/GPU/h × ${selected.gpus} = ${fmt.num(selected.cost.usdPerHour)} $/h` : t("Prix inconnu", "Price unknown")}
        {selected.priceSource === "override" && t(" (saisie)", " (override)")}
        {selected.priceSource === "catalogue" && ` (catalogue${selected.gpu.priceNote ? " · " + selected.gpu.priceNote : ""})`}
        {selected.note && <><br />{selected.note}</>}
      </>}
      {!selected && recommendations.simplicity && <><br />{t("Aucun prix disponible. Saisissez un prix ou choisissez une autre stratégie.", "No prices available. Enter a price or choose another strategy.")}</>}
    </div>
    <p className="hint">{objective === "sessions"
      ? t("La marge indique la part de sessions encore disponibles au contexte courant.", "Headroom is the share of unused sessions at this context.")
      : t("La marge est la plus petite réserve relative entre capacité, prefill, TTFT et ITL. Elle ne prédit pas une hausse de trafic.", "Headroom is the smallest relative slack across capacity, prefill, TTFT and ITL. It does not predict extra traffic.")}
      {" "}{t("Les prix du catalogue sont indicatifs et couvrent uniquement les GPU.", "Catalogue rates are indicative and cover GPUs only.")}
      {" "}{t("Chaque stratégie choisit une forme par carte. Le tri déplace les lignes sans modifier les choix.", "Each strategy picks one shape per card. Sorting only reorders rows.")}
    </p>
  </>;
}
