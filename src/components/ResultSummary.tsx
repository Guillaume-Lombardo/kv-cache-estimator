"use client";

import { useEffect, useState } from "react";
import type { Estimate } from "@/lib/calc";
import { usePrefs } from "./Prefs";

/** Observe presentation only; scenario state remains in the estimator. */
export function ResultSummary({ fits, blocking, capacity, tokPerSec, pricePerGpu, gpuCount, onShowPlans, loadFirst }: {
  fits: boolean;
  blocking: boolean;
  capacity: Pick<Estimate, "activeSessions" | "schedulerLimit" | "sessions">;
  tokPerSec: number;
  pricePerGpu?: number;
  gpuCount: number;
  onShowPlans: () => void;
  loadFirst: boolean;
}) {
  const { t, fmt } = usePrefs();
  const [pastIndicators, setPastIndicators] = useState(false);
  useEffect(() => {
    const target = document.getElementById("results-kpis");
    if (!target || loadFirst) return;
    const observer = new IntersectionObserver(([entry]) => {
      setPastIndicators(!entry.isIntersecting && entry.boundingClientRect.bottom <= 12);
    }, { rootMargin: "-12px 0px 0px 0px" });
    observer.observe(target);
    return () => observer.disconnect();
  }, [loadFirst]);

  if (loadFirst) return (
    <div className="result-summary-anchor" data-visible="false">
      <button type="button" className="result-summary" onClick={onShowPlans}>
        <strong>{t("Voir les plans de déploiement", "View deployment plans")} ↓</strong>
      </button>
    </div>
  );

  const goToResults = () => {
    const target = document.getElementById("results-kpis");
    target?.scrollIntoView({ block: "start" });
    target?.focus({ preventScroll: true });
  };
  return (
    <div className="result-summary-anchor" data-visible={pastIndicators}>
      <button type="button" className="result-summary" onClick={goToResults}
        title={t("Voir les résultats détaillés", "See detailed results")}>
        <span className={blocking || !fits ? "lim-un" : "summary-good"}>
          {blocking ? t("✕ Invalide", "✕ Invalid") : fits ? t("✓ Ça tient", "✓ Fits") : t("✕ Ne tient pas", "✕ Does not fit")}
        </span>
        <span>
          <strong>{fmt.int(capacity.activeSessions)}</strong> {t("actives", "active")}{blocking && "*"}
          <small>{fmt.int(capacity.sessions)} KV · {t("plafond", "limit")} {fmt.int(capacity.schedulerLimit)}</small>
        </span>
        <span><strong>{fmt.rate(tokPerSec)}</strong><small>{t("1 session · estimé", "1 session · estimated")}{blocking && "*"}</small></span>
        <span><strong>{pricePerGpu === undefined ? "—" : fmt.num(pricePerGpu * gpuCount)} $/h</strong><small>{t("configuration", "configuration")}</small></span>
        {blocking && <small className="summary-warning">{t("* Théorique · configuration invalide", "* Theoretical · invalid configuration")}</small>}
      </button>
    </div>
  );
}
