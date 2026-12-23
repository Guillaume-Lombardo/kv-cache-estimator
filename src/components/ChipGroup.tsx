"use client";

import { useState, type ReactNode } from "react";
import type { SupportLevel } from "@/lib/config-schema";
import { usePrefs } from "./Prefs";

export interface ChipOption {
  id: string;
  label: ReactNode;
  sub?: ReactNode;
  /** unsupported: disabled and greyed out; limited: warning badge. */
  level?: SupportLevel;
  /** Specific nonblocking warning (e.g. invalid TP). */
  warn?: boolean;
  title?: string;
  star?: boolean;
}

export function ChipGroup({
  options,
  value,
  onChange,
  label,
  className = "",
}: {
  options: ChipOption[];
  value: string;
  onChange: (id: string) => void;
  label: string;
  className?: string;
}) {
  const { t } = usePrefs();
  // Moving past an incompatible card or engine must not apply its format fallbacks.
  const [focused, setFocused] = useState<string | null>(null);
  const enabled = options.filter((o) => o.level !== "unsupported");
  const tabStop = enabled.find((o) => o.id === focused) ?? enabled.find((o) => o.id === value) ?? enabled[0];
  return (
    <div className={`chips ${className}`} role="radiogroup" aria-label={label}>
      {options.map((o) => {
        const disabled = o.level === "unsupported";
        const checked = o.id === value;
        const cls = [
          "chip",
          checked && "checked",
          disabled && "disabled",
          o.level === "limited" && "limited",
          o.level === "unverified" && "unverified",
          o.warn && "warn",
        ]
          .filter(Boolean)
          .join(" ");
        return (
          <button
            key={o.id}
            type="button"
            role="radio"
            aria-checked={checked}
            disabled={disabled}
            tabIndex={o === tabStop ? 0 : -1}
            onFocus={() => setFocused(o.id)}
            onBlur={() => setFocused(null)}
            onKeyDown={(e) => {
              const delta = { ArrowRight: 1, ArrowDown: 1, ArrowLeft: -1, ArrowUp: -1 }[e.key];
              if (!delta) return;
              e.preventDefault();
              const index = (enabled.indexOf(o) + delta + enabled.length) % enabled.length;
              e.currentTarget.parentElement?.querySelectorAll<HTMLButtonElement>("button:enabled")[index]?.focus();
            }}
            className={cls}
            title={o.title}
            onClick={() => !disabled && onChange(o.id)}
          >
            <span className="chip-label">
              {o.star && (
                <span className="chip-star" aria-label={t("format natif", "native format")}>
                  ★
                </span>
              )}
              {o.label}
              {o.level === "limited" && <span className="chip-badge">⚠</span>}
              {(o.warn && o.level !== "limited") && <span className="chip-badge">⚠</span>}
              {o.level === "unverified" && <span className="chip-badge">?</span>}
              {disabled && <span className="chip-badge">✕</span>}
            </span>
            {o.sub && <span className="chip-sub">{o.sub}</span>}
          </button>
        );
      })}
    </div>
  );
}
