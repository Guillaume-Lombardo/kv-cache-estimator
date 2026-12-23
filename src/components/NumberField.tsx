"use client";

import { useId, useState } from "react";
import { usePrefs } from "./Prefs";

type Props = {
  id?: string;
  integer?: boolean;
  max?: number;
  allowZero?: boolean;
} & (
  | { value: number; onCommit: (n: number) => void; placeholder?: never }
  | { value?: number; onCommit: (n: number | undefined) => void; placeholder: string }
);

/** Keep incomplete edits out of estimates, pinned scenarios and shared URLs. */
export function NumberField(props: Props) {
  const { t } = usePrefs();
  const message = useId();
  const [draft, setDraft] = useState<string | null>(null);
  const [invalid, setInvalid] = useState(false);
  const { integer, max, value, placeholder } = props;
  const optional = placeholder !== undefined;
  const hint = props.allowZero ? t("Saisissez zéro ou une valeur positive.", "Enter zero or a positive value.") : integer
    ? max ? t(`Entier de 1 à ${max}.`, `Whole number from 1 to ${max}.`) : t("Entier positif requis.", "Enter a positive integer.")
    : t("Valeur strictement positive requise.", "Enter a positive number.");

  return (
    <>
      <input id={props.id} type="number" inputMode={integer ? "numeric" : "decimal"}
        required={!optional} min={integer ? 1 : 0} max={max} step={integer ? 1 : "any"}
        value={draft ?? value ?? ""} placeholder={placeholder}
        aria-invalid={invalid && draft !== null} aria-describedby={invalid ? message : undefined}
        onInput={(e) => {
          const field = e.currentTarget;
          setDraft(field.value);
          setInvalid(!field.validity.valid || (!props.allowZero && field.valueAsNumber === 0));
        }}
        onBlur={(e) => {
          // A partial number such as "1e" has value "" but still displays text.
          // Reset the native editor even when React sees no change in value.
          if (e.currentTarget.validity.badInput) {
            e.currentTarget.value = String(value ?? "");
            setDraft(null);
            setInvalid(true);
            return;
          }
          if (draft === null) return;
          setDraft(null);
          if (invalid) return;
          if (draft === "" && optional) props.onCommit(undefined);
          else if (e.currentTarget.valueAsNumber !== value) props.onCommit(e.currentTarget.valueAsNumber);
        }}
        onKeyDown={(e) => {
          if (e.key === "Enter") e.currentTarget.blur();
          if (e.key === "Escape") {
            e.currentTarget.value = String(value ?? "");
            setDraft(null);
            setInvalid(false);
          }
        }}
      />
      <span id={message} className="field-error" role="status">
        {invalid && <>{hint} {draft === null && t("Valeur précédente rétablie.", "Previous value restored.")}</>}
      </span>
    </>
  );
}
