import { z } from "zod";
import type { Localized } from "../i18n";

/** Free text shown in the UI: one string for every language, or one per language. */
export const text = z.union([z.string(), z.strictObject({ fr: z.string(), en: z.string() })]);

/** GPU vendors. Apple covers the unified memory of Apple Silicon, used through Metal. */
export const VENDORS = ["nvidia", "amd", "apple"] as const;
export type Vendor = (typeof VENDORS)[number];

/**
 * Support level for a format on a GPU or in an inference engine.
 * unverified: no source confirms or rules out support (selectable, with a warning).
 */
export const SUPPORT_LEVELS = ["native", "limited", "unverified", "unsupported"] as const;
export type SupportLevel = (typeof SUPPORT_LEVELS)[number];

export const supportSchema = z
  .union([
    z.enum(SUPPORT_LEVELS),
    z.strictObject({
      level: z.enum(SUPPORT_LEVELS),
      note: text.optional(),
      /** GPU memory format when the engine converts the file format (e.g. FP8 dequantized to BF16). */
      memoryFormat: z.string().optional(),
    }),
  ])
  .transform((v): { level: SupportLevel; note?: z.output<typeof text>; memoryFormat?: string } => (typeof v === "string" ? { level: v } : v));
export type Support = Localized<z.output<typeof supportSchema>>;
