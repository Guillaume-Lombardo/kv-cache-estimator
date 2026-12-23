import { z } from "zod";
import { text } from "./common";

export const weightFormatSchema = z.strictObject({
  id: z.string(),
  label: z.string(),
  /** Effective bits per parameter, including quantization scales. */
  bitsPerParam: z.number().positive(),
  /** Compute throughput used for performance estimates. */
  compute: z.enum(["bf16", "fp8", "fp4"]),
  description: text.optional(),
});

export const kvFormatSchema = z.strictObject({
  id: z.string(),
  label: z.string(),
  /** Effective bytes per stored element, including scales. */
  bytesPerElement: z.number().positive(),
  description: text.optional(),
});
