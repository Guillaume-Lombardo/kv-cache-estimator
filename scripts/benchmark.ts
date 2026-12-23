import { readFile } from "node:fs/promises";
import { z } from "zod";
import { benchmark } from "../src/lib/benchmark";
import { localize } from "../src/lib/i18n";
import { configPath, parseConfigFile } from "../src/lib/load-config";

async function main() {
  const files = process.argv.slice(2);
  if (files.length !== 1) throw new Error("Usage: pnpm run benchmark <corpus.json>");
  const config = await parseConfigFile(configPath());
  if (!config.ok) throw new Error(config.error);
  const rows = JSON.parse(await readFile(files[0], "utf8"));
  console.log(JSON.stringify(benchmark(localize(config.config, "en"), rows), null, 2));
}

main().catch((error) => {
  console.error(error instanceof z.ZodError ? z.prettifyError(error) : error.message);
  process.exitCode = 2;
});
