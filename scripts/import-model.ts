// Convert a Hugging Face config.json (or Mistral params.json) into a YAML entry for config/estimator.yaml.
//
// Usage:
//   pnpm run import-model path/config.json [--params 235] [--active 22] [--id my-model]
//                           [--name "My model"] [--family "Qwen (Alibaba)"] [--source org/repo] [--append]
//   pnpm run import-model --hf org/repo [--revision sha] [options…]   (downloads config.json and the parameter count;
//                           HF_TOKEN opens gated repositories)
//
// --append validates the original and updated catalogues before replacing the file.
import { readFile } from "node:fs/promises";
import { fetchHfModel } from "../src/lib/hf-fetch";
import { convertHfConfig, modelToYaml, type ImportOptions } from "../src/lib/hf-import";
import { appendModel } from "./append-model";
import { configPath } from "../src/lib/load-config";

const args = process.argv.slice(2);
const file = args.find((a) => !a.startsWith("--") && !isValue(a));
function isValue(a: string) {
  const i = args.indexOf(a);
  return i > 0 && args[i - 1].startsWith("--") && !["--append"].includes(args[i - 1]);
}
const opt = (k: string) => {
  const i = args.indexOf(`--${k}`);
  return i >= 0 ? args[i + 1] : undefined;
};

async function main() {
  const hf = opt("hf");
  if (!file && !hf) {
    console.error("Usage : pnpm run import-model chemin/config.json | --hf org/nom [--params N] [--active N] [--id …] [--append]");
    process.exit(2);
  }
  const json = hf
    ? await fetchHfModel(hf, { revision: opt("revision"), token: process.env.HF_TOKEN || undefined })
    : JSON.parse(await readFile(file!, "utf8"));
  const options: ImportOptions = {
    id: opt("id"),
    name: opt("name"),
    family: opt("family"),
    source: opt("source"),
    revision: hf ? undefined : opt("revision"),
    paramsB: opt("params") ? Number(opt("params")) : undefined,
    activeParamsB: opt("active") ? Number(opt("active")) : undefined,
  };
  const { model, warnings, paramsSource } = convertHfConfig(json, options);

  console.error(`# ${model.name} — paramètres : ${model.paramsB} B (${paramsSource})`);
  for (const w of warnings) console.error(`# ⚠ ${w}`);

  if (args.includes("--append")) {
    const target = configPath();
    await appendModel(target, model);
    console.error(`✓ Ajouté à ${target}`);
  } else {
    process.stdout.write(modelToYaml(model) + "\n");
  }
}

main().catch((e) => {
  console.error(`✗ ${(e as Error).message}`);
  process.exit(1);
});
