import { spawnSync } from "node:child_process";
import { mkdtempSync, readFileSync, readdirSync, rmSync, statSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { parse, stringify } from "yaml";

const fixture = "config/upstream/Qwen__Qwen3-8B.json";
const { models, ...sections } = parse(readFileSync("config/estimator.yaml", "utf8"));
const catalogue = { models: [models[0]], ...sections, defaults: {} };
const yaml = "# header\n" + stringify(catalogue).replace("defaults:", "# keep me\ndefaults:");

let dir: string;
beforeEach(() => { dir = mkdtempSync(path.join(tmpdir(), "kv-import-")); });
afterEach(() => rmSync(dir, { recursive: true, force: true }));

function append(content: string, args: string[], extension = "yaml") {
  const file = path.join(dir, `catalogue.${extension}`);
  writeFileSync(file, content, { mode: 0o640 });
  const before = statSync(file);
  const run = spawnSync(process.execPath, ["--import", "tsx", "scripts/import-model.ts", fixture, "--append", ...args], {
    env: { ...process.env, KV_ESTIMATOR_CONFIG: file, HF_TOKEN: "" }, encoding: "utf8",
  });
  const after = statSync(file);
  expect(after.mode).toBe(before.mode);
  expect(readdirSync(dir)).toEqual([path.basename(file)]);
  return { ...run, replaced: after.ino !== before.ino, text: readFileSync(file, "utf8") };
}

describe("import-model --append", () => {
  it("atomically extends a non-final YAML sequence without rewriting comments or other sections", () => {
    const run = append(yaml, []);
    expect(run.status, run.stderr).toBe(0);
    expect(run.replaced).toBe(true);
    expect(run.text.startsWith(yaml.split("# keep me")[0])).toBe(true);
    expect(run.text.endsWith(yaml.slice(yaml.indexOf("# keep me")))).toBe(true);
    expect(parse(run.text)).toEqual({ ...catalogue, models: [models[0], expect.objectContaining({ id: "qwen3-8b" })] });
  });

  it("keeps Unicode line separators and spaces inside an unindented model name", () => {
    const name = "Model\u2028  variant";
    const run = append(stringify(catalogue, { indentSeq: false }), ["--name", name]);
    expect(run.status, run.stderr).toBe(0);
    expect(parse(run.text).models.at(-1).name).toBe(name);
  });

  it("preserves a flow sequence with a trailing comma and comment", () => {
    const source = `models: [${JSON.stringify(models[0])}, ] # models\n${stringify({ ...sections, defaults: {} })}`;
    const run = append(source, []);
    expect(run.status, run.stderr).toBe(0);
    expect(run.text).toContain(", ] # models");
    expect(parse(run.text).models.map((m: { id: string }) => m.id)).toEqual([models[0].id, "qwen3-8b"]);
  });

  it("keeps JSON catalogues in JSON without materializing defaults", () => {
    const run = append(JSON.stringify(catalogue), [], "json");
    expect(run.status, run.stderr).toBe(0);
    expect(run.replaced).toBe(true);
    expect(JSON.parse(run.text)).toEqual({ ...catalogue, models: [models[0], expect.objectContaining({ id: "qwen3-8b" })] });
  });

  it.each([
    ["invalid source", yaml + "unknown: true\n", []],
    ["invalid candidate", yaml, ["--params", "-1"]],
    ["duplicate", yaml, ["--id", models[0].id]],
  ] as const)("leaves the original intact on %s", (_, content, args) => {
    const run = append(content, [...args]);
    expect(run.status).toBe(1);
    expect(run.replaced).toBe(false);
    expect(run.text === content).toBe(true);
  });
});

it("uses CLI credentials and records the SHA resolved from --revision main", () => {
  const mock = path.join(dir, "hub.mjs");
  writeFileSync(mock, `
    import { readFileSync } from "node:fs";
    const snapshot = JSON.parse(readFileSync("${fixture}", "utf8"));
    global.fetch = async (url, init) => {
      if (init.headers.Authorization !== "Bearer test-only") throw Error("missing credentials");
      if (url.includes("/revision/main?")) return Response.json({ sha: snapshot.revision });
      if (url.endsWith("/resolve/" + snapshot.revision + "/config.json")) return Response.json(snapshot.config);
      throw Error("unexpected request");
    };
  `);
  const run = spawnSync(process.execPath, ["--import", "tsx", "--import", mock, "scripts/import-model.ts", "--hf", "Qwen/Qwen3-8B", "--revision", "main"], {
    env: { ...process.env, HF_TOKEN: "test-only" }, encoding: "utf8",
  });
  expect(run.status, run.stderr).toBe(0);
  expect(parse(run.stdout)[0].revision).toBe(JSON.parse(readFileSync(fixture, "utf8")).revision);
});
