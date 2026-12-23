import { open, readFile, realpath, rename, stat, unlink } from "node:fs/promises";
import { isNode, isSeq, parse, parseDocument, type Document } from "yaml";
import { configSchema, type ModelInput } from "../src/lib/config-schema";
import { modelToYaml } from "../src/lib/hf-import";

function insertYaml(doc: Document, text: string, model: ModelInput): string {
  const models = doc.get("models");
  if (!isSeq(models) || !models.range) throw new Error("Liste models introuvable");
  if (models.flow) {
    // A JSON object is valid flow YAML. Insert before any trailing comma or comment.
    const last = models.items.at(-1);
    if (!isNode(last) || !last.range) throw new Error("Dernier modèle introuvable");
    const end = last.range[1];
    return text.slice(0, end) + ", " + JSON.stringify(model) + text.slice(end);
  }

  // Insert at the parsed sequence boundary so comments and unrelated formatting stay byte-for-byte intact.
  const [start, end] = models.range;
  const indent = text.slice(text.lastIndexOf("\n", start) + 1, start);
  const newline = text.includes("\r\n") ? "\r\n" : "\n";
  const entry = modelToYaml(model).replace(/^  /gm, indent).replaceAll("\n", newline);
  return text.slice(0, end) + (text[end - 1] === "\n" ? "" : newline) + entry + text.slice(end);
}

export async function appendModel(file: string, model: ModelInput) {
  const target = await realpath(file);
  // Exclusive creation also keeps concurrent imports from overwriting each other's snapshot.
  const temp = `${target}.import.tmp`;
  const handle = await open(temp, "wx", 0o600);
  try {
    try {
      const { mode, uid, gid } = await stat(target);
      const text = await readFile(target, "utf8");
      const doc = file.endsWith(".json") ? null : parseDocument(text);
      if (doc?.errors.length) throw doc.errors[0];
      const raw = doc ? doc.toJS() : JSON.parse(text);
      const current = configSchema.parse(raw);
      if (current.models.some((m) => m.id === model.id)) {
        throw new Error(`id déjà présent dans ${file} : ${model.id} (utilisez --id)`);
      }
      // Serialize the original values, without filling in schema defaults.
      const candidate = doc
        ? insertYaml(doc, text, model)
        : JSON.stringify({ ...raw, models: [...raw.models, model] }, null, 2) + "\n";
      const updated = configSchema.parse(doc ? parse(candidate) : JSON.parse(candidate));
      if (updated.models.at(-1)?.id !== model.id) throw new Error("Ajout du modèle impossible");

      await handle.writeFile(candidate);
      await handle.chown(uid, gid);
      await handle.chmod(mode & 0o777);
    } finally {
      await handle.close();
    }
    await rename(temp, target);
  } catch (error) {
    await unlink(temp);
    throw error;
  }
}
