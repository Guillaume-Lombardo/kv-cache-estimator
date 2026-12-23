// Browser smoke test: the page must load its CSS and JavaScript and react to the language toggle.
// Usage: node scripts/smoke-browser.mjs ORIGIN [BASE_PATH]
// The browser is, in order: KV_SMOKE_BROWSER_PATH, the Playwright-managed Chromium, then the
// installed Google Chrome. Without one, the check is skipped unless KV_SMOKE_BROWSER=require.
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { chromium } from "playwright-core";

const [origin, basePath = ""] = process.argv.slice(2);
if (!origin) {
  console.error("Usage: node scripts/smoke-browser.mjs ORIGIN [BASE_PATH]");
  process.exit(2);
}

async function launchBrowser() {
  const attempts = [
    ...(process.env.KV_SMOKE_BROWSER_PATH ? [{ executablePath: process.env.KV_SMOKE_BROWSER_PATH }] : []),
    {},
    { channel: "chrome" },
  ];
  for (const options of attempts) {
    try {
      return await chromium.launch(options);
    } catch {
      // Try the next browser.
    }
  }
  return null;
}

const browser = await launchBrowser();
if (!browser) {
  if (process.env.KV_SMOKE_BROWSER === "require") {
    console.error("FAIL: no browser available for the browser check.");
    process.exit(1);
  }
  console.log("Browser check skipped: no browser found.");
  process.exit(0);
}

const problems = [];
try {
  const context = await browser.newContext({ locale: "fr-FR" });
  const page = await context.newPage();
  page.on("pageerror", (error) => problems.push(`page error: ${error.message}`));
  page.on("requestfailed", (request) => problems.push(`request failed: ${request.url()} (${request.failure()?.errorText})`));
  page.on("response", (response) => {
    if (response.status() >= 400) problems.push(`HTTP ${response.status()}: ${response.url()}`);
  });

  // The trailing slash exercises the redirect a reverse proxy may see.
  await page.goto(`${origin}${basePath}/`, { waitUntil: "networkidle" });
  const pathname = () => new URL(page.url()).pathname;
  if (!pathname().startsWith(basePath || "/")) problems.push(`landed on ${page.url()}, outside ${basePath}`);
  await page.locator('section[aria-label="Résultats"]').waitFor();

  // Stylesheet applied.
  const headerDisplay = await page.locator(".header").evaluate((el) => getComputedStyle(el).display);
  if (headerDisplay !== "flex") problems.push(`stylesheet not applied (.header display is ${headerDisplay})`);

  // JavaScript hydrated: the language toggle switches the page to English without a reload.
  await page.getByRole("button", { name: "Switch to English" }).click();
  await page.locator('section[aria-label="Results"]').waitFor({ timeout: 10_000 });
  if ((await page.getAttribute("html", "lang")) !== "en") problems.push("<html lang> did not switch to en");

  // The cookie set by the client makes the server render English, still under the base path.
  await page.reload({ waitUntil: "networkidle" });
  await page.locator('section[aria-label="Results"]').waitFor();
  await page.getByRole("button", { name: "Passer en français" }).click();
  await page.locator('section[aria-label="Résultats"]').waitFor({ timeout: 10_000 });
  if (!pathname().startsWith(basePath || "/")) problems.push(`URL left the base path: ${page.url()}`);

  // The page, its downloaded report and the API must agree on repeated parameters and the active objective.
  const query = "model=qwen3-32b&gpu=h100&n=2&ctx=4096&ctx=65536&tab=sizing&obj=sessions&ns=32&strategy=headroom&group=nvidia-dc";
  await page.goto(`${origin}${basePath}/?${query}`, { waitUntil: "networkidle" });
  assert.equal(new URL(page.url()).searchParams.get("ctx"), "65536");
  const total = await page.locator(".sizing-table .row-current td").nth(1).innerText();
  const [download] = await Promise.all([
    page.waitForEvent("download"),
    page.getByRole("button", { name: /Export JSON/ }).click(),
  ]);
  const exported = JSON.parse(await readFile(await download.path(), "utf8"));
  const api = await page.request.get(`${origin}${basePath}/api/estimate?${query}&lang=fr`);
  assert.equal(api.status(), 200);
  const report = await api.json();
  assert.deepEqual(exported.confidence, report.confidence);
  assert.deepEqual(exported.sizing, report.sizing);
  assert.equal(report.sizing.strategy, "headroom");
  assert.equal(report.sizing.group, "nvidia-dc");
  assert.ok(report.sizing.recommendations.headroom.plan.headroom >= 0);
  assert.equal(await page.locator(".plan-options [aria-pressed=true] strong").innerText(), "Marge");
  assert.equal(report.confidence.sensitivity.performance.fullLoadBatch, report.results.activeSessions);
  assert.equal(exported.scenario.ctx, 65536);
  assert.equal(exported.sizing.objective, "sessions");
  const plan = (r) => r.sizing.rows.find((row) => row.gpuId === "h100").plan;
  assert.equal(total, "10");
  assert.equal(plan(exported).gpus, Number(total));
  assert.equal(plan(report).gpus, Number(total));

  // Import two variants of the same catalogue model. An old preview must never overwrite either one.
  await page.goto(`${origin}${basePath}/?tab=import`, { waitUntil: "networkidle" });
  const input = await readFile(new URL("../config/upstream/Qwen__Qwen3-8B.json", import.meta.url), "utf8");
  const stale = await context.newPage();
  await stale.goto(page.url(), { waitUntil: "networkidle" });
  await stale.locator(".import-grid textarea").fill(input);
  await stale.getByRole("button", { name: "Convertir" }).click();
  await page.locator(".import-grid textarea").fill(input);
  const useModel = page.getByRole("button", { name: "Utiliser dans l'estimateur" });
  for (const params of ["9", "10"]) {
    await page.getByLabel("Paramètres totaux (B)").fill(params);
    await page.getByRole("button", { name: "Convertir" }).click();
    await useModel.click();
    assert.equal(await useModel.isDisabled(), true);
  }
  await stale.getByRole("button", { name: "Utiliser dans l'estimateur" }).click();
  await stale.getByText(/Rechargez la page/).waitFor();
  await stale.close();
  await page.reload({ waitUntil: "networkidle" });
  assert.equal(new URL(page.url()).searchParams.get("model"), "qwen3-8b-import-2");
  const saved = await page.evaluate(() => JSON.parse(localStorage.getItem("kv-estimator:imported")));
  assert.deepEqual(saved.map((m) => [m.id, m.paramsB]), [["qwen3-8b-import", 9], ["qwen3-8b-import-2", 10]]);

  const [localDownload] = await Promise.all([
    page.waitForEvent("download"),
    page.getByRole("button", { name: /Export JSON/ }).click(),
  ]);
  const local = JSON.parse(await readFile(await localDownload.path(), "utf8"));
  assert.equal(local.confidence.provenance.model.origin, "local-import");
  assert.equal(local.confidence.provenance.model.importProvenance.params, "option");

  // Replay the same journey in isolated browsers so pins, imports and tab preferences cannot leak.
  for (const width of [1440, 320]) {
    const mobile = width === 320;
    const journey = await browser.newPage({
      locale: "fr-FR", viewport: { width, height: 850 }, isMobile: mobile, hasTouch: mobile,
    });
    journey.on("pageerror", (e) => problems.push(e.message));
    journey.setDefaultTimeout(5000);
    const param = (name) => new URL(journey.url()).searchParams.get(name);
    const waitForParam = (key, value) => journey.waitForURL((url) => url.searchParams.get(key) === value);
    const fits = async () => assert.ok(await journey.evaluate(() =>
      document.documentElement.scrollWidth <= innerWidth && document.querySelector(".form").scrollWidth <= document.querySelector(".form").clientWidth + 2
    ), `overflow at ${width}px, ${journey.url()}`);
    const field = (name) => journey.getByRole("spinbutton", { name });
    const button = (name) => journey.getByRole("button", { name });
    await journey.goto(`${origin}${basePath}/?start=load&tab=workload&obj=sessions&ns=32&ctx=32768`, { waitUntil: "networkidle" });
    assert.equal(param("tab"), "sizing");
    const target = journey.locator("#target");
    const strategies = journey.getByRole("group", { name: "Stratégie", exact: true });
    await strategies.getByRole("button", { name: /Simplicité/ }).press("Enter");
    await waitForParam("strategy", "simplicity");
    await journey.locator(".filter-row").getByRole("button", { name: /AMD/ }).click();
    await waitForParam("group", "amd-dc");
    const pick = journey.locator(".sizing-table td:first-child strong");
    await pick.waitFor();
    const planSummary = await journey.locator(".plan-summary").innerText();
    await journey.locator(".sizing-sort select").selectOption("gpus");
    assert.equal(await journey.locator(".plan-summary").innerText(), planSummary);
    await journey.reload({ waitUntil: "networkidle" });
    assert.equal(await journey.locator(".plan-summary").innerText(), planSummary);
    await fits();
    await journey.locator(".filter-row").getByRole("button", { name: "Toutes" }).click();
    await strategies.getByRole("button", { name: /Coût/ }).click();
    await waitForParam("strategy", null);
    await waitForParam("group", null);
    await target.fill("");
    assert.equal(await target.inputValue(), "");
    assert.equal(param("ns"), null);
    await target.pressSequentially("300");
    await target.press("Tab");
    assert.equal(await target.inputValue(), "300");
    await waitForParam("ns", "300");
    for (const bad of ["", "0", "-1", "3.5", "100001"]) {
      await target.fill(bad);
      assert.equal(await target.getAttribute("aria-invalid"), "true");
      await target.press("Enter");
      assert.equal(await target.inputValue(), "300");
      assert.equal(param("ns"), "300");
    }
    await target.fill("42");
    await target.press("Escape");
    assert.equal(await target.inputValue(), "300");
    const price = field(/Prix par GPU/);
    for (const [partial, key] of [["2.5e", "Enter"], ["1e", "Escape"], ["-", "Tab"]]) {
      await price.pressSequentially(partial);
      await price.press(key);
      assert.equal(await price.evaluate((el) => el.validity.badInput), false);
      assert.equal(await price.inputValue(), "");
      assert.equal(param("usd"), null);
    }
    await price.fill("1.23");
    await price.press("Enter");
    await waitForParam("usd", "1.23");
    await price.fill("-2");
    await price.press("Tab");
    assert.equal(param("usd"), "1.23");
    await price.fill("");
    await price.press("Tab");
    await waitForParam("usd", null);
    await journey.locator("#sizing-objective").selectOption("load");
    for (const [label, key, value] of [[/Prompt moyen/, "in", "8193"], [/Débit de requêtes/, "rps", "0.01"], [/TTFT cible/, "ttft", "0.18"]]) {
      const control = field(label);
      await control.fill("");
      await control.pressSequentially(value);
      assert.equal(await control.evaluate((el) => el.validity.valid), true);
      await control.press("Tab");
      await waitForParam(key, value);
    }
    await fits();
    const shared = journey.url();
    await journey.locator("#ctx").fill("8192");
    await journey.locator("#ctx").press("Enter");
    await journey.getByText(/Prompt et sortie dépassent/).waitFor();
    await journey.locator("#ctx").fill("32768");
    await journey.locator("#ctx").press("Enter");
    await journey.locator(".plan-summary").waitFor();
    await button(/Quelle capacité/).press("Enter");
    await waitForParam("tab", "detail");
    await fits();
    await journey.locator(".advanced > summary").click();
    const memory = field(/Mémoire visible par GPU/);
    await memory.fill("79.25");
    await memory.press("Enter");
    await waitForParam("mem", "79.25");
    await memory.fill("-1");
    await memory.press("Tab");
    assert.equal(param("mem"), "79.25");
    const confidence = journey.locator(".confidence");
    const summary = confidence.locator("summary");
    await summary.press("Enter");
    assert.match(await confidence.innerText(), /Fourchettes et confiance/);
    assert.match(await confidence.innerText(), /Surcharges utilisateur · VRAM/);
    await fits();
    await button("Switch to English").click();
    await confidence.getByText(/Ranges and confidence/).waitFor();
    assert.match(await confidence.innerText(), /theoretical peak at 100%/);
    await fits();
    await button("Passer en français").click();
    await summary.press("Enter");
    await button(/Épingler$/).click();
    await journey.locator("#tab-compare:focus").waitFor();
    await journey.locator("#ctx").fill("8192");
    await journey.locator("#ctx").press("Enter");
    await journey.getByRole("checkbox", { name: /Masquer/ }).check();
    await journey.locator('[data-metric="context"].compare-different').waitFor();
    await fits();
    await button(/Charger le scénario 1/).click();
    await waitForParam("ctx", "32768");
    await button(/Retirer le scénario 1/).click();
    await journey.locator("#tab-compare:focus").waitFor();
    await journey.keyboard.press("ArrowRight");
    await journey.locator("#tab-import:focus").waitFor();
    const json = journey.getByLabel("Configuration JSON du modèle");
    await json.fill("{");
    await button("Convertir").click();
    await journey.getByRole("alert").filter({ hasText: /JSON invalide/ }).waitFor();
    await button("Modifier le JSON").click();
    assert.ok(await json.evaluate((el) => el === document.activeElement));
    await fits();
    await json.fill(input);
    await button("Convertir").click();
    await button("Utiliser dans l'estimateur").waitFor();
    await json.fill("{}");
    assert.equal(await button("Utiliser dans l'estimateur").count(), 0);
    await journey.locator('input[type="file"]').setInputFiles({ name: "config.json", mimeType: "application/json", buffer: Buffer.from(input) });
    await button("Utiliser dans l'estimateur").click();
    await waitForParam("model", "qwen3-8b-import");
    await fits();
    await button("Voir les résultats").click();
    await journey.locator("#results-kpis:focus").waitFor();
    await button(/Quel matériel/).click();
    await waitForParam("start", "load");
    assert.equal(param("ns"), "300");
    await journey.goto(shared, { waitUntil: "networkidle" });
    assert.equal(await field(/Prompt moyen/).inputValue(), "8193");
    assert.equal(await field(/Débit de requêtes/).inputValue(), "0.01");
    assert.equal(await field(/TTFT cible/).inputValue(), "0.18");
    await journey.locator("#sizing-objective").selectOption("sessions");
    assert.equal(await target.inputValue(), "300");
    await journey.locator(".sizing-apply").first().press("Enter");
    await journey.locator("#results-kpis:focus").waitFor();
    await waitForParam("start", null);
    await waitForParam("tab", "detail");
    await fits();
    // Blur swaps rows 2 and 3. Use the original coordinates throughout the gesture.
    const sizing = `${origin}${basePath}/?model=qwen3-32b&gpu=h100&n=2&ctx=32768&tab=sizing`;
    await journey.goto(`${sizing}&obj=sessions&ns=32`, { waitUntil: "networkidle" });
    await target.fill("");
    await target.pressSequentially("300");
    const rtx = journey.locator(".sizing-table tbody tr").nth(1);
    assert.equal(await rtx.locator("button").innerText(), "RTX PRO 6000");
    assert.match(await rtx.innerText(), /1 × 4 GPUs/);
    await rtx.locator("button").scrollIntoViewIfNeeded();
    const box = await rtx.locator("button").boundingBox();
    const x = box.x + box.width / 2, y = box.y + box.height / 2;
    if (mobile) {
      await journey.touchscreen.tap(x, y);
    } else {
      await journey.mouse.move(x, y);
      await journey.mouse.down();
      assert.equal(param("gpu"), "h100");
      assert.equal(param("tab"), "sizing");
      await journey.mouse.up();
    }
    await waitForParam("tab", "detail");
    assert.equal(param("ns"), "300");
    assert.equal(param("gpu"), "rtx-pro-6000");
    assert.equal(param("n"), "8");
    assert.equal(param("tp"), "8");

    if (!mobile) {
      // Dragging off the original row must not select either card.
      await journey.goto(`${sizing}&obj=sessions&ns=32`, { waitUntil: "networkidle" });
      await target.fill("300");
      await rtx.locator("button").scrollIntoViewIfNeeded();
      const row = await rtx.boundingBox();
      await journey.mouse.move(row.x + 30, row.y + row.height / 2);
      await journey.mouse.down();
      await journey.mouse.move(row.x + 30, row.y + row.height * 1.5);
      await journey.mouse.up();
      assert.equal(param("tab"), "sizing");
      assert.equal(param("gpu"), "h100");
    }

    // A real click must still be rejected if the draft makes the plan impossible.
    await journey.goto(`${sizing}&obj=load`, { waitUntil: "networkidle" });
    await field(/Prompt moyen/).fill("40000");
    const available = journey.locator(".sizing-apply").first();
    if (mobile) await available.tap();
    else await available.click();
    await waitForParam("in", "40000");
    await journey.getByText(/Prompt et sortie dépassent/).waitFor();
    assert.equal(param("tab"), "sizing");
    assert.equal(param("gpu"), "h100");

    // Moving past an incompatible engine must not change formats before selection.
    await journey.goto(`${origin}${basePath}/?eng=vllm&gpu=b200&kv=fp8&w=int4&model=llama-3.3-70b&n=8`, { waitUntil: "networkidle" });
    const engines = journey.getByRole("radiogroup", { name: "Moteur", exact: true });
    await engines.getByRole("radio", { checked: true }).press("ArrowRight");
    await journey.keyboard.press("ArrowRight");
    assert.equal(param("eng"), "vllm");
    await journey.keyboard.press("Space");
    await waitForParam("eng", "sglang");
    assert.equal(param("kv"), "fp8");
    assert.equal(param("w"), "int4");

    // Engine and card stay compatible in both directions, in the form, the sizing table and the command.
    const engineRadio = (name) => engines.getByRole("radio", { name });
    const pickGpu = async (family) => {
      const catalog = journey.locator(".gpu-catalog");
      if (!(await catalog.evaluate((el) => el.open))) await catalog.locator("summary").click();
      await catalog.getByRole("radio", { name: family }).click();
    };
    await journey.goto(`${origin}${basePath}/?eng=vllm&gpu=h100&n=2&model=qwen3-8b&ctx=8192`, { waitUntil: "networkidle" });
    await engineRadio(/^MLX/).click();
    await waitForParam("eng", "mlx");
    assert.match(param("gpu"), /^m\d-/);
    assert.equal(param("n"), "1");
    await journey.getByText(/H100 SXM n'est pas pris en charge par MLX/).waitFor();
    assert.match(await journey.locator("body").innerText(), /mlx_lm\.server/);
    assert.doesNotMatch(await journey.locator("#ctx-hint").innerText(), /--/);
    await fits();
    await button("Switch to English").click();
    await journey.getByText(/H100 SXM is not supported by MLX/).waitFor();
    await button("Passer en français").click();
    await journey.locator("#tab-sizing").click();
    await journey.locator("#sizing-objective").selectOption("sessions");
    await target.fill("2");
    await target.press("Enter");
    await waitForParam("ns", "2");
    assert.ok(await journey.locator(".filter-row").getByRole("button", { name: /AMD/ }).isDisabled());
    const cards = await journey.locator(".sizing-table tbody tr td:first-child").allInnerTexts();
    assert.ok(cards.length > 0 && cards.every((text) => /M\d (Max|Ultra|Pro)/.test(text)), cards.join(" | "));
    await fits();
    await journey.locator(".sizing-apply").first().click();
    await waitForParam("tab", "detail");
    assert.equal(param("eng"), "mlx");
    assert.match(param("gpu"), /^m\d-/);
    await pickGpu(/^MI300X/);
    await waitForParam("gpu", "mi300x");
    assert.equal(param("eng"), "vllm");
    await journey.getByText(/MLX \(mlx-lm\) ne prend pas en charge MI300X/).waitFor();
    await engineRadio(/^TensorRT-LLM/).click();
    await waitForParam("eng", "tensorrt-llm");
    assert.equal(param("gpu"), "h100");
    assert.match(await journey.locator("body").innerText(), /trtllm-serve/);
    await pickGpu(/^M5 Ultra/);
    await waitForParam("gpu", "m5-ultra-96");
    assert.notEqual(param("eng"), "tensorrt-llm");
    await engineRadio(/^Ollama/).click();
    await waitForParam("eng", "ollama");
    assert.equal(param("gpu"), "m5-ultra-96");
    assert.match(await journey.locator("body").innerText(), /OLLAMA_CONTEXT_LENGTH=8192/);
    await fits();
    await journey.close();
    console.log(`PASS ${width}px: drafts, sizing, comparison, imports, shared link, instance and engine/card switches`);
  }
} catch (error) {
  problems.push(error.stack ?? String(error));
} finally {
  await browser.close();
}

if (problems.length) {
  console.error(`FAIL: browser check for ${origin}${basePath}/`);
  for (const p of problems) console.error(`  ${p}`);
  process.exit(1);
}
console.log(`Browser check passed for ${origin}${basePath}/ (CSS applied, JavaScript hydrated, FR/EN toggle, sizing export, API and repeated imports).`);
