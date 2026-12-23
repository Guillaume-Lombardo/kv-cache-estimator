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
  const query = "model=qwen3-32b&gpu=h100&n=2&ctx=4096&ctx=65536&tab=sizing&obj=sessions&ns=32";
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
} catch (error) {
  problems.push(String(error));
} finally {
  await browser.close();
}

if (problems.length) {
  console.error(`FAIL: browser check for ${origin}${basePath}/`);
  for (const p of problems) console.error(`  ${p}`);
  process.exit(1);
}
console.log(`Browser check passed for ${origin}${basePath}/ (CSS applied, JavaScript hydrated, FR/EN toggle, sizing export, API and repeated imports).`);
