// Browser check. Runs when Playwright is installed, otherwise it is skipped.
const test = require("node:test");
const assert = require("node:assert/strict");
const path = require("node:path");
let playwright;
try { playwright = require("playwright"); } catch { /* optional */ }

test("page: examples, upload, bad upload", { skip: !playwright }, async () => {
  const browser = await playwright.chromium.launch();
  const page = await browser.newPage({ viewport: { width: 360, height: 800 } });
  const errors = [];
  page.on("pageerror", e => errors.push(e.message));
  await page.route("**/fonts.googleapis.com/**", r => r.abort());
  await page.goto("file://" + path.join(__dirname, "..", "index.html"));
  assert.match(await page.textContent("#verdict"), /overconfident.*cuts the gap/);
  await page.selectOption("#method", "temperature");
  assert.match(await page.textContent("#verdict"), /does not help/);
  const upload = text => page.setInputFiles("#file", { name: "a.csv", mimeType: "text/csv", buffer: Buffer.from(text) });
  await upload("confidence,correct\n7,1\n");
  assert.match(await page.textContent("#error"), /Row 2/);
  const rows = Array.from({ length: 200 }, (_, i) => `0.${i % 9 + 1},${i % 3 ? 1 : 0}`);
  await upload("confidence,correct\n" + rows.join("\n"));
  assert.match(await page.textContent("#note"), /Fitted on 99|Fitted on 100/);
  assert.equal(await page.textContent("#error"), "");
  assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), "no sideways scroll on a phone");
  assert.deepEqual(errors, []);
  await browser.close();
});
