const test = require("node:test");
const assert = require("node:assert/strict");
const C = require("../calibration.js");
const samples = require("../samples.js");
const reference = require("./reference.json");
const near = (a, b, tolerance, what) => assert.ok(Math.abs(a - b) <= tolerance, `${what}: ${a} vs ${b}`);

for (const [name, ref] of Object.entries(reference)) {
  test(`matches scikit-learn: ${name}`, () => {
    const { p, y } = samples[name], m = C.metrics(p, y);
    near(m.brier, ref.brier, 1e-9, "Brier");
    near(m.nll, ref.nll, 1e-6, "log loss");
    near(m.ece, ref.ece, 1e-9, "ECE");
    const platt = C.fit(p, y, true);
    near(platt.a, ref.platt[0], 2e-3, "Platt slope");
    near(platt.b, ref.platt[1], 2e-3, "Platt bias");
    near(C.fit(p, y, false).temperature, ref.temperature, 2e-3 * ref.temperature, "temperature");
  });
}

test("ECE by hand", () => {
  const m = C.metrics([0.9, 0.9, 0.9, 0.9], [1, 1, 0, 0]);
  near(m.ece, 0.4, 1e-12, "ECE");
  near(m.mce, 0.4, 1e-12, "MCE");
});

test("bin edges are (low, high], with 0 in the first bin", () => {
  assert.deepEqual(C.bins([0, 0.1, 0.11, 0.3, 1], [0, 0, 0, 0, 1]).map(b => b.n), [2, 1, 1, 0, 0, 0, 0, 0, 0, 1]);
});

test("equal-mass bins hold equal counts", () => {
  const p = Array.from({ length: 100 }, (_, i) => (i / 100) ** 3);
  assert.ok(C.bins(p, p.map(() => 1), 10, true).every(b => b.n === 10));
});

test("split keeps rare events on both sides and loses nothing", () => {
  const y = Array.from({ length: 1000 }, (_, i) => (i < 20 ? 1 : 0)), s = C.split(y);
  assert.equal(s.fit.filter(i => y[i]).length, 10);
  assert.equal(new Set([...s.fit, ...s.test]).size, 1000);
});

test("cutoff respects ties and reports impossible targets", () => {
  assert.deepEqual(C.cutoff([0.9, 0.8, 0.8, 0.1], [1, 1, 0, 0], 0.9), { cutoff: 0.9, kept: 0.25, precision: 1 });
  assert.equal(C.cutoff([0.9, 0.8], [0, 0], 0.5), null);
});

test("fitting survives perfectly separated data and refuses one class", () => {
  const m = C.fit([0.9, 0.8, 0.2, 0.1], [1, 1, 0, 0], true);
  assert.ok(Number.isFinite(m.a) && Number.isFinite(m.b));
  assert.throws(() => C.fit([0.9, 0.8], [1, 1], false), /both/);
});

test("CSV: aliases, separators and clear errors", () => {
  assert.deepEqual(C.parseCSV("\uFEFFid;Score;TP\n1;0.5;true\n2;1;FP\n"), { p: [0.5, 1], y: [1, 0] });
  assert.throws(() => C.parseCSV("confidence,correct\n0.5,1\n95,1"), /Row 3/);
  assert.throws(() => C.parseCSV("confidence,correct\n0.5,maybe"), /Row 2/);
  assert.throws(() => C.parseCSV("confidence,correct\n,1"), /Row 2/);
  assert.throws(() => C.parseCSV("a,b\n1,2"), /header/);
});
