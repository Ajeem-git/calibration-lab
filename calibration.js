// Calibration maths for scores that claim to be probabilities. No dependencies; runs in browsers and Node.
(function (root, factory) {
  if (typeof module === "object" && module.exports) module.exports = factory();
  else root.Calibration = factory();
})(typeof self !== "undefined" ? self : this, function () {
  "use strict";
  const EPS = 1e-7;
  const clip = p => Math.min(1 - EPS, Math.max(EPS, p));
  const logit = p => Math.log(clip(p) / (1 - clip(p)));
  const sigmoid = z => 1 / (1 + Math.exp(-z));
  const mean = a => a.reduce((s, x) => s + x, 0) / a.length;

  // Small seeded generator so every split and interval can be reproduced.
  function random(seed) {
    return () => {
      seed = (seed + 0x6d2b79f5) | 0;
      let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  function parseCSV(text) {
    const lines = text.replace(/^\uFEFF/, "").split(/\r?\n/).filter(l => l.trim());
    if (lines.length < 2) throw new Error("The file needs a header row and at least one data row.");
    const split = l => l.split(/[,;\t]/).map(c => c.trim().replace(/^"|"$/g, ""));
    const head = split(lines[0]).map(h => h.toLowerCase());
    const find = names => head.findIndex(h => names.includes(h));
    const pi = find(["confidence", "conf", "score", "probability", "prob", "p"]);
    const yi = find(["correct", "label", "outcome", "tp", "matched", "y", "target"]);
    if (pi < 0 || yi < 0) throw new Error("Name one column “confidence” and one “correct” in the header row.");
    const yes = ["1", "1.0", "true", "yes", "tp"], no = ["0", "0.0", "false", "no", "fp"];
    const p = [], y = [];
    lines.slice(1).forEach((line, i) => {
      const cells = split(line), value = Number(cells[pi]), label = (cells[yi] || "").toLowerCase();
      if (!cells[pi] || !(value >= 0 && value <= 1)) throw new Error(`Row ${i + 2}: confidence must be a number from 0 to 1, found “${cells[pi] ?? ""}”.`);
      if (!yes.includes(label) && !no.includes(label)) throw new Error(`Row ${i + 2}: correct must be 0 or 1, found “${cells[yi] ?? ""}”.`);
      p.push(value);
      y.push(yes.includes(label) ? 1 : 0);
    });
    return { p, y };
  }

  // Bins are (low, high]; a score of exactly 0 goes in the first bin.
  function bins(p, y, count = 10, equalMass = false) {
    const order = p.map((_, i) => i).sort((a, b) => p[a] - p[b]);
    const groups = Array.from({ length: count }, () => []);
    order.forEach((i, rank) => {
      const b = equalMass ? Math.floor(rank * count / p.length) : Math.max(0, Math.ceil(p[i] * count - 1e-12) - 1);
      groups[Math.min(count - 1, b)].push(i);
    });
    return groups.map((g, b) => ({
      low: equalMass ? (g.length ? p[g[0]] : 0) : b / count,
      high: equalMass ? (g.length ? p[g[g.length - 1]] : 0) : (b + 1) / count,
      n: g.length,
      confidence: g.length ? mean(g.map(i => p[i])) : null,
      observed: g.length ? mean(g.map(i => y[i])) : null,
    }));
  }

  function metrics(p, y, count = 10, equalMass = false) {
    const filled = bins(p, y, count, equalMass).filter(b => b.n);
    const gaps = filled.map(b => Math.abs(b.confidence - b.observed));
    return {
      n: p.length,
      rate: mean(y),
      confidence: mean(p),
      ece: filled.reduce((s, b, i) => s + gaps[i] * b.n / p.length, 0),
      mce: Math.max(...gaps),
      brier: mean(p.map((v, i) => (v - y[i]) ** 2)),
      nll: mean(p.map((v, i) => -(y[i] ? Math.log(clip(v)) : Math.log(1 - clip(v))))),
    };
  }

  function eceInterval(p, y, count = 10, equalMass = false, draws = 300, seed = 1) {
    const next = random(seed), values = [];
    for (let d = 0; d < draws; d++) {
      const pick = p.map(() => Math.floor(next() * p.length));
      values.push(metrics(pick.map(i => p[i]), pick.map(i => y[i]), count, equalMass).ece);
    }
    values.sort((a, b) => a - b);
    return [values[Math.floor(draws * 0.025)], values[Math.ceil(draws * 0.975) - 1]];
  }

  // Fit p' = sigmoid(a * logit(p) + b) by minimising log loss with damped Newton steps.
  // Temperature scaling is the case b = 0, with T = 1 / a.
  function fit(p, y, withBias) {
    if (new Set(y).size < 2) throw new Error("Fitting needs both correct and incorrect examples.");
    const x = p.map(logit), RIDGE = 1e-6;
    const loss = (a, b) => mean(x.map((v, i) => {
      const z = a * v + b;
      return Math.max(z, 0) - z * y[i] + Math.log1p(Math.exp(-Math.abs(z)));
    })) + RIDGE * ((a - 1) ** 2 + b * b);
    let a = 1, b = 0;
    for (let step = 0; step < 100; step++) {
      let ga = 0, gb = 0, haa = 0, hab = 0, hbb = 0;
      x.forEach((v, i) => {
        const q = sigmoid(a * v + b), w = q * (1 - q);
        ga += (q - y[i]) * v; gb += q - y[i];
        haa += w * v * v; hab += w * v; hbb += w;
      });
      const n = x.length;
      ga = ga / n + 2 * RIDGE * (a - 1); gb = gb / n + 2 * RIDGE * b;
      haa = haa / n + 2 * RIDGE; hab /= n; hbb = hbb / n + 2 * RIDGE;
      let da, db = 0;
      if (withBias) {
        const det = haa * hbb - hab * hab;
        da = (hbb * ga - hab * gb) / det; db = (haa * gb - hab * ga) / det;
      } else da = ga / haa;
      let size = 1;
      const now = loss(a, b);
      while (size > 1e-6 && !(loss(a - size * da, b - size * db) <= now)) size /= 2;
      if (size <= 1e-6) break;
      a -= size * da; b -= size * db;
      if (Math.abs(size * da) + Math.abs(size * db) < 1e-9) break;
    }
    return { a, b, temperature: 1 / a };
  }

  const apply = (p, m) => p.map(v => sigmoid(m.a * logit(v) + m.b));

  // Half to fit, half to judge. Correct and incorrect rows are split separately so rare events land in both.
  function split(y, seed = 7) {
    const next = random(seed), fitRows = [], testRows = [];
    for (const label of [0, 1]) {
      const rows = y.map((v, i) => (v === label ? i : -1)).filter(i => i >= 0);
      for (let i = rows.length - 1; i > 0; i--) {
        const j = Math.floor(next() * (i + 1));
        [rows[i], rows[j]] = [rows[j], rows[i]];
      }
      const half = Math.floor(rows.length / 2);
      fitRows.push(...rows.slice(0, half)); testRows.push(...rows.slice(half));
    }
    return { fit: fitRows, test: testRows };
  }

  // Lowest cutoff whose accepted predictions are right at least `target` of the time.
  function cutoff(p, y, target) {
    const order = p.map((_, i) => i).sort((a, b) => p[b] - p[a]);
    let right = 0, best = null;
    order.forEach((i, k) => {
      right += y[i];
      const lastOfTie = k === order.length - 1 || p[order[k + 1]] !== p[i];
      if (lastOfTie && right / (k + 1) >= target) best = { cutoff: p[i], kept: (k + 1) / p.length, precision: right / (k + 1) };
    });
    return best;
  }

  return { parseCSV, bins, metrics, eceInterval, fit, apply, split, cutoff };
});
