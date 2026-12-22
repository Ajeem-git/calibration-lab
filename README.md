# Calibration Lab

Check whether a model's confidence scores can be trusted, and correct them, in the browser.

When a detector says 90%, it should be right 9 times out of 10. Load a CSV of confidences and outcomes to get a reliability diagram, ECE, MCE, Brier score and log loss, a fitted correction (temperature or Platt scaling), and the cutoff that reaches the precision you need. Files never leave the browser.

## A finding you can reproduce

The first example is a digit detector trained on balanced data and used where the target is rare (4% of rows). Scores on held-out rows:

| Correction | ECE |
|---|---|
| none | 0.269 |
| temperature scaling | 0.317 |
| Platt scaling | **0.013** |

Temperature scaling makes it worse. It can only stretch or squeeze scores around 50%, while training on balanced data shifts them, so the correction needs a bias term. The test half holds 20 rare events, so per-bin values above 20% confidence are noisy.

## How it works

- `calibration.js`: all the maths, no dependencies. Both corrections are fitted with damped Newton steps on log loss.
- `index.html`: the page. `samples.js`: real predictions from scikit-learn models.
- Half of the rows fit the correction and the other half score it, split by outcome so rare events land in both.
- ECE comes with a 95% bootstrap interval.

## Run and test

Open `index.html`, or:

```sh
node --test                      # Node 20+, no packages needed
python tools/make_samples.py     # optional: rebuild samples and reference values
```

The tests compare Brier score, log loss, ECE, Platt and temperature parameters with scikit-learn on all three examples. A browser test runs when Playwright is installed.

## Deploy

Static files, no build step. On GitHub: Settings, Pages, Source "GitHub Actions". `.github/workflows/ci.yml` tests and publishes every push to `main`.

## Limits

- It takes one confidence per row. For multi-class models that is the top-label confidence, so the correction approximates scaling the full logits.
- A correction holds only while new data resembles the data it was fitted on.

## Method references

Guo et al., *On Calibration of Modern Neural Networks* (ICML 2017). Platt, *Probabilistic Outputs for Support Vector Machines* (1999).

MIT licence.
