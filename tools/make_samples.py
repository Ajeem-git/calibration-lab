"""Train three small models and save their real test predictions for the page (samples.js)
and scikit-learn reference values for the tests (tests/reference.json)."""

import json
from pathlib import Path

import numpy as np
from sklearn.datasets import load_breast_cancer, load_digits
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss
from sklearn.model_selection import cross_val_predict, train_test_split
from sklearn.naive_bayes import GaussianNB

ROOT = Path(__file__).parent.parent
rng = np.random.default_rng(0)
digits, cancer = load_digits(), load_breast_cancer()


def rare_event():
    """Detect the digit 8 after balanced training, then score a stream where it is rare."""
    y = (digits.target == 8).astype(int)
    noisy = digits.data + rng.normal(0, 4, digits.data.shape)
    train, test = train_test_split(np.arange(len(y)), test_size=0.6, stratify=y, random_state=0)
    positives, negatives = train[y[train] == 1], train[y[train] == 0]
    balanced = np.concatenate([positives, rng.choice(negatives, len(positives), replace=False)])
    model = LogisticRegression(max_iter=5000, alpha=100).fit(noisy[balanced], y[balanced])
    keep = np.concatenate([test[y[test] == 0], rng.choice(test[y[test] == 1], 40, replace=False)])
    return model.predict_proba(noisy[keep])[:, 1], y[keep]


def top_label(model, data):
    proba = cross_val_predict(model, data.data, data.target, cv=5, method="predict_proba")
    return proba.max(axis=1), (proba.argmax(axis=1) == data.target).astype(int)


samples = {
    "Rare event: trained balanced, used on a rare class": rare_event(),
    "Naive Bayes on tumour data": top_label(GaussianNB(), cancer),
    "Random forest on handwritten digits": top_label(RandomForestClassifier(100, random_state=0), digits),
}
page, reference = {}, {}
for name, (p, y) in samples.items():
    p = np.round(p, 5)
    page[name] = {"p": p.tolist(), "y": y.tolist()}
    q = np.clip(p, 1e-7, 1 - 1e-7)
    x = np.log(q / (1 - q))[:, None]
    platt = LogisticRegression(alpha=1e-10, tol=1e-10, max_iter=10000).fit(x, y)
    temperature = LogisticRegression(alpha=1e-10, tol=1e-10, max_iter=10000, fit_intercept=False).fit(x, y)
    edges = np.minimum(9, np.maximum(0, np.ceil(p * 10 - 1e-12).astype(int) - 1))
    ece = sum(abs(p[edges == b].mean() - y[edges == b].mean()) * np.mean(edges == b) for b in range(10) if (edges == b).any())
    reference[name] = {"brier": brier_score_loss(y, p), "nll": log_loss(y, q), "ece": float(ece),
                       "platt": [float(platt.coef_[0, 0]), float(platt.intercept_[0])],
                       "temperature": 1 / float(temperature.coef_[0, 0])}
    print(name, len(y), y.mean(), reference[name])
(ROOT / "samples.js").write_text("const SAMPLES = " + json.dumps(page, separators=(",", ":")) + ";\nif (typeof module === \"object\") module.exports = SAMPLES;\n")
(ROOT / "tests" / "reference.json").write_text(json.dumps(reference, indent=1) + "\n")
