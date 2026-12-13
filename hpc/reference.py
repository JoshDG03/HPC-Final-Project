"""Independent float64 NumPy/SciPy reference for validation outside timed regions."""

import numpy as np
from scipy.special import expit


ATOL = 1e-9
THRESHOLD = 0.5


def transform(X, model):
    raw = np.asarray(X, dtype=np.float64)
    if raw.ndim != 2 or raw.shape[1] != len(model["median"]):
        raise ValueError("Unexpected input shape")
    imputed = np.where(np.isfinite(raw), raw, model["median"])
    return (imputed - model["mean"]) / model["scale"]


def probabilities(X, model):
    logits = transform(X, model) @ model["weights"] + model["intercept"]
    return expit(logits)


def labels(prob):
    values = np.asarray(prob)
    if not np.all(np.isfinite(values) & (values >= 0) & (values <= 1)):
        raise ValueError("Probabilities must be finite and in [0, 1]")
    return (values >= THRESHOLD).astype(np.uint8)


def agreement(expected, actual):
    expected, actual = np.asarray(expected), np.asarray(actual)
    if expected.shape != actual.shape or expected.ndim != 1:
        raise ValueError("Probability vectors must have the same shape")
    differences = np.abs(expected - actual)
    return {
        "max_abs_diff": float(differences.max(initial=0)),
        "outside_tolerance": int(np.count_nonzero(differences > ATOL)),
        "label_mismatches": int(np.count_nonzero(labels(expected) != labels(actual))),
    }


def quality(truth, predicted_labels):
    truth, predicted = np.asarray(truth), np.asarray(predicted_labels)
    if truth.shape != predicted.shape or truth.ndim != 1:
        raise ValueError("Label vectors must have the same shape")
    if not np.isin(truth, (0, 1)).all() or not np.isin(predicted, (0, 1)).all():
        raise ValueError("Binary labels required")
    tn, fp, fn, tp = map(int, np.bincount(
        2 * truth.astype(np.int64) + predicted.astype(np.int64), minlength=4
    ))

    def ratio(numerator, denominator):
        return numerator / denominator if denominator else 0.0

    return {
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
        "accuracy": ratio(tp + tn, len(truth)),
        "precision": ratio(tp, tp + fp), "recall": ratio(tp, tp + fn),
        "f1": ratio(2 * tp, 2 * tp + fp + fn),
        "false_positive_rate": ratio(fp, tn + fp),
    }
