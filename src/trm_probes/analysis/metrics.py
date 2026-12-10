import csv
import math

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def metric_values(labels, logits, threshold=0.5):
    labels = np.asarray(labels, dtype=np.int64)
    logits = np.asarray(logits, dtype=np.float64)
    probabilities = 1 / (1 + np.exp(-np.clip(logits, -700, 700)))
    predicted = logits >= 0
    positive = labels == 1
    confidence = np.maximum(probabilities, 1 - probabilities) >= 0.95
    return {
        "auroc": float(roc_auc_score(labels, logits)),
        "auprc": float(average_precision_score(labels, probabilities)),
        "accuracy_at_0_5": float(np.mean(predicted == labels)),
        "bce_bits_per_example": float(np.mean(np.logaddexp(0, logits) - labels * logits) / math.log(2)),
        "accuracy_at_validation_threshold": float(np.mean((probabilities >= threshold) == labels)),
        "positive_recall_at_0_5": float(predicted[positive].mean()),
        "negative_recall_at_0_5": float((~predicted[~positive]).mean()),
        "selective_coverage_0_95": float(confidence.mean()),
        "selective_accuracy_0_95": float(np.mean(predicted[confidence] == labels[confidence])) if confidence.any() else None,
    }


def validation_threshold(labels, logits):
    probabilities = 1 / (1 + np.exp(-np.clip(logits, -700, 700)))
    thresholds = np.linspace(0, 1, 1000)
    scores = np.mean((probabilities[:, None] >= thresholds) == labels[:, None], axis=0)
    return float(thresholds[scores.argmax()])
