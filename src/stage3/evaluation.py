"""Метрики для нейросети и ранее выбранной классической модели."""
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, average_precision_score, balanced_accuracy_score,
    confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score,
)

THRESHOLD = 0.5


def evaluate(y, probability):
    predicted = (probability >= THRESHOLD).astype(int)
    matrix = confusion_matrix(y, predicted, labels=[0, 1])
    metrics = {
        "average_precision": float(average_precision_score(y, probability)),
        "roc_auc": float(roc_auc_score(y, probability)),
        "accuracy": float(accuracy_score(y, predicted)),
        "balanced_accuracy": float(balanced_accuracy_score(y, predicted)),
        "precision": float(precision_score(y, predicted, zero_division=0)),
        "recall": float(recall_score(y, predicted, zero_division=0)),
        "f1": float(f1_score(y, predicted, zero_division=0)),
        "threshold": THRESHOLD,
        "tn": int(matrix[0, 0]),
        "fp": int(matrix[0, 1]),
        "fn": int(matrix[1, 0]),
        "tp": int(matrix[1, 1]),
    }
    return metrics


def compare_groups(predictions):
    rows = []
    for group, part in predictions.groupby("group"):
        y = part["actual"]
        row = {
            "group": group,
            "records": len(part),
            "failures": int(y.sum()),
            "prevalence": y.mean(),
        }
        for name in ["classical", "neural"]:
            p = part[f"{name}_probability"]
            row[f"{name}_ap"] = average_precision_score(y, p) if y.nunique() == 2 else np.nan
            row[f"{name}_recall"] = recall_score(
                y, p >= THRESHOLD, zero_division=0
            ) if y.sum() else np.nan
        rows.append(row)

    return pd.DataFrame(rows)
