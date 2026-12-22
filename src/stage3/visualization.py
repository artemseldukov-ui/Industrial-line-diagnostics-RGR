"""Графики третьего этапа после завершения обучения и оценки."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import precision_recall_curve

from ..config import REPORTS

FIGURES = REPORTS / "figures" / "stage03"


def save(fig, name):
    fig.savefig(FIGURES / name, dpi=160, bbox_inches="tight")
    plt.close(fig)


def build_figures(experiments, history, best_name, comparison, predictions, groups):
    FIGURES.mkdir(parents=True, exist_ok=True)

    # 1. Сравнение архитектур на валидации.
    fig, ax = plt.subplots(figsize=(8, 4))
    bars = ax.bar(experiments["architecture"], experiments["best_val_ap"], color="#4878a8")
    ax.bar_label(bars, fmt="%.3f")
    ax.set(title="Сравнение архитектур MLP", ylabel="Лучший validation AP (доля)",
           xlabel="Архитектура", ylim=(0, 1.1))
    ax.tick_params(axis="x", labelrotation=10)
    save(fig, "01_architectures.png")

    # 2. Кривые обучения выбранной архитектуры.
    selected = history[history["architecture"] == best_name]
    best_epoch = int(experiments.loc[experiments["architecture"] == best_name, "best_epoch"].iloc[0])
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)

    for ax, metric, ylabel in [
        (axes[0], "loss", "BCEWithLogitsLoss"),
        (axes[1], "ap", "Average Precision (доля)"),
    ]:
        ax.plot(selected["epoch"], selected[f"train_{metric}"], label="Train")
        ax.plot(selected["epoch"], selected[f"val_{metric}"], label="Validation")
        ax.axvline(best_epoch, linestyle="--", color="#777", label="Лучшая эпоха")
        ax.set(xlabel="Эпоха", ylabel=ylabel)
        ax.legend()
    fig.suptitle(f"Кривые обучения: {best_name}")
    save(fig, "02_learning_curves.png")

    # 3. Сравнение качества на одной тестовой выборке.
    columns = ["average_precision", "roc_auc", "precision", "recall", "f1"]
    x = np.arange(len(columns))
    fig, ax = plt.subplots(figsize=(9, 5))
    for i, row in comparison.iterrows():
        ax.bar(x + (i - 0.5) * 0.36, row[columns].astype(float),
               width=0.36, label=row["model"])
    ax.set_xticks(x, ["AP", "ROC-AUC", "Precision", "Recall", "F1"])
    ax.set(title="Классическая модель и MLP на тесте", ylabel="Значение метрики (доля)",
           ylim=(0, 1.05))
    ax.legend()
    save(fig, "03_model_comparison.png")

    # 4. Кривые Precision-Recall.
    fig, ax = plt.subplots(figsize=(7, 5))
    for name, label in [
        ("classical_probability", comparison.iloc[0]["model"]),
        ("neural_probability", comparison.iloc[1]["model"]),
    ]:
        precision, recall, _ = precision_recall_curve(predictions["actual"], predictions[name])
        ax.step(recall, precision, where="post", label=label)
    ax.axhline(predictions["actual"].mean(), color="#777", linestyle="--", label="Baseline")
    ax.set(title="Сравнение Precision-Recall", xlabel="Recall (доля)",
           ylabel="Precision (доля)", xlim=(0, 1.02), ylim=(0, 1.02))
    ax.legend()
    save(fig, "04_precision_recall.png")

    # 5. Сравнение качества в группах L/M/H.
    x = np.arange(len(groups))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    for ax, metric in [(axes[0], "ap"), (axes[1], "recall")]:
        ax.bar(x - 0.18, groups[f"classical_{metric}"], width=0.36, label="Классическая")
        ax.bar(x + 0.18, groups[f"neural_{metric}"], width=0.36, label="MLP")
        ax.set_xticks(x, groups["group"])
        ax.set(xlabel="Type", ylabel=metric.upper() + " (доля)", ylim=(0, 1.05))
        ax.legend()
    fig.suptitle("Качество диагностики по группам продукции")
    save(fig, "05_groups.png")
