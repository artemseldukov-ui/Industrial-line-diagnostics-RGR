"""Графики второго этапа: строятся после завершения всех расчётов."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import precision_recall_curve

from ..config import REPORTS

FIGURES = REPORTS / "figures" / "stage02"


def save(fig, name):
    fig.savefig(FIGURES / name, dpi=160, bbox_inches="tight")
    plt.close(fig)


def build_figures(cv, metrics, groups, predictions, matrix):
    FIGURES.mkdir(parents=True, exist_ok=True)

    # 1. Сравнение по CV: количество моделей и разброс оценок по пяти блокам.
    fig, ax = plt.subplots(figsize=(10, 5), constrained_layout=True)
    colors = ["#9ca3af"] + ["#4878a8"] * (len(cv) - 1)
    ax.bar(cv["model"], cv["cv_mean_ap"], yerr=cv["cv_std_ap"],
           capsize=5, color=colors)
    ax.set(title="Качество классических моделей на кросс-валидации",
           ylabel="Average Precision (среднее ± стандартное отклонение)",
           ylim=(0, max(1.05, 1.05 * (cv["cv_mean_ap"] + cv["cv_std_ap"]).max())))
    ax.tick_params(axis="x", labelrotation=15)
    save(fig, "01_cv_comparison.png")

    # 2. Precision-Recall на отложенной выборке.
    precision, recall, _ = precision_recall_curve(
        predictions["actual"], predictions["probability"]
    )
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.step(recall, precision, where="post", label=f"Модель: AP = {metrics['average_precision']:.3f}")
    baseline = predictions["actual"].mean()
    ax.axhline(baseline, color="#e45756", linestyle="--", label=f"Baseline = {baseline:.3f}")
    ax.set(title="Precision-Recall на тестовой выборке", xlabel="Recall (доля)",
           ylabel="Precision (доля)", xlim=(0, 1.02), ylim=(0, 1.02))
    ax.legend()
    save(fig, "02_precision_recall.png")

    # 3. Матрица ошибок для заранее заданного порога 0.5.
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(matrix, cmap="Blues")
    ax.set_xticks([0, 1], ["Норма", "Отказ"])
    ax.set_yticks([0, 1], ["Норма", "Отказ"])
    ax.set(title="Матрица ошибок (тест, порог 0,5)", xlabel="Предсказание", ylabel="Истинный класс")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(matrix[i, j]), ha="center", va="center",
                    color="white" if matrix[i, j] > matrix.max() / 2 else "black")
    fig.colorbar(im, ax=ax, label="Количество записей, шт.")
    save(fig, "03_confusion_matrix.png")

    # 4. Сравнение качества и частоты отказов по группам Type.
    fig, ax = plt.subplots(figsize=(7, 5))
    x = np.arange(len(groups))
    ax.bar(x - 0.25, groups["ap"], width=0.25, label="AP")
    ax.bar(x, groups["recall"], width=0.25, label="Recall")
    ax.bar(x + 0.25, groups["prevalence"], width=0.25, label="Baseline AP")
    ax.set_xticks(x, groups["group"])
    ax.set(title="Качество диагностики по группам продукции (тест)",
           xlabel="Группа Type", ylabel="Значение метрики (доля)", ylim=(0, 1.05))
    ax.legend()
    save(fig, "04_group_comparison.png")
