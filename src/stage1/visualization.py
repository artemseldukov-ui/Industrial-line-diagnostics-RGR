"""Визуализация результатов разведочного анализа."""
import matplotlib
matplotlib.use("Agg")  # Работает в VS Code без окон Tkinter.
import matplotlib.pyplot as plt
import numpy as np

from ..config import FIGURES, NUMERIC, TARGET

def save(fig, name):
    fig.savefig(FIGURES / name, dpi=160, bbox_inches="tight")
    plt.close(fig)

def build_figures(df, corr, groups):
    FIGURES.mkdir(parents=True, exist_ok=True)

    # 1. Целевая переменная.
    counts = df[TARGET].value_counts().reindex([0, 1], fill_value=0)
    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(["Норма (0)", "Отказ (1)"], counts, color=["#4878a8", "#e45756"])
    ax.bar_label(bars)
    ax.set(title="Распределение целевой переменной", ylabel="Количество записей, шт.")
    save(fig, "01_target.png")

    # 2. Распределения датчиков по классам (плотность, а не количество).
    fig, axes = plt.subplots(2, 3, figsize=(13, 7), constrained_layout=True)
    for ax, col in zip(axes.flat, NUMERIC):
        values = df[col].dropna()
        bins = np.histogram_bin_edges(values, bins=25)
        for label, color in [(0, "#4878a8"), (1, "#e45756")]:
            sample = df.loc[df[TARGET] == label, col].dropna()
            if len(sample):
                ax.hist(sample, bins=bins, density=True, alpha=.48,
                        label=f"Класс {label}", color=color)
        ax.set(xlabel=col, ylabel="Плотность, 1/ед. признака")
        ax.legend()
    axes.flat[-1].axis("off")
    save(fig, "02_distributions.png")

    # 3. Корреляции числовых признаков и бинарной цели.
    fig, ax = plt.subplots(figsize=(9, 7), constrained_layout=True)
    im = ax.imshow(corr, vmin=-1, vmax=1, cmap="coolwarm")
    ax.set_xticks(range(len(corr)), corr.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(corr)), corr.index)
    for i in range(len(corr)):
        for j in range(len(corr)):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center",
                    va="center", color="white" if abs(corr.iloc[i, j]) > .65 else "black")
    fig.colorbar(im, ax=ax, label="Коэффициент корреляции Пирсона")
    save(fig, "03_correlations.png")

    # 4. Сравнение групп продукции: доля отказов, а не абсолютное число.
    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(groups.index.astype(str), groups["failure_rate"] * 100, color="#4878a8")
    ax.bar_label(bars, fmt="%.2f%%")
    ax.set(title="Частота отказов по группам продукции", xlabel="Группа Type",
           ylabel="Доля отказов, %")
    save(fig, "04_groups.png")

    # 5. Схема конвейера подготовки.
    fig, ax = plt.subplots(figsize=(12, 3))
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    labels = ["Исходный CSV", "Проверка\nсхемы и типов", "Разбиение\nпо UDI",
              "Исключение ID\nи признаков утечки", "Train / Test\n+ метаданные"]
    xs = np.linspace(.10, .90, len(labels))
    for x, label in zip(xs, labels):
        ax.text(x, .5, label, ha="center", va="center", fontsize=10,
                bbox=dict(boxstyle="round,pad=.5", fc="#edf4fb", ec="#4878a8"))
    for a, b in zip(xs[:-1], xs[1:]):
        ax.annotate("", xy=(b-.085, .5), xytext=(a+.085, .5),
                    arrowprops=dict(arrowstyle="->", color="#333"))
    save(fig, "05_pipeline.png")
