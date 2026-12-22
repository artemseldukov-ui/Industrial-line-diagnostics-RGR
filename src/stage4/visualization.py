"""Графики промышленного этапа."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ..config import REPORTS

FIGURES = REPORTS / "figures" / "stage04"


def save(fig, name):
    fig.savefig(FIGURES / name, dpi=160, bbox_inches="tight")
    plt.close(fig)


def build_figures(spark, api):
    FIGURES.mkdir(parents=True, exist_ok=True)

    # 1. Последовательность задач Airflow и публикации.
    fig, ax = plt.subplots(figsize=(13, 4))
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    labels = ["Проверка данных", "MLflow\nэксперименты", "Обучение\nкандидата",
              "Проверка\nкачества", "Публикация\nмодели", "REST API"]
    xs = np.linspace(.09, .91, len(labels))
    for x, label in zip(xs, labels):
        ax.text(x, .65, label, ha="center", va="center", fontsize=9,
                bbox=dict(boxstyle="round,pad=.5", fc="#edf4fb", ec="#4878a8"))
    for a, b in zip(xs[:-1], xs[1:]):
        ax.annotate("", xy=(b-.07, .65), xytext=(a+.07, .65),
                    arrowprops=dict(arrowstyle="->", color="#333"))
    ax.annotate("Ошибка → публикация запрещена", xy=(xs[3], .53), xytext=(xs[3], .21),
                ha="center", color="#b91c1c",
                arrowprops=dict(arrowstyle="<-", color="#b91c1c"))
    ax.text(.5, .95, "Конвейер диагностики под управлением Airflow", ha="center", fontsize=14)
    save(fig, "01_pipeline.png")

    # 2. Зависимость времени обработки от размера входных данных.
    sizes = [x["bytes"] / 1024 ** 2 for x in spark["measurements"]]
    seconds = [x["seconds"] for x in spark["measurements"]]
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(sizes, seconds, "o-", color="#4878a8")
    ax.axvline(spark["memory_limit_bytes"] / 1024 ** 2, linestyle="--",
               color="#e45756", label="Лимит памяти контейнера")
    ax.set(title="Время обработки данных PySpark", xlabel="Размер CSV, MiB",
           ylabel="Время, с")
    ax.grid(alpha=.2)
    ax.legend()
    save(fig, "02_spark_scaling.png")

    # 3. Реальные измерения HTTP-запросов к API.
    fig, ax = plt.subplots(figsize=(7, 5))
    latency = api["latencies_ms"]
    ax.hist(latency, bins=12, color="#4878a8", edgecolor="white")
    ax.axvline(np.median(latency), color="#e45756", linestyle="--", label="Медиана")
    ax.set(title="Время ответа REST API (30 запросов)", xlabel="Задержка, мс",
           ylabel="Количество запросов, шт.")
    ax.legend()
    save(fig, "03_api_latency.png")
