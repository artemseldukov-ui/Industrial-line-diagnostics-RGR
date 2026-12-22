"""Финальная проверка и формирование результатов четвёртого этапа."""
import mlflow
import numpy as np

from ..config import REPORTS
from .integration import test_api
from .paths import ARTIFACTS, active_release, read_json
from .tracking import setup_tracking
from .visualization import build_figures
from .reporting import create_report


def main():
    version = active_release()
    if version is None:
        raise RuntimeError("Сначала выполните успешный DAG.")
    release = read_json(ARTIFACTS / "releases" / version / "manifest.json")
    spark = read_json(REPORTS / "stage04_spark.json")
    if spark["smoke_test"] or not spark["larger_than_memory"]:
        raise RuntimeError("Нужен полный Spark-тест с объёмом больше лимита памяти.")

    # Подтверждаем, что принудительно отклонённый кандидат не стал релизом.
    failed = []
    for path in (ARTIFACTS / "candidates").glob("*/validation.json"):
        candidate = read_json(path)
        if candidate["forced_failure"] and not candidate["passed"]:
            if candidate["active_before"] == version and not (
                ARTIFACTS / "releases" / candidate["version"]
            ).exists():
                failed.append(candidate)
    if not failed:
        raise RuntimeError("Не найден эксперимент с принудительным отказом публикации.")

    dvc = read_json(REPORTS / "stage04_dvc.json")
    if dvc["version"] != version or not dvc["push_succeeded"]:
        raise RuntimeError("DVC-снимок не соответствует действующей модели.")

    tracking = setup_tracking()
    runs = mlflow.search_runs(experiment_ids=[tracking.experiment_id])
    if len(runs) < 4:
        raise RuntimeError("В MLflow должно быть зарегистрировано не менее 4 запусков.")

    api = test_api()
    build_figures(spark, api)
    create_report(release, failed[-1], spark, dvc, api, len(runs))
    print("Spark, MLflow, DVC, Airflow gate и API проверены.")
    print("Медиана ответа API:", round(float(np.median(api["latencies_ms"])), 2), "мс")
    print("Отчёт:", REPORTS / "stage04.md")


if __name__ == "__main__":
    main()
