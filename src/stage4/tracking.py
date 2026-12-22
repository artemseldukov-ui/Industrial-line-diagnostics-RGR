"""Регистрация фактически выполненных экспериментов в MLflow."""
import hashlib
import json
import os

import mlflow
import pandas as pd

from ..config import REPORTS

EXPERIMENT = "RGR AI4I diagnostics"


def setup_tracking():
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5000"))
    return mlflow.set_experiment(EXPERIMENT)


def import_experiments():
    experiment = setup_tracking()
    classic_path = REPORTS / "stage02_cv.csv"
    neural_path = REPORTS / "stage03_architectures.csv"

    # Реальные результаты 4 классических алгоритмов (Dummy — отдельно).
    for path, stage in [(classic_path, "stage2"), (neural_path, "stage3")]:
        table = pd.read_csv(path)
        for _, row in table.iterrows():
            name = row["model"] if stage == "stage2" else row["architecture"]
            if name == "Dummy (prior)":
                continue

            # Один и тот же импорт не дублируем при повторном запуске DAG.
            key = hashlib.sha256(path.read_bytes() + str(name).encode()).hexdigest()
            found = mlflow.search_runs(
                experiment_ids=[experiment.experiment_id],
                filter_string=f"tags.source_key = '{key}'",
                max_results=1,
            )
            if not found.empty:
                continue

            with mlflow.start_run(run_name=str(name)):
                mlflow.set_tags({"stage": stage, "source": "historical_report", "source_key": key})
                mlflow.log_param("algorithm", name)

                if stage == "stage2":
                    mlflow.log_params(json.loads(row["best_params"]))
                    mlflow.log_metric("cv_mean_ap", float(row["cv_mean_ap"]))
                    mlflow.log_metric("cv_std_ap", float(row["cv_std_ap"]))
                    for i in range(1, 6):
                        mlflow.log_metric(f"fold_{i}_ap", float(row[f"fold_{i}"]))
                else:
                    mlflow.log_params({
                        "hidden_sizes": row["hidden_sizes"],
                        "dropout": float(row["dropout"]),
                        "best_epoch": int(row["best_epoch"]),
                        "parameters": int(row["parameters"]),
                    })
                    mlflow.log_metric("validation_ap", float(row["best_val_ap"]))

    print("Фактические эксперименты этапов 2 и 3 зарегистрированы в MLflow.")


def log_validation(metadata, metrics):
    setup_tracking()
    with mlflow.start_run(run_name=f"release-{metadata['version']}"):
        mlflow.set_tags({
            "stage": "stage4",
            "candidate_version": metadata["version"],
            "gate_result": "passed" if metadata["passed"] else "failed",
            "forced_failure": str(metadata["forced_failure"]),
        })
        mlflow.log_param("model", metadata["model"])
        mlflow.log_params(metadata["best_params"])
        mlflow.log_param("criterion", metadata["criterion"])
        mlflow.log_param("reference_ap", metadata["reference_ap"])
        for name, value in metrics.items():
            mlflow.log_metric(name, float(value))
