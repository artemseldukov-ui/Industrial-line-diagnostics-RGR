"""Задачи Airflow: проверка данных, учёт экспериментов, обучение, проверка и публикация."""
import argparse
import hashlib
import os
import shutil
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import average_precision_score, precision_score, recall_score, f1_score

from ..config import DATA, FEATURES, REPORTS, SEED, TARGET
from ..features import make_pipeline
from .paths import ARTIFACTS, ACTIVE, active_release, read_json, sha256, write_json

# Допустимое техническое отклонение от AP этапа 2 при повторном обучении.
MAX_AP_DROP = 0.01


def run_id():
    return os.environ.get("RGR_RUN_ID", "manual_demo")


def candidate_folder():
    # Уникальная папка на запуск DAG; run_id не используется как путь напрямую.
    version = hashlib.sha256(run_id().encode()).hexdigest()[:16]
    path = ARTIFACTS / "candidates" / version
    path.mkdir(parents=True, exist_ok=True)
    return version, path


def check_data():
    m = read_json(REPORTS / "stage02_manifest.json")
    for filename, key in [("train.csv", "train_sha256"), ("test.csv", "test_sha256")]:
        path = DATA / filename
        if sha256(path) != m[key]:
            raise ValueError(f"{filename} не соответствует результатам этапа 2.")
        df = pd.read_csv(path)
        if not set([*FEATURES, TARGET]).issubset(df.columns):
            raise ValueError(f"В {filename} отсутствуют обязательные столбцы.")
        if set(df[TARGET].unique()) != {0, 1}:
            raise ValueError(f"В {filename} отсутствует один из классов.")
    print("Структура и хеши train/test подтверждены.")
    return m


def train_candidate():
    reference = check_data()
    version, folder = candidate_folder()

    # При повторном обучении прежняя проверка недействительна.
    (folder / "validation.json").unlink(missing_ok=True)

    experiments = {
        "Logistic Regression": LogisticRegression(max_iter=2000, random_state=SEED),
        "Decision Tree": DecisionTreeClassifier(class_weight="balanced", random_state=SEED),
        "Random Forest": RandomForestClassifier(
            n_estimators=100, class_weight="balanced_subsample", random_state=SEED, n_jobs=1
        ),
        "Gradient Boosting": GradientBoostingClassifier(random_state=SEED),
    }
    name = reference["model"]
    if name not in experiments:
        raise ValueError(f"Неизвестная модель из этапа 2: {name}")

    train = pd.read_csv(DATA / "train.csv")
    model = make_pipeline(experiments[name])
    model.set_params(**reference["best_params"])
    start = perf_counter()
    model.fit(train[FEATURES], train[TARGET])
    joblib.dump(model, folder / "model.joblib")

    write_json(folder / "training.json", {
        "version": version,
        "run_id": run_id(),
        "model": name,
        "best_params": reference["best_params"],
        "train_sha256": reference["train_sha256"],
        "test_sha256": reference["test_sha256"],
        "source_sha256": reference["source_sha256"],
        "model_sha256": sha256(folder / "model.joblib"),
        "training_seconds": perf_counter() - start,
    })
    print("Кандидат обучен:", name, version)


def validate_candidate():
    from .tracking import log_validation

    reference = check_data()
    version, folder = candidate_folder()
    metadata = read_json(folder / "training.json")
    (folder / "validation.json").unlink(missing_ok=True)

    if sha256(folder / "model.joblib") != metadata["model_sha256"]:
        raise ValueError("Хеш обученной модели не совпадает.")

    test = pd.read_csv(DATA / "test.csv")
    model = joblib.load(folder / "model.joblib")  # Только собственная локальная модель.
    probabilities = model.predict_proba(test[FEATURES])[:, 1]
    if not np.isfinite(probabilities).all() or not ((probabilities >= 0) & (probabilities <= 1)).all():
        raise ValueError("Некорректные вероятности модели.")
    y = test[TARGET]
    prediction = probabilities >= 0.5
    metrics = {
        "average_precision": float(average_precision_score(y, probabilities)),
        "precision": float(precision_score(y, prediction, zero_division=0)),
        "recall": float(recall_score(y, prediction, zero_division=0)),
        "f1": float(f1_score(y, prediction, zero_division=0)),
    }
    criterion = float(reference["criterion_minimum_exclusive"])
    reference_ap = float(reference["test_metrics"]["average_precision"])
    forced = os.environ.get("RGR_FORCE_FAILURE", "false").lower() in {"true", "1", "yes"}
    passed = metrics["average_precision"] > criterion and (
        metrics["average_precision"] >= reference_ap - MAX_AP_DROP
    ) and not forced

    validation = {
        **metadata,
        "metrics": metrics,
        "criterion": criterion,
        "reference_ap": reference_ap,
        "max_ap_drop": MAX_AP_DROP,
        "forced_failure": forced,
        "passed": bool(passed),
        "active_before": active_release(),
    }

    # Эксперимент отражает реальный результат, даже если проверка не пройдена.
    log_validation(validation, metrics)
    write_json(folder / "validation.json", validation)
    if not passed:
        raise RuntimeError("Кандидат не прошёл проверку. Публикация запрещена.")
    print("Проверка пройдена:", metrics)


def publish_candidate():
    version, folder = candidate_folder()
    validation = read_json(folder / "validation.json")

    # Независимая повторная проверка: даже ручной запуск publish не обходит gate.
    if not validation["passed"] or validation["version"] != version:
        raise RuntimeError("Нет успешной проверки данного кандидата.")
    if sha256(folder / "model.joblib") != validation["model_sha256"]:
        raise RuntimeError("После проверки файл модели изменён.")

    release = ARTIFACTS / "releases" / version
    if release.exists():
        previous = read_json(release / "manifest.json")
        if (previous != validation or
                sha256(release / "model.joblib") != validation["model_sha256"]):
            raise RuntimeError("Нельзя перезаписать уже существующую версию релиза.")
    else:
        release.mkdir(parents=True)
        shutil.copy2(folder / "model.joblib", release / "model.joblib")
        write_json(release / "manifest.json", validation)

    # Сервис видит новый указатель только после сохранения всех файлов релиза.
    write_json(ACTIVE, {"version": version})
    print("Опубликована проверенная модель:", version)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=["check", "track", "train", "validate", "publish"])
    args = parser.parse_args()
    if args.task == "check":
        check_data()
    elif args.task == "track":
        from .tracking import import_experiments
        import_experiments()
    elif args.task == "train":
        train_candidate()
    elif args.task == "validate":
        validate_candidate()
    elif args.task == "publish":
        publish_candidate()


if __name__ == "__main__":
    main()
