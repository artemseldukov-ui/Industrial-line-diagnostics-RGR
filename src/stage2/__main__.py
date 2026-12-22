"""Точка запуска второго этапа: классическое машинное обучение."""
import hashlib
import json
from time import perf_counter

import joblib
import pandas as pd

from ..config import DATA, FEATURES, REPORTS, ROOT, SEED, TARGET
from .classical_ml import N_SPLITS, train_models, evaluate
from .classical_plots import build_figures
from .classical_report import create_report


def main():
    # 1. Берём те же выборки, что были получены на этапе 1.
    manifest = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))
    train = pd.read_csv(DATA / "train.csv")
    if len(train) != manifest["train_rows"] or int(train[TARGET].sum()) != manifest["train_failures"]:
        raise ValueError("Обучающая выборка отличается от манифеста этапа 1.")

    X_train, y_train = train[FEATURES], train[TARGET]

    # 2. Обучение и выбор лучшей модели только по кросс-валидации.
    start = perf_counter()
    name, model, cv, feature_comparison, tuning = train_models(X_train, y_train)
    training_seconds = perf_counter() - start

    # 3. Только теперь используем отложенную тестовую выборку.
    test = pd.read_csv(DATA / "test.csv")
    if len(test) != manifest["test_rows"] or int(test[TARGET].sum()) != manifest["test_failures"]:
        raise ValueError("Тестовая выборка отличается от манифеста этапа 1.")
    X_test, y_test = test[FEATURES], test[TARGET]
    metrics, groups, predictions, matrix = evaluate(model, X_test, y_test)

    # 4. Сохранение модели, результатов и параметров эксперимента.
    REPORTS.mkdir(parents=True, exist_ok=True)
    models = ROOT / "models"
    models.mkdir(parents=True, exist_ok=True)
    model_path = models / "classical.joblib"
    joblib.dump(model, model_path)

    cv.to_csv(REPORTS / "stage02_cv.csv", index=False)
    feature_comparison.to_csv(REPORTS / "stage02_features.csv", index=False)
    tuning.to_csv(REPORTS / "stage02_grid_search.csv", index=False)
    groups.to_csv(REPORTS / "stage02_groups.csv", index=False)
    pd.DataFrame([metrics]).to_csv(REPORTS / "stage02_test_metrics.csv", index=False)
    predictions.to_csv(DATA / "stage02_predictions.csv", index=False)

    experiment = {
        "model": name,
        "random_seed": SEED,
        "cv_splits": N_SPLITS,
        "cv_strategy": "TimeSeriesSplit",
        "best_params": json.loads(cv.loc[cv["model"] == name, "best_params"].iloc[0]),
        "cv_mean_ap": float(cv.loc[cv["model"] == name, "cv_mean_ap"].iloc[0]),
        "test_metrics": metrics,
        "baseline_test_ap": float(y_test.mean()),
        "criterion_minimum_exclusive": manifest["fixed_minimum_exclusive"],
        "criterion_met": bool(metrics["average_precision"] > manifest["fixed_minimum_exclusive"]),
        "training_seconds": training_seconds,
        "source_sha256": manifest["source_sha256"],
        "train_sha256": hashlib.sha256((DATA / "train.csv").read_bytes()).hexdigest(),
        "test_sha256": hashlib.sha256((DATA / "test.csv").read_bytes()).hexdigest(),
        "model_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
    }
    (REPORTS / "stage02_manifest.json").write_text(
        json.dumps(experiment, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # 5. Визуализация и черновик пояснительной записки.
    build_figures(cv, metrics, groups, predictions, matrix)
    create_report(experiment, cv, feature_comparison, groups)

    print("\n=== Итог второго этапа ===")
    print(cv[["model", "cv_mean_ap", "cv_std_ap"]].round(4).to_string(index=False))
    print("Лучшая модель по CV:", name)
    for key, value in metrics.items():
        print(f"{key}: {value:.4f}")
    print("Критерий достигнут:", experiment["criterion_met"])
    print("Модель:", model_path)
    print("Отчёт:", REPORTS / "stage02.md")


if __name__ == "__main__":
    main()
