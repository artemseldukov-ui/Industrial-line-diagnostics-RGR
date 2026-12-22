"""Точка запуска третьего этапа."""
import hashlib
import json
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split

from ..config import DATA, FEATURES, GROUP, REPORTS, ROOT, SEED, TARGET
from ..features import make_pipeline
from .neural_net import (
    ARCHITECTURES, BATCH_SIZE, LEARNING_RATE, MAX_EPOCHS, PATIENCE,
    build_model, compare_architectures, fit_final, predict_probabilities, set_seed,
)
from .evaluation import evaluate, compare_groups
from .visualization import build_figures
from .reporting import create_report


def main():
    set_seed()
    # 1. Используем те же самые файлы, сверяя их с манифестом этапа 2.
    previous = json.loads((REPORTS / "stage02_manifest.json").read_text(encoding="utf-8"))
    train_path = DATA / "train.csv"
    test_path = DATA / "test.csv"

    for path, key in [(train_path, "train_sha256"), (test_path, "test_sha256")]:
        actual_hash = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual_hash != previous[key]:
            raise ValueError(f"{path.name} изменился после этапа 2. Сравнение некорректно.")

    train = pd.read_csv(train_path)
    X, y = train[FEATURES], train[TARGET]

    # 2. Отделяем последние 20% обучающей выборки для выбора архитектуры.
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, shuffle=False
    )
    if y_train.nunique() != 2 or y_val.nunique() != 2:
        raise ValueError("В train и validation должны присутствовать оба класса.")

    # Используем тот же конвейер предобработки, но без классической модели.
    preprocessor = make_pipeline(None)[:-1]
    X_train_tensor = torch.tensor(preprocessor.fit_transform(X_train), dtype=torch.float32)
    X_val_tensor = torch.tensor(preprocessor.transform(X_val), dtype=torch.float32)
    y_train_tensor = torch.tensor(y_train.to_numpy(), dtype=torch.float32)
    y_val_tensor = torch.tensor(y_val.to_numpy(), dtype=torch.float32)

    # 3. Сравниваем архитектуры, используя только train / validation.
    start = perf_counter()
    best, experiments, history = compare_architectures(
        X_train_tensor, y_train_tensor, X_val_tensor, y_val_tensor
    )
    best_name = str(best["architecture"])
    best_epoch = int(best["best_epoch"])
    print(f"\nВыбрана архитектура: {best_name}; эпох: {best_epoch}")

    # 4. Обучаем выбранную архитектуру заново на всей обучающей выборке.
    final_preprocessor = make_pipeline(None)[:-1]
    X_all = torch.tensor(final_preprocessor.fit_transform(X), dtype=torch.float32)
    y_all = torch.tensor(y.to_numpy(), dtype=torch.float32)
    model = fit_final(X_all, y_all, best_name, best_epoch)
    training_seconds = perf_counter() - start

    # 5. Только после выбора архитектуры оцениваем тест.
    test = pd.read_csv(test_path)
    y_test = test[TARGET].to_numpy()
    X_test = torch.tensor(final_preprocessor.transform(test[FEATURES]), dtype=torch.float32)
    neural_probability = predict_probabilities(model, X_test)

    classical = pd.read_csv(DATA / "stage02_predictions.csv")
    if len(classical) != len(test) or not np.array_equal(classical["actual"], y_test):
        raise ValueError("Предсказания этапа 2 не соответствуют текущему тесту.")

    classical_probability = classical["probability"].to_numpy()
    classical_metrics = evaluate(y_test, classical_probability)
    if not np.isclose(classical_metrics["average_precision"],
                      previous["test_metrics"]["average_precision"]):
        raise ValueError("Предсказания классической модели не соответствуют манифесту.")

    neural_metrics = evaluate(y_test, neural_probability)
    comparison = pd.DataFrame([
        {"model": previous["model"], **classical_metrics},
        {"model": best_name, **neural_metrics},
    ])
    predictions = pd.DataFrame({
        "group": test[GROUP].fillna("Unknown"),
        "actual": y_test,
        "classical_probability": classical_probability,
        "neural_probability": neural_probability,
        "neural_prediction": (neural_probability >= 0.5).astype(int),
    })
    groups = compare_groups(predictions)

    # 6. Сохраняем веса, архитектуру и предобработку для будущего сервиса.
    models = ROOT / "models"
    models.mkdir(parents=True, exist_ok=True)
    hidden, dropout = ARCHITECTURES[best_name]
    checkpoint = {
        "input_dim": X_all.shape[1],
        "hidden_sizes": hidden,
        "dropout": dropout,
        "state_dict": model.state_dict(),
    }
    torch.save(checkpoint, models / "neural.pt")
    joblib.dump(final_preprocessor, models / "neural_preprocessor.joblib")

    # Проверка, что сохранённая модель восстанавливается корректно.
    restored = torch.load(models / "neural.pt", map_location="cpu", weights_only=True)
    restored_model = build_model(restored["input_dim"], restored["hidden_sizes"], restored["dropout"])
    restored_model.load_state_dict(restored["state_dict"])
    restored_preprocessor = joblib.load(models / "neural_preprocessor.joblib")
    restored_X = torch.tensor(restored_preprocessor.transform(test[FEATURES]), dtype=torch.float32)
    np.testing.assert_allclose(
        neural_probability, predict_probabilities(restored_model, restored_X), atol=1e-6
    )

    # 7. Сохранение результатов.
    REPORTS.mkdir(parents=True, exist_ok=True)
    experiments.to_csv(REPORTS / "stage03_architectures.csv", index=False)
    history.to_csv(REPORTS / "stage03_history.csv", index=False)
    comparison.to_csv(REPORTS / "stage03_comparison.csv", index=False)
    groups.to_csv(REPORTS / "stage03_groups.csv", index=False)
    predictions.to_csv(DATA / "stage03_predictions.csv", index=False)

    manifest = {
        "architecture": best_name,
        "hidden_sizes": hidden,
        "dropout": dropout,
        "input_dim": X_all.shape[1],
        "epochs": best_epoch,
        "best_val_ap": float(best["best_val_ap"]),
        "random_seed": SEED,
        "torch_version": str(torch.__version__),
        "device": "cpu",
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "max_epochs": MAX_EPOCHS,
        "patience": PATIENCE,
        "validation_rows": len(X_val),
        "experiment_train_rows": len(X_train),
        "final_train_rows": len(X),
        "test_rows": len(test),
        "classical_model": previous["model"],
        "classical_metrics": classical_metrics,
        "neural_metrics": neural_metrics,
        "best_test_ap_difference": neural_metrics["average_precision"] - classical_metrics["average_precision"],
        "criterion_minimum_exclusive": previous["criterion_minimum_exclusive"],
        "criterion_met": neural_metrics["average_precision"] > previous["criterion_minimum_exclusive"],
        "training_seconds": training_seconds,
        "train_sha256": previous["train_sha256"],
        "test_sha256": previous["test_sha256"],
        "source_sha256": previous["source_sha256"],
        "model_sha256": hashlib.sha256((models / "neural.pt").read_bytes()).hexdigest(),
        "preprocessor_sha256": hashlib.sha256((models / "neural_preprocessor.joblib").read_bytes()).hexdigest(),
    }
    (REPORTS / "stage03_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # 8. Графики и пояснительная записка.
    build_figures(experiments, history, best_name, comparison, predictions, groups)
    create_report(manifest, experiments, history, comparison, groups)

    print("\n=== Итог третьего этапа ===")
    print(experiments[["architecture", "best_val_ap", "best_epoch"]].to_string(index=False))
    print(comparison[["model", "average_precision", "precision", "recall", "f1"]].round(4).to_string(index=False))
    print("Критерий достигнут:", manifest["criterion_met"])
    print("Модель и предобработка успешно восстановлены из файлов.")
    print("Отчёт:", REPORTS / "stage03.md")


if __name__ == "__main__":
    main()
