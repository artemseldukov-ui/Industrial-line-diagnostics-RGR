"""Обучение, кросс-валидация и итоговая оценка классических моделей."""
import json

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, average_precision_score, balanced_accuracy_score,
    confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit, cross_val_score
from sklearn.tree import DecisionTreeClassifier

from ..config import GROUP, SEED
from ..features import make_pipeline

N_SPLITS = 5
N_JOBS = 2
THRESHOLD = 0.5


def train_models(X, y):
    # Разбиение по порядку исходных записей, как на первом этапе.
    cv = TimeSeriesSplit(n_splits=N_SPLITS)
    for train_idx, val_idx in cv.split(X):
        if y.iloc[train_idx].nunique() != 2 or y.iloc[val_idx].nunique() != 2:
            raise ValueError("Один из блоков CV не содержит оба класса.")

    # Базовая модель: постоянная вероятность, равная доле отказов при обучении.
    baseline = make_pipeline(DummyClassifier(strategy="prior"), engineered=False)
    baseline_scores = cross_val_score(baseline, X, y, cv=cv, scoring="average_precision")
    rows = [{
        "model": "Dummy (prior)",
        "cv_mean_ap": baseline_scores.mean(),
        "cv_std_ap": baseline_scores.std(),
        **{f"fold_{i+1}": score for i, score in enumerate(baseline_scores)},
        "best_params": "{}",
    }]
    print(f"Baseline AP (CV): {baseline_scores.mean():.4f}", flush=True)

    # Контролируемый эксперимент: меняются только признаки, модель одна и та же.
    feature_rows = []
    for engineered in [False, True]:
        pipeline = make_pipeline(
            LogisticRegression(max_iter=2000, class_weight="balanced", random_state=SEED),
            engineered=engineered,
        )
        scores = cross_val_score(pipeline, X, y, cv=cv, scoring="average_precision")
        feature_rows.append({
            "features": "Исходные + производные" if engineered else "Исходные",
            "cv_mean_ap": scores.mean(),
            "cv_std_ap": scores.std(),
            **{f"fold_{i+1}": score for i, score in enumerate(scores)},
        })

    # Четыре самостоятельных алгоритма. Dummy не входит в это число.
    experiments = {
        "Logistic Regression": (
            LogisticRegression(max_iter=2000, random_state=SEED),
            {"model__C": [0.1, 1, 10], "model__class_weight": [None, "balanced"]},
        ),
        "Decision Tree": (
            DecisionTreeClassifier(class_weight="balanced", random_state=SEED),
            {"model__max_depth": [4, 8, None], "model__min_samples_leaf": [3, 10]},
        ),
        "Random Forest": (
            RandomForestClassifier(n_estimators=100, class_weight="balanced_subsample",
                                   random_state=SEED, n_jobs=1),
            {"model__max_depth": [8, None], "model__min_samples_leaf": [1, 5]},
        ),
        "Gradient Boosting": (
            GradientBoostingClassifier(random_state=SEED),
            {"model__n_estimators": [80, 150], "model__max_depth": [2, 3]},
        ),
    }

    best_score = -np.inf
    best_name = None
    best_model = None
    search_tables = []

    for name, (model, params) in experiments.items():
        print(f"Обучение: {name}", flush=True)
        search = GridSearchCV(
            make_pipeline(model),
            param_grid=params,
            cv=cv,
            scoring="average_precision",
            n_jobs=N_JOBS,
            refit=True,
            error_score="raise",
        )
        search.fit(X, y)

        result = search.cv_results_
        i = search.best_index_
        rows.append({
            "model": name,
            "cv_mean_ap": search.best_score_,
            "cv_std_ap": result["std_test_score"][i],
            **{f"fold_{j+1}": result[f"split{j}_test_score"][i] for j in range(N_SPLITS)},
            "best_params": json.dumps(search.best_params_),
        })

        table = pd.DataFrame(result)
        table["model"] = name
        search_tables.append(table[[
            "model", "params", "mean_test_score", "std_test_score",
            "rank_test_score", *[f"split{j}_test_score" for j in range(N_SPLITS)],
        ]])

        if search.best_score_ > best_score:
            best_score = search.best_score_
            best_name = name
            best_model = search.best_estimator_

        print(f"  AP (CV): {search.best_score_:.4f}; {search.best_params_}", flush=True)

    return (
        best_name, best_model, pd.DataFrame(rows),
        pd.DataFrame(feature_rows), pd.concat(search_tables, ignore_index=True),
    )


def evaluate(model, X, y):
    # Порог 0.5 фиксирован до изучения теста; AP не зависит от этого порога.
    probability = model.predict_proba(X)[:, 1]
    prediction = (probability >= THRESHOLD).astype(int)
    matrix = confusion_matrix(y, prediction, labels=[0, 1])

    metrics = {
        "average_precision": average_precision_score(y, probability),
        "roc_auc": roc_auc_score(y, probability),
        "accuracy": accuracy_score(y, prediction),
        "balanced_accuracy": balanced_accuracy_score(y, prediction),
        "precision": precision_score(y, prediction, zero_division=0),
        "recall": recall_score(y, prediction, zero_division=0),
        "f1": f1_score(y, prediction, zero_division=0),
        "threshold": THRESHOLD,
        "tn": int(matrix[0, 0]), "fp": int(matrix[0, 1]),
        "fn": int(matrix[1, 0]), "tp": int(matrix[1, 1]),
    }
    # Отдельные группы нужны именно для сравнительной диагностики.
    predictions = pd.DataFrame({
        "group": X[GROUP].fillna("Unknown").to_numpy(),
        "actual": y.to_numpy(),
        "probability": probability,
        "prediction": prediction,
    })
    groups = []
    for group, part in predictions.groupby("group"):
        a, p = part["actual"], part["prediction"]
        both_classes = a.nunique() == 2
        groups.append({
            "group": group,
            "records": len(part),
            "failures": int(a.sum()),
            "prevalence": a.mean(),
            "ap": average_precision_score(a, part["probability"]) if both_classes else np.nan,
            "precision": precision_score(a, p, zero_division=0) if a.sum() else np.nan,
            "recall": recall_score(a, p, zero_division=0) if a.sum() else np.nan,
            "f1": f1_score(a, p, zero_division=0) if a.sum() else np.nan,
        })
    return metrics, pd.DataFrame(groups), predictions, matrix
