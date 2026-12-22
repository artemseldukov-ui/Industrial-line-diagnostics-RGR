"""Разведочный анализ обучающей выборки без построения графиков."""
import pandas as pd

from ..config import FEATURES, GROUP, NUMERIC, REPORTS, TARGET


def analyze(df):
    REPORTS.mkdir(parents=True, exist_ok=True)

    # 1. Распределение классов.
    counts = df[TARGET].value_counts().reindex([0, 1], fill_value=0)

    # 2. Описательная статистика числовых признаков.
    descriptive = df[NUMERIC].describe()

    # 3. Пропуски и выбросы (по правилу IQR).
    stats = pd.DataFrame(index=FEATURES)
    stats["missing"] = df[FEATURES].isna().sum()
    stats["outliers_iqr"] = pd.Series(dtype=float)

    for col in NUMERIC:
        q1, q3 = df[col].quantile([0.25, 0.75])
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        stats.loc[col, "outliers_iqr"] = (
            (df[col] < lower) | (df[col] > upper)
        ).sum()

    # 4. Корреляция числовых признаков и целевой переменной.
    corr = df[[*NUMERIC, TARGET]].corr()

    # 5. Количество записей и доля отказов по группам L/M/H.
    groups = df.groupby(GROUP, dropna=False)[TARGET].agg(
        records="size", failures="sum", failure_rate="mean"
    )

    # 6. Вывод результатов.
    print("\n=== Разведочный анализ ===")
    print("\nРаспределение классов:\n", counts.to_string())
    print("\nОписательная статистика:\n", descriptive.round(2).to_string())
    print("\nПропуски и выбросы:\n", stats.to_string())
    print("\nКорреляции с целью:\n", corr[TARGET].round(3).to_string())
    print("\nСтатистика по группам:\n", groups.round(4).to_string())

    # 7. Сохранение таблиц.
    counts.rename("records").to_csv(REPORTS / "stage01_target.csv")
    descriptive.to_csv(REPORTS / "stage01_descriptive.csv")
    stats.to_csv(REPORTS / "stage01_quality.csv")
    corr.to_csv(REPORTS / "stage01_correlations.csv")
    groups.to_csv(REPORTS / "stage01_groups.csv")

    return stats, corr, groups
