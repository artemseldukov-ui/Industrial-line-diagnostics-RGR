"""Чтение, проверка и неизменяемое разбиение данных."""
import hashlib
import json
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from ..config import DATA, DATASETS, FEATURES, GROUP, NUMERIC, TARGET, TEST_FRACTION, source_path

def read_raw():
    path = DATASETS / "ai4i2020.csv"
    return pd.read_csv(path)

def validate(raw):
    df = raw.copy()
    # В CSV исходного UCI идентификатор называется UDI; допускаем UID.
    if "UDI" not in df and "UID" in df:
        df = df.rename(columns={"UID": "UDI"})
    required = ["UDI", *FEATURES, TARGET]
    missing = set(required) - set(df.columns)
    if missing:
        raise ValueError(f"Отсутствуют обязательные столбцы: {sorted(missing)}")
    if len(df) < 10:
        raise ValueError("Недостаточно строк для разбиения")
    df["UDI"] = pd.to_numeric(df["UDI"], errors="raise")
    if (df["UDI"].isna().any() or df["UDI"].duplicated().any()
            or not np.isfinite(df["UDI"]).all()):
        raise ValueError("UDI должен быть уникальным числовым идентификатором")
    df[TARGET] = pd.to_numeric(df[TARGET], errors="raise")
    if df[TARGET].isna().any() or set(df[TARGET].unique()) != {0, 1}:
        raise ValueError("Machine failure должна содержать оба класса: 0 и 1")
    df[TARGET] = df[TARGET].astype(int)
    # Отсутствующие показания не заменяем статистиками всего датасета.
    for name in NUMERIC:
        df[name] = pd.to_numeric(df[name], errors="raise")
        if np.isinf(df[name]).any():
            raise ValueError(f"Бесконечное значение: {name}")
    df[GROUP] = df[GROUP].astype("string").str.strip()
    if not set(df[GROUP].dropna().unique()) <= {"L", "M", "H"}:
        raise ValueError("Type должен принимать значения L, M или H")
    return df.sort_values("UDI", kind="stable").reset_index(drop=True)


def split_data(df):
    train, test = train_test_split(
        df,
        test_size=TEST_FRACTION,
        shuffle=False
    )

    return train.copy(), test.copy()

def prepare():
    DATA.mkdir(parents=True, exist_ok=True)
    times = {}

    start = perf_counter()
    raw = read_raw()
    times["Чтение CSV"] = perf_counter() - start
    start = perf_counter()
    df = validate(raw)
    times["Проверка и сортировка"] = perf_counter() - start
    start = perf_counter()
    train, test = split_data(df)
    times["Разбиение"] = perf_counter() - start
    start = perf_counter()
    columns = [*FEATURES, TARGET]
    for name, part in [("train", train), ("test", test)]:
        part[columns].to_csv(DATA / f"{name}.csv", index=False)
    # Идентификаторы сохраняем отдельно для доказательства отсутствия пересечений.
    pd.DataFrame({
        "UDI": df["UDI"],
        "split": ["train"] * len(train) + ["test"] * len(test),
    }).to_csv(DATA / "split_index.csv", index=False)
    prevalence = float(test[TARGET].mean())
    manifest = {
        "source_sha256": hashlib.sha256(source_path().read_bytes()).hexdigest(),
        "raw_rows": len(raw), "raw_columns": len(raw.columns),
        "raw_exact_duplicates": int(raw.duplicated().sum()),
        "train_rows": len(train), "test_rows": len(test),
        "train_failures": int(train[TARGET].sum()), "test_failures": int(test[TARGET].sum()),
        "train_prevalence": float(train[TARGET].mean()),
        "test_prevalence": prevalence,
        "features": FEATURES, "target": TARGET,
        "primary_metric": "average_precision",
        "success_rule": "test_AP strictly greater than test_prevalence",
        "fixed_minimum_exclusive": prevalence,
        "split": "first 80% by UDI for train, last 20% for test",
        "train_last_udi": int(train["UDI"].max()),
        "test_first_udi": int(test["UDI"].min()),
    }
    (DATA / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    times["Сохранение CSV и метаданных"] = perf_counter() - start
    return train[columns].copy(), manifest, times

if __name__ == "__main__":
    _, manifest, times = prepare()
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    print(times)
