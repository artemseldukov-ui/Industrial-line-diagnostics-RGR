"""Формирование признаков и предобработка для классических моделей."""
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from .config import GROUP, NUMERIC

EXTRA = ["Temperature difference [K]", "Power [W]", "Wear torque [min Nm]"]


def add_features(df):
    df = df.copy()

    # Разность температур процесса и воздуха.
    df[EXTRA[0]] = df["Process temperature [K]"] - df["Air temperature [K]"]

    # Мощность: угловая скорость (рад/с) * крутящий момент (Н·м).
    df[EXTRA[1]] = df["Rotational speed [rpm]"] * 2 * np.pi / 60 * df["Torque [Nm]"]

    # Совместное влияние износа инструмента и крутящего момента.
    df[EXTRA[2]] = df["Tool wear [min]"] * df["Torque [Nm]"]

    return df


def make_pipeline(model, engineered=True):
    numeric = list(NUMERIC)
    steps = []

    if engineered:
        numeric += EXTRA
        steps.append(("features", FunctionTransformer(add_features, validate=False)))

    # Медианы, средние и стандартные отклонения рассчитываются при fit.
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipeline, numeric),
        ("categorical", categorical_pipeline, [GROUP]),
    ])

    steps += [("preprocess", preprocessor), ("model", model)]
    return Pipeline(steps)
