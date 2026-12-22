"""Общие настройки, используемые на всех этапах РГР."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATASETS = ROOT / "datasets"
DATA = ROOT / "data"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures" / "stage01"
SEED = 42
TEST_FRACTION = 0.20

TARGET = "Machine failure"
GROUP = "Type"
NUMERIC = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]
FEATURES = [GROUP, *NUMERIC]
LEAKAGE = ["TWF", "HDF", "PWF", "OSF", "RNF"]

def source_path():
    """Находим исходный CSV однозначно; SECOM не рассматриваем."""
    candidates = [
        DATASETS / "ai4i2020.csv",
        DATASETS / "ai4i2020",
        DATASETS / "ai4i2020" / "ai4i2020.csv",
    ]
    found = [p for p in candidates if p.is_file()]
    if len(found) != 1:
        raise FileNotFoundError(
            f"Нужна ровно одна копия ai4i2020.csv в {DATASETS}. Найдено: {found}"
        )
    return found[0]
