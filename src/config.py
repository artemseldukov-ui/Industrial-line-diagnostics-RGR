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
    path = DATASETS / "ai4i2020.csv"

    if not path.is_file():
        raise FileNotFoundError(f"Датасет не найден: {path}")

    return path