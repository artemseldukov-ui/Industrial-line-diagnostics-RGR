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

