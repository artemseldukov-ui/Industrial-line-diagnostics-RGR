"""REST API для диагностики по шести исходным признакам AI4I."""
from functools import lru_cache
import re
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from src.stage4.paths import ARTIFACTS, ACTIVE, read_json, sha256

app = FastAPI(title="AI4I — диагностика оборудования", version="1.0")


class EquipmentData(BaseModel):
    # Входные единицы измерения зафиксированы в названиях полей.
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, strict=True)
    product_type: Literal["L", "M", "H"]
    air_temperature_k: float = Field(gt=0)
    process_temperature_k: float = Field(gt=0)
    rotational_speed_rpm: float = Field(gt=0)
    torque_nm: float = Field(ge=0)
    tool_wear_min: float = Field(ge=0)


@lru_cache(maxsize=2)
def load_release(version):
    if not re.fullmatch(r"[a-f0-9]{16}", version):
        raise ValueError("Некорректный идентификатор релиза.")
    folder = ARTIFACTS / "releases" / version
    manifest = read_json(folder / "manifest.json")
    if not manifest["passed"] or sha256(folder / "model.joblib") != manifest["model_sha256"]:
        raise ValueError("Релиз не прошёл проверку.")
    return joblib.load(folder / "model.joblib"), manifest


def current_model():
    try:
        version = read_json(ACTIVE)["version"]
        model, manifest = load_release(version)
        return model, manifest
    except (OSError, ValueError, KeyError) as error:
        raise HTTPException(
            status_code=503, detail="Проверенная модель пока недоступна. Запустите DAG."
        ) from error


@app.get("/health")
def health():
    _, m = current_model()
    return {"status": "ready", "version": m["version"], "model": m["model"]}


@app.post("/predict")
def predict(data: EquipmentData):
    model, m = current_model()
    row = pd.DataFrame([{
        "Type": data.product_type,
        "Air temperature [K]": data.air_temperature_k,
        "Process temperature [K]": data.process_temperature_k,
        "Rotational speed [rpm]": data.rotational_speed_rpm,
        "Torque [Nm]": data.torque_nm,
        "Tool wear [min]": data.tool_wear_min,
    }])
    probability = float(model.predict_proba(row)[0, 1])
    failure = int(probability >= 0.5)
    return {
        "failure_probability": probability,
        "machine_failure": failure,
        "diagnosis": "отказ" if failure else "норма",
        "model": m["model"],
        "version": m["version"],
    }
