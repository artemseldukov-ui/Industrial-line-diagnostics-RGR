"""Проверяем реальный HTTP-сервис и фиксируем время ответа."""
import os
from time import perf_counter

import pandas as pd
import requests

from ..config import DATA, REPORTS
from .paths import write_json


def test_api():
    base = os.environ.get("API_URL", "http://127.0.0.1:8000")
    row = pd.read_csv(DATA / "test.csv").iloc[0]
    payload = {
        "product_type": str(row["Type"]),
        "air_temperature_k": float(row["Air temperature [K]"]),
        "process_temperature_k": float(row["Process temperature [K]"]),
        "rotational_speed_rpm": float(row["Rotational speed [rpm]"]),
        "torque_nm": float(row["Torque [Nm]"]),
        "tool_wear_min": float(row["Tool wear [min]"]),
    }
    session = requests.Session()
    response = session.get(base + "/health", timeout=10)
    response.raise_for_status()
    health = response.json()

    # Один прогрев и 30 реальных HTTP-запросов.
    response = session.post(base + "/predict", json=payload, timeout=10)
    response.raise_for_status()
    latencies = []
    for _ in range(30):
        start = perf_counter()
        response = session.post(base + "/predict", json=payload, timeout=10)
        latency = (perf_counter() - start) * 1000
        response.raise_for_status()
        result = response.json()
        assert 0.0 <= result["failure_probability"] <= 1.0
        assert result["machine_failure"] in (0, 1)
        assert result["version"] == health["version"]
        latencies.append(latency)

    invalid = session.post(base + "/predict", json={**payload, "product_type": "X"}, timeout=10)
    if invalid.status_code != 422:
        raise RuntimeError("API не отклонил некорректный запрос.")
    evidence = {
        "version": health["version"],
        "health": health,
        "example_request": payload,
        "example_response": result,
        "valid_status": response.status_code,
        "invalid_status": invalid.status_code,
        "invalid_body": invalid.json(),
        "latencies_ms": latencies,
    }
    write_json(REPORTS / "stage04_api.json", evidence)
    print("API: корректный запрос HTTP 200; некорректный HTTP 422.")
    return evidence
