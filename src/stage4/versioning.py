"""Создание DVC-снимка исходных данных и опубликованной модели."""
import shutil
import subprocess

from ..config import ROOT, REPORTS, source_path
from .paths import ARTIFACTS, active_release, read_json, sha256, write_json


def copy_file(source, destination):
    # Через временный файл, чтобы не менять существующую ссылку DVC на кэш.
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    shutil.copy2(source, temporary)
    temporary.replace(destination)


def main():
    version = active_release()
    if version is None:
        raise RuntimeError("Сначала опубликуйте проверенную модель через Airflow.")

    release = ARTIFACTS / "releases" / version
    manifest = read_json(release / "manifest.json")
    if sha256(release / "model.joblib") != manifest["model_sha256"]:
        raise RuntimeError("Модель релиза была изменена.")
    if sha256(source_path()) != manifest["source_sha256"]:
        raise RuntimeError("Исходный датасет изменился после обучения.")
    destination = ROOT / "versioned"
    destination.mkdir(parents=True, exist_ok=True)
    copy_file(source_path(), destination / "ai4i2020.csv")
    copy_file(release / "model.joblib", destination / "model.joblib")
    copy_file(release / "manifest.json", destination / "manifest.json")

    subprocess.run(["dvc", "add", "versioned"], cwd=ROOT, check=True)
    subprocess.run(["dvc", "push"], cwd=ROOT, check=True)
    write_json(REPORTS / "stage04_dvc.json", {
        "version": version,
        "source_sha256": sha256(destination / "ai4i2020.csv"),
        "model_sha256": sha256(destination / "model.joblib"),
        "pointer_sha256": sha256(ROOT / "versioned.dvc"),
        "push_succeeded": True,
    })
    print("Снимок versioned.dvc создан; данные и модель отправлены в DVC remote.")


if __name__ == "__main__":
    main()
