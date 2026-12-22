"""Общие пути и простые операции с манифестами."""
import hashlib
import json
from pathlib import Path

from ..config import ROOT

ARTIFACTS = ROOT / "artifacts"
ACTIVE = ARTIFACTS / "active.json"


def sha256(path):
    # Читаем блоками: подходит и для больших файлов.
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, content):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(content, indent=2, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)


def active_release():
    if not ACTIVE.exists():
        return None
    return read_json(ACTIVE)["version"]
