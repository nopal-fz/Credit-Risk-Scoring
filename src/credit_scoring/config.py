from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
SQL_DIR = ROOT / "sql"


def load_config(path: str | Path | None = None) -> dict:
    path = Path(path) if path else ROOT / "config.yaml"
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)
