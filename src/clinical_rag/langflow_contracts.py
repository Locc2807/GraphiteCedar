from __future__ import annotations

from pathlib import Path

import yaml


def load_component_contracts(path: Path | None = None) -> dict:
    repo_root = Path(__file__).resolve().parents[2]
    contract_path = path or repo_root / "langflow" / "component_io_contracts.yaml"
    data = yaml.safe_load(contract_path.read_text(encoding="utf-8"))
    return data["components"]
