"""Model/endpoint defaults must agree across config.py, .env.example and compose."""
from __future__ import annotations

import re
from pathlib import Path

from config.config import Settings

ROOT = Path(__file__).resolve().parents[2]

# env var -> Settings field. Reranker is deliberately excluded (separate service).
CHECKED = {
    "OPENAI_BASE_URL": "openai_base_url",
    "EMBEDDING_BASE_URL": "embedding_base_url",
    "EMBEDDING_MODEL": "embedding_model",
    "EMBEDDING_DIMENSION": "embedding_dimension",
}


def _env_example() -> dict[str, str]:
    values: dict[str, str] = {}
    for line in (ROOT / ".env.example").read_text(encoding="utf-8").splitlines():
        line = line.split(" #")[0].strip()
        if line and not line.startswith("#") and "=" in line:
            key, _, value = line.partition("=")
            values[key.strip()] = value.strip()
    return values


def _compose_defaults() -> list[tuple[str, str]]:
    text = (ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    return re.findall(r"\$\{(" + "|".join(CHECKED) + r"):-([^}]*)\}", text)


def test_settings_defaults_match_env_example():
    env = _env_example()
    defaults = Settings()
    for var, field in CHECKED.items():
        assert str(getattr(defaults, field)) == env[var], var


def test_compose_defaults_match_settings():
    found = _compose_defaults()
    assert found, "no compose defaults found; regex out of date?"
    defaults = Settings()
    for var, value in found:
        assert value == str(getattr(defaults, CHECKED[var])), var
