import os
import re
import yaml
from pathlib import Path
from typing import Any
from dotenv import load_dotenv

load_dotenv()

PROJECT_ROOT = Path(__file__).parent.parent


def _resolve_env(value: str) -> str:
    """Resolve ${VAR} placeholders in config values."""
    if not isinstance(value, str):
        return value
    pattern = re.compile(r"\$\{(\w+)\}")
    matches = pattern.findall(value)
    for var in matches:
        env_val = os.environ.get(var, "")
        value = value.replace(f"${{{var}}}", env_val)
    return value


class _Config:
    def __init__(self, data: dict[str, Any]):
        for key, value in data.items():
            if isinstance(value, dict):
                value = _Config(value)
            elif isinstance(value, str):
                value = _resolve_env(value)
            elif isinstance(value, list):
                value = [_resolve_env(v) if isinstance(v, str) else v for v in value]
            object.__setattr__(self, key, value)

    def __getattr__(self, name: str) -> Any:
        return None

    def get(self, name: str, default: Any = None) -> Any:
        return getattr(self, name, default)


def load_config(path: str | Path = None) -> _Config:
    if path is None:
        path = PROJECT_ROOT / "config.yaml"
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return _Config(data)
