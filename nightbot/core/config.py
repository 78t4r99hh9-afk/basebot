"""Loads config.yaml. One number, one place: code asks for a key and never has a default."""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

DEFAULT_PATH = Path(__file__).resolve().parent.parent / "config.yaml"


class ConfigError(KeyError):
    """A rule number the code asked for does not exist in config.yaml."""


@dataclass(frozen=True)
class Config:
    """Parsed rules plus the hash that every log line and decision row carries."""

    raw: dict[str, Any]
    hash: str
    path: Path

    def get(self, dotted: str) -> Any:
        """Return a value by dotted path, e.g. get("risk.risk_pct"). Missing = ConfigError."""
        node: Any = self.raw
        for part in dotted.split("."):
            if not isinstance(node, dict) or part not in node:
                raise ConfigError(f"config.yaml has no '{dotted}'")
            node = node[part]
        return node


def config_hash(data: bytes) -> str:
    """Short sha256 of the exact file bytes."""
    return hashlib.sha256(data).hexdigest()[:12]


def load(path: Path = DEFAULT_PATH) -> Config:
    """Read and parse config.yaml. Refuses a file that is not a mapping."""
    data = path.read_bytes()
    raw = yaml.safe_load(data)
    if not isinstance(raw, dict):
        raise ValueError(f"{path} is not a YAML mapping")
    return Config(raw=raw, hash=config_hash(data), path=path)


ENV_PATH = Path(__file__).resolve().parent.parent / ".env"


def env(key: str, path: Path = ENV_PATH) -> str:
    """Read one .env value (process env wins). Read fresh on every call: MODE is never cached (p14).

    Never log what this returns for API_KEY, API_SECRET or TELEGRAM_TOKEN.
    """
    if key in os.environ:
        return os.environ[key]
    if path.exists():
        for line in path.read_text().splitlines():
            name, sep, value = line.partition("=")
            if sep and name.strip() == key and not line.lstrip().startswith("#"):
                return value.strip()
    raise ConfigError(f".env has no {key}")


def has_env(key: str, path: Path = ENV_PATH) -> bool:
    """True if the key is set to something non-empty. Never returns or logs the value."""
    try:
        return bool(env(key, path))
    except ConfigError:
        return False
