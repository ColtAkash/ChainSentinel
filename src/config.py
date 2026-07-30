"""Centralised configuration loading.

All scripts import :func:`load_config` so that every experiment reads the same
YAML file. Paths in the config are relative to the project root and are resolved
to absolute paths here, which keeps scripts runnable from any working directory.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Config(dict):
    """Dict with attribute access, so ``cfg.train.lr`` works as well as indexing."""

    def __getattr__(self, name: str) -> Any:
        try:
            value = self[name]
        except KeyError as exc:  # pragma: no cover - defensive
            raise AttributeError(name) from exc
        return Config(value) if isinstance(value, dict) else value

    def __setattr__(self, name: str, value: Any) -> None:  # pragma: no cover
        self[name] = value


def load_config(path: str | Path | None = None) -> Config:
    """Load ``config.yaml`` and resolve all configured paths to absolute paths."""
    cfg_path = Path(path) if path is not None else PROJECT_ROOT / "config.yaml"
    with open(cfg_path, "r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)

    raw["paths"] = {k: str(PROJECT_ROOT / v) for k, v in raw["paths"].items()}
    raw["project_root"] = str(PROJECT_ROOT)
    return Config(raw)


def results_path(cfg: Config, *parts: str) -> Path:
    """Build a path under ``results/`` and make sure the parent directory exists."""
    path = Path(cfg.paths["results_dir"]).joinpath(*parts)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path
