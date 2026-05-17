"""Configuration loading and path resolution.

This module is the single place where the project root is detected and where
YAML config files are parsed. Every other module imports the helpers from here
so that nothing is ever hard-coded.

Project root discovery rule: walk up from this file until a directory
containing both ``config/`` and ``corporate_risk/`` is found. That makes the
package import-safe whether you run scripts from the project root, a notebook,
or a freshly cloned copy of the repo.
"""

from __future__ import annotations

import logging
import logging.config
import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict

import yaml


# --------------------------------------------------------------------------- #
# Path helpers
# --------------------------------------------------------------------------- #

@lru_cache(maxsize=1)
def project_root() -> Path:
    """Return the absolute path of the project root."""
    here = Path(__file__).resolve()
    for candidate in [here, *here.parents]:
        if (candidate / "config").is_dir() and (candidate / "corporate_risk").is_dir():
            return candidate
    raise RuntimeError(
        "Could not locate project root from %s. Expected to find both a "
        "config/ and a corporate_risk/ directory."
        % here
    )


def resolve_path(relative: str | os.PathLike[str]) -> Path:
    """Resolve a path expressed relative to the project root."""
    p = Path(relative)
    if p.is_absolute():
        return p
    return (project_root() / p).resolve()


# --------------------------------------------------------------------------- #
# YAML loading
# --------------------------------------------------------------------------- #

def _load_yaml(path: Path) -> Dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Config file not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"YAML file {path} does not contain a mapping at the top level.")
    return data


@lru_cache(maxsize=1)
def settings() -> Dict[str, Any]:
    """Global path / logging settings."""
    return _load_yaml(project_root() / "config" / "settings.yml")


@lru_cache(maxsize=1)
def companies_config() -> Dict[str, Any]:
    return _load_yaml(project_root() / "config" / "companies.yml")


@lru_cache(maxsize=1)
def xbrl_concepts() -> Dict[str, Any]:
    return _load_yaml(project_root() / "config" / "xbrl_concepts.yml")


@lru_cache(maxsize=1)
def scoring_rules() -> Dict[str, Any]:
    rules = _load_yaml(project_root() / "config" / "scoring_rules.yml")
    _validate_scoring_rules(rules)
    return rules


@lru_cache(maxsize=1)
def fred_config() -> Dict[str, Any]:
    return _load_yaml(project_root() / "config" / "fred_series.yml")


def _validate_scoring_rules(rules: Dict[str, Any]) -> None:
    if "blocks" not in rules:
        raise ValueError("scoring_rules.yml is missing the 'blocks' section.")
    total = 0.0
    for name, block in rules["blocks"].items():
        if "weight" not in block:
            raise ValueError(f"Block '{name}' has no weight.")
        total += float(block["weight"])
        comp_total = 0.0
        for cname, comp in block.get("components", {}).items():
            comp_total += float(comp.get("weight", 0))
            direction = comp.get("direction", "higher_is_worse")
            if direction == "binary":
                continue
            thr = comp.get("thresholds", [])
            scs = comp.get("scores", [])
            if not isinstance(scs, list):
                continue
            if len(thr) != len(scs):
                raise ValueError(
                    f"Component '{cname}' in block '{name}': thresholds and "
                    f"scores must have the same length (got {len(thr)} vs {len(scs)})."
                )
            if any(thr[i] > thr[i + 1] for i in range(len(thr) - 1)):
                raise ValueError(
                    f"Component '{cname}' in block '{name}': thresholds must be "
                    "monotonically non-decreasing."
                )
        if not 0.999 <= comp_total <= 1.001:
            raise ValueError(
                f"Component weights in block '{name}' sum to {comp_total:.4f} "
                f"instead of 1.0."
            )
    if not 0.999 <= total <= 1.001:
        raise ValueError(
            f"Block weights sum to {total:.4f} instead of 1.0 in scoring_rules.yml."
        )


# --------------------------------------------------------------------------- #
# Path accessors
# --------------------------------------------------------------------------- #

def path(key: str, *, create: bool = True) -> Path:
    """Return a directory path declared under ``paths:`` in settings.yml.

    Set ``create=False`` for read-only callers (e.g. Streamlit pages) so
    no directory is materialised as a side-effect.
    """
    paths_cfg = settings().get("paths", {})
    if key not in paths_cfg:
        raise KeyError(f"Unknown path key '{key}'. Known: {list(paths_cfg)}")
    p = resolve_path(paths_cfg[key])
    if create:
        p.mkdir(parents=True, exist_ok=True)
    return p


def artifact(key: str, *, create: bool = True) -> Path:
    """Return a file path declared under ``artifacts:`` in settings.yml.

    Set ``create=False`` for read-only callers (e.g. Streamlit pages) so
    the parent directory is not created as a side-effect.
    """
    arts = settings().get("artifacts", {})
    if key not in arts:
        raise KeyError(f"Unknown artifact key '{key}'. Known: {list(arts)}")
    p = resolve_path(arts[key])
    if create:
        p.parent.mkdir(parents=True, exist_ok=True)
    return p


# --------------------------------------------------------------------------- #
# Logging
# --------------------------------------------------------------------------- #

_LOGGER_CONFIGURED = False


def get_logger(name: str) -> logging.Logger:
    """Get a logger configured with the format declared in settings.yml.

    The first call sets up the global logging handlers; subsequent calls
    simply return a named logger.
    """
    global _LOGGER_CONFIGURED
    if not _LOGGER_CONFIGURED:
        cfg = settings().get("logging", {})
        level = getattr(logging, cfg.get("level", "INFO").upper(), logging.INFO)
        fmt = cfg.get("format", "%(asctime)s | %(levelname)s | %(name)s | %(message)s")
        handlers: list[logging.Handler] = [logging.StreamHandler()]
        log_file = cfg.get("file")
        if log_file:
            log_path = resolve_path(log_file)
            log_path.parent.mkdir(parents=True, exist_ok=True)
            handlers.append(logging.FileHandler(log_path, encoding="utf-8"))
        logging.basicConfig(level=level, format=fmt, handlers=handlers, force=True)
        _LOGGER_CONFIGURED = True
    return logging.getLogger(name)
