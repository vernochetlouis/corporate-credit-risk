"""Generic helpers (safe division, IO, etc.)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd


def safe_div(numerator, denominator):
    """Element-wise division that returns NaN on division by 0 / by NaN.

    Works on scalars, numpy arrays and pandas Series.
    """
    num = np.asarray(numerator, dtype="float64")
    den = np.asarray(denominator, dtype="float64")
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(
            (den == 0) | np.isnan(den) | np.isnan(num),
            np.nan,
            num / np.where(den == 0, 1.0, den),
        )
    # Preserve Series index when applicable.
    if isinstance(numerator, pd.Series):
        return pd.Series(out, index=numerator.index, name=numerator.name)
    if isinstance(denominator, pd.Series):
        return pd.Series(out, index=denominator.index, name=denominator.name)
    if out.shape == ():
        return float(out)
    return out


def write_parquet(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)


def read_parquet_if_exists(path: Path) -> pd.DataFrame | None:
    if path.is_file():
        return pd.read_parquet(path)
    return None


def write_json(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, default=_json_default)


def _json_default(obj: Any) -> Any:
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.ndarray,)):
        return obj.tolist()
    if isinstance(obj, (pd.Timestamp,)):
        return obj.isoformat()
    raise TypeError(f"Object of type {type(obj)!r} is not JSON serialisable")


def chunked(seq: Iterable, size: int) -> Iterable[list]:
    chunk: list = []
    for item in seq:
        chunk.append(item)
        if len(chunk) >= size:
            yield chunk
            chunk = []
    if chunk:
        yield chunk
