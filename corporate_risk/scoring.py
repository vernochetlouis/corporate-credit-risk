"""Explainable risk scoring engine.

The scoring rules live in ``config/scoring_rules.yml``. For each company-year
we compute:

* one sub-score per component (in [0, 100], higher == worse)
* one block score per block (weighted average of components)
* a global ``risk_score`` (weighted average of blocks)
* the matching ``risk_band``
* contribution columns of the form ``contrib_<block>`` so that the dashboard
  can visualise where the score comes from.

The piecewise-linear mapping from a raw ratio value to a sub-score is robust
to NaNs (missing component -> neutral 50, per the ``missing_value_policy``).
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

from .config import artifact, get_logger, scoring_rules

_LOG = get_logger(__name__)


# --------------------------------------------------------------------------- #
# Piecewise linear mapping
# --------------------------------------------------------------------------- #

def _piecewise_score(
    value: float,
    thresholds: List[float],
    scores: List[float],
) -> float:
    """Map ``value`` to a sub-score via piecewise linear interpolation.

    Convention: ``len(thresholds) == len(scores)``. Each pair
    ``(thresholds[i], scores[i])`` defines a breakpoint. Values below
    ``thresholds[0]`` clamp to ``scores[0]``; values above
    ``thresholds[-1]`` clamp to ``scores[-1]``; in between, linear
    interpolation applies between adjacent breakpoints. The function is
    therefore continuous over the entire real line.
    """
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return float("nan")
    if not thresholds:
        return float(scores[0]) if scores else float("nan")
    if len(thresholds) != len(scores):
        raise ValueError(
            f"thresholds and scores must have the same length "
            f"(got {len(thresholds)} vs {len(scores)})"
        )
    if value <= thresholds[0]:
        return float(scores[0])
    if value >= thresholds[-1]:
        return float(scores[-1])
    for i in range(len(thresholds) - 1):
        lo, hi = thresholds[i], thresholds[i + 1]
        if lo <= value <= hi:
            s_lo, s_hi = scores[i], scores[i + 1]
            if hi == lo:
                return float(s_lo)
            frac = (value - lo) / (hi - lo)
            return float(s_lo + frac * (s_hi - s_lo))
    return float(scores[-1])


def _component_score(value: float, comp_cfg: Dict[str, Any]) -> float:
    direction = comp_cfg.get("direction", "higher_is_worse")
    if direction == "binary":
        mapping = comp_cfg.get("scores", {})
        if value is None or (isinstance(value, float) and np.isnan(value)):
            return float("nan")
        # Accept 0/1, True/False keys.
        truthy = bool(value)
        # YAML may load keys as bool, int, or str.
        for k, v in mapping.items():
            if (isinstance(k, bool) and k == truthy) or \
               (isinstance(k, int) and bool(k) == truthy) or \
               (isinstance(k, str) and k.lower() in {"true", "1"} and truthy) or \
               (isinstance(k, str) and k.lower() in {"false", "0"} and not truthy):
                return float(v)
        return float("nan")
    thresholds = comp_cfg.get("thresholds", [])
    scores = comp_cfg.get("scores", [])
    return _piecewise_score(value, thresholds, scores)


# --------------------------------------------------------------------------- #
# Row-level scoring
# --------------------------------------------------------------------------- #

def _score_row(
    row: pd.Series, rules: Dict[str, Any]
) -> Dict[str, float]:
    """Return component / block / global scores for a single company-year row."""
    policy = rules.get("missing_value_policy", "neutral_50")
    block_scores: Dict[str, float] = {}
    component_scores: Dict[str, float] = {}
    missing_components = 0
    total_components = 0
    for block_name, block_cfg in rules["blocks"].items():
        comps = block_cfg.get("components", {})
        total_weight = 0.0
        weighted_sum = 0.0
        for comp_name, comp_cfg in comps.items():
            total_components += 1
            raw_val = row.get(comp_name, np.nan)
            sub_score = _component_score(raw_val, comp_cfg)
            if np.isnan(sub_score):
                missing_components += 1
                if policy == "neutral_50":
                    sub_score = 50.0
                elif policy == "skip":
                    continue
                else:
                    raise ValueError(f"Unknown missing_value_policy: {policy}")
            component_scores[f"score_{comp_name}"] = sub_score
            w = float(comp_cfg.get("weight", 0.0))
            weighted_sum += w * sub_score
            total_weight += w
        block_score = weighted_sum / total_weight if total_weight else float("nan")
        block_scores[f"block_{block_name}"] = block_score

    # Global
    total_w = 0.0
    weighted_sum = 0.0
    for block_name, block_cfg in rules["blocks"].items():
        bs = block_scores.get(f"block_{block_name}")
        if bs is None or np.isnan(bs):
            continue
        w = float(block_cfg.get("weight", 0.0))
        weighted_sum += w * bs
        total_w += w
    global_score = weighted_sum / total_w if total_w else float("nan")
    coverage_ratio = (
        (total_components - missing_components) / total_components
        if total_components else 0.0
    )
    out = {
        **component_scores,
        **block_scores,
        "risk_score": global_score,
        "missing_components_count": missing_components,
        "components_total": total_components,
        "coverage_ratio": coverage_ratio,
    }

    # Block contributions in points to the global score (sum == global_score).
    for block_name, block_cfg in rules["blocks"].items():
        bs = block_scores.get(f"block_{block_name}")
        w = float(block_cfg.get("weight", 0.0))
        if bs is None or np.isnan(bs) or total_w == 0:
            out[f"contrib_{block_name}"] = float("nan")
        else:
            out[f"contrib_{block_name}"] = bs * w / total_w
    return out


def _risk_band(score: float, bands: List[Dict[str, Any]]) -> str:
    if score is None or np.isnan(score):
        return "Unknown"
    for band in bands:
        if band["min"] <= score < band["max"]:
            return band["name"]
    return bands[-1]["name"]


def compute_risk_scores(df: pd.DataFrame) -> pd.DataFrame:
    """Add score / block / contribution columns and the risk band."""
    if df.empty:
        return df
    rules = scoring_rules()
    bands = rules.get("bands", [])
    scored_rows = df.apply(lambda r: _score_row(r, rules), axis=1)
    scored = pd.DataFrame(list(scored_rows), index=df.index)
    out = pd.concat([df.reset_index(drop=True), scored.reset_index(drop=True)], axis=1)
    out["risk_band"] = out["risk_score"].apply(lambda s: _risk_band(s, bands))
    out["risk_action"] = out["risk_band"].map(
        {b["name"]: b.get("action", "") for b in bands}
    ).fillna("")
    return out


# --------------------------------------------------------------------------- #
# CLI entry point
# --------------------------------------------------------------------------- #

def main() -> int:
    ratios_path = artifact("ratios_parquet")
    if not ratios_path.is_file():
        _LOG.error("Ratios parquet not found: %s. Run corporate_risk.ratios first.", ratios_path)
        return 1
    ratios = pd.read_parquet(ratios_path)
    scored = compute_risk_scores(ratios)
    out_path = artifact("risk_scores_parquet")
    scored.to_parquet(out_path, index=False)
    _LOG.info("Wrote risk scores: %s (%d rows)", out_path, len(scored))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
