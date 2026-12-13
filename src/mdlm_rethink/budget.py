"""Exact-count *offline diagnostic* refresh allocations.

Matching the number of selected probes is not the same as matching GPU FLOPs,
refresh costs by layer, or end-to-end model executions. Keep that distinction.
"""
from __future__ import annotations
import numpy as np
from .evaluate import evaluate


def refresh_topk(scores, refresh_fraction):
    """Refresh the highest-risk k cases; preserve index order for score ties."""
    scores = np.asarray(scores, dtype=float)
    if scores.ndim != 1 or not np.all(np.isfinite(scores)):
        raise ValueError("scores must be a finite 1D array")
    if not 0 <= refresh_fraction <= 1:
        raise ValueError("refresh_fraction must be in [0, 1]")
    k = int(round(len(scores) * refresh_fraction))
    refresh = np.zeros(len(scores), dtype=bool)
    refresh[np.argsort(-scores, kind="stable")[:k]] = True
    return refresh


def compare_at_matched_probe_counts(cases, score_maps, refresh_fractions=(0.25, 0.5, 0.75)):
    """Compare controllers at identical *counts* of fresh probes, not FLOPs."""
    n = len(cases)
    result = []
    for fraction in refresh_fractions:
        for policy, scores in score_maps.items():
            scores = np.asarray(scores)
            if len(scores) != n:
                raise ValueError(f"{policy} supplied {len(scores)} scores, expected {n}")
            refresh = refresh_topk(scores, fraction)
            metrics = evaluate(cases, refresh)
            metrics.update(policy=policy, requested_refresh_fraction=fraction,
                           realized_refresh_fraction=float(refresh.mean()),
                           limitation="Equal probe counts, not necessarily equal model FLOPs or latency")
            result.append(metrics)
    return result
