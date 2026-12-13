"""Read matched-context, dense-versus-stale logit pairs from JSON Lines."""
import json
from pathlib import Path
import numpy as np
from .metrics import compare_logits

FEATURES = ("age", "unmask_age", "last_margin", "last_entropy", "step_fraction", "layer_fraction", "newly_revealed")


def read_cases(path):
    cases = []
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            for required in ("sequence_id", "dense_logits", "stale_logits", *FEATURES):
                if required not in row:
                    raise ValueError(f"Line {i}: missing {required}")
            row.update(compare_logits(row["dense_logits"], row["stale_logits"]))
            cases.append(row)
    if not cases:
        raise ValueError("No rows supplied")
    return cases


def split_grouped(cases, seed=2026, fractions=(0.6, 0.2, 0.2)):
    """Split by original sequence; never leak steps/tokens of same sequence."""
    if abs(sum(fractions) - 1) > 1e-8:
        raise ValueError("Fractions must sum to 1")
    ids = sorted(set(str(x["sequence_id"]) for x in cases))
    if len(ids) < 5:
        raise ValueError("At least five distinct sequences are needed")
    rng = np.random.default_rng(seed)
    rng.shuffle(ids)
    n1 = max(1, int(len(ids) * fractions[0]))
    n2 = max(1, int(len(ids) * fractions[1]))
    n1 = min(n1, len(ids) - 2)
    n2 = min(n2, len(ids) - n1 - 1)
    partitions = [set(ids[:n1]), set(ids[n1:n1+n2]), set(ids[n1+n2:])]
    return tuple([row for row in cases if str(row["sequence_id"]) in p] for p in partitions)


def arrays(cases):
    X = np.array([[float(c[k]) for k in FEATURES] for c in cases], dtype=float)
    y = np.array([int(c["label_flip"]) for c in cases], dtype=float)
    if not np.all(np.isfinite(X)):
        raise ValueError("Non-finite predictor features")
    return X, y
