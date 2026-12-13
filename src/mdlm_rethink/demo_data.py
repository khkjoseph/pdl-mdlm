"""Synthetic examples for pipeline verification ONLY; never cite as MDLM experiments."""
import json
from pathlib import Path
import numpy as np
from .metrics import entropy, margin


def generate(path, n_sequences=50, seed=2026):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    count = 0
    with path.open("w", encoding="utf-8") as f:
        for sequence_id in range(n_sequences):
            difficulty = rng.uniform(0.75, 1.25)
            for step in range(1, 13):
                for token in range(12):
                    newly = int(rng.random() < 0.12)
                    age = int(rng.integers(1, 9))
                    unmask_age = 0 if newly else int(rng.integers(1, 9))
                    base = rng.normal(0, 1.1, size=8)
                    # Cheap, previously observed signals, not dense-vs-stale future error.
                    previous = base + rng.normal(0, 0.42, size=8)
                    old_margin = margin(previous)
                    old_entropy = entropy(previous)
                    scale = difficulty * (0.09 + 0.055 * age + 0.52 * newly)
                    scale *= 1.15 if old_margin < 0.45 else 0.8
                    stale = base + rng.normal(0, scale, size=8)
                    row = dict(
                        sequence_id=str(sequence_id), step=step, token_id=token,
                        age=age, unmask_age=unmask_age, last_margin=old_margin,
                        last_entropy=old_entropy, step_fraction=step/12,
                        layer_fraction=0.5, newly_revealed=newly,
                        dense_logits=base.round(7).tolist(),
                        stale_logits=stale.round(7).tolist(),
                        data_provenance="SYNTHETIC_DEMO_NOT_REAL_MDLM",
                    )
                    f.write(json.dumps(row) + "\n")
                    count += 1
    return count
