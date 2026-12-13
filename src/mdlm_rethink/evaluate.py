"""Offline diagnostic: not an estimate of actual GPU speed without real timing."""
import numpy as np


def evaluate(cases, refresh):
    """refresh[i] means recompute, not reuse, at token-level in matched-context probes."""
    refresh = np.asarray(refresh, dtype=bool)
    if refresh.shape != (len(cases),):
        raise ValueError("Wrong refresh-mask length")
    reuse = ~refresh
    flipped = np.asarray([c["label_flip"] for c in cases], dtype=bool)
    kls = np.asarray([c["kl"] for c in cases], dtype=float)
    return dict(
        rows=len(cases),
        reuse_fraction=float(reuse.mean()),
        unsafe_reuses=int((reuse & flipped).sum()),
        unsafe_fraction_all=float((reuse & flipped).mean()),
        error_given_reuse=float((reuse & flipped).sum() / max(1, reuse.sum())),
        mean_kl_on_reused=float(kls[reuse].mean()) if reuse.any() else 0.0,
        # Idealized; GPU speedup is NOT implied by this number.
        idealized_token_refresh_savings=float(reuse.mean()),
    )


def curve(cases, risk_scores, name):
    ret = []
    for threshold in (0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.65, 0.8, 0.95):
        result = evaluate(cases, np.asarray(risk_scores) >= threshold)
        result.update(policy=name, threshold=threshold)
        ret.append(result)
    return ret
