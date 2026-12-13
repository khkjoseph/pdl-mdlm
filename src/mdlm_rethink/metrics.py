"""Prediction-level effects of substituting cached representations."""
import numpy as np


def softmax(x):
    x = np.asarray(x, dtype=np.float64)
    z = x - np.max(x, axis=-1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=-1, keepdims=True)


def entropy(logits):
    p = softmax(logits)
    return float(-np.sum(p * np.log(np.clip(p, 1e-15, 1.0))))


def margin(logits):
    z = np.sort(np.asarray(logits, dtype=np.float64))
    if len(z) < 2:
        raise ValueError("Need >=2 classes")
    return float(z[-1] - z[-2])


def kl_dense_to_stale(dense, stale):
    """KL(p_dense || p_stale). Nonnegative up to numerical rounding."""
    p, q = softmax(dense), softmax(stale)
    return float(np.sum(p * (np.log(np.clip(p, 1e-15, 1)) -
                              np.log(np.clip(q, 1e-15, 1)))))


def compare_logits(dense, stale):
    dense = np.asarray(dense, dtype=float)
    stale = np.asarray(stale, dtype=float)
    if dense.ndim != 1 or stale.shape != dense.shape:
        raise ValueError("dense and stale must be matching 1D logit arrays")
    diff_inf = float(np.max(np.abs(dense - stale)))
    m = margin(dense)
    return dict(
        label_flip=int(np.argmax(dense) != np.argmax(stale)),
        kl=max(0.0, kl_dense_to_stale(dense, stale)),
        l_inf=diff_inf,
        dense_margin=m,
        # Sufficient condition for the deterministic argmax to be preserved.
        certified_same=bool(2 * diff_inf < m),
    )
