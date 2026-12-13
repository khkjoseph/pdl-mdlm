"""Tiny trained risk controller: standardized logistic regression and a baseline."""
import numpy as np
from .data import arrays


class RiskController:
    def fit(self, cases, epochs=1800, learning_rate=0.07, l2=0.001):
        X, y = arrays(cases)
        self.mu = X.mean(axis=0)
        self.sd = np.maximum(X.std(axis=0), 1e-6)
        X = (X - self.mu) / self.sd
        self.coef = np.zeros(X.shape[1], dtype=float)
        prevalence = float(np.clip(y.mean(), 1e-3, 1-1e-3))
        self.intercept = np.log(prevalence / (1-prevalence))
        for _ in range(epochs):
            scores = np.clip(X @ self.coef + self.intercept, -40, 40)
            p = 1 / (1 + np.exp(-scores))
            err = p - y
            self.coef -= learning_rate * (X.T @ err / len(X) + l2 * self.coef)
            self.intercept -= learning_rate * err.mean()
        return self

    def predict(self, cases):
        X, _ = arrays(cases)
        X = (X - self.mu) / self.sd
        score = np.clip(X @ self.coef + self.intercept, -40, 40)
        return 1 / (1 + np.exp(-score))


def baseline_risk(cases):
    """Monotonic margin/age heuristic using only cheap, pre-update data."""
    age = np.asarray([c["age"] for c in cases], dtype=float)
    margin = np.asarray([c["last_margin"] for c in cases], dtype=float)
    revealed = np.asarray([c["newly_revealed"] for c in cases], dtype=float)
    raw = 1.3 * revealed + 1.1 / (margin + 0.25) + 0.08 * age - 2.0
    return 1 / (1 + np.exp(-np.clip(raw, -30, 30)))
