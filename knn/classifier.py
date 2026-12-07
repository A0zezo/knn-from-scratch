"""k-nearest-neighbour classifier and regressor, NumPy only.

Supports euclidean, manhattan and cosine distances, uniform or distance
weighted voting, and returns the neighbour distances so callers can inspect
what the decision was based on.
"""
from __future__ import annotations

import numpy as np

METRICS = ("euclidean", "manhattan", "cosine")


def pairwise_distances(X: np.ndarray, Q: np.ndarray, metric: str = "euclidean") -> np.ndarray:
    """(n_queries, n_train) distance matrix."""
    X = np.asarray(X, dtype=float)
    Q = np.asarray(Q, dtype=float)
    if X.shape[1] != Q.shape[1]:
        raise ValueError(f"dimension mismatch: {X.shape[1]} vs {Q.shape[1]}")
    if metric == "euclidean":
        # |q|^2 + |x|^2 - 2 q.x, clipped to avoid tiny negatives
        d2 = (Q * Q).sum(1)[:, None] + (X * X).sum(1)[None, :] - 2.0 * Q @ X.T
        return np.sqrt(np.clip(d2, 0.0, None))
    if metric == "manhattan":
        return np.abs(Q[:, None, :] - X[None, :, :]).sum(axis=2)
    if metric == "cosine":
        qn = np.clip(np.linalg.norm(Q, axis=1, keepdims=True), 1e-12, None)
        xn = np.clip(np.linalg.norm(X, axis=1, keepdims=True), 1e-12, None)
        sim = (Q / qn) @ (X / xn).T
        return 1.0 - sim
    raise ValueError(f"unknown metric {metric!r}; expected one of {METRICS}")


class _BaseKNN:
    def __init__(self, k: int = 5, metric: str = "euclidean", weights: str = "uniform"):
        if k < 1:
            raise ValueError("k must be >= 1")
        if metric not in METRICS:
            raise ValueError(f"unknown metric {metric!r}")
        if weights not in ("uniform", "distance"):
            raise ValueError("weights must be 'uniform' or 'distance'")
        self.k = k
        self.metric = metric
        self.weights = weights
        self.X_ = None
        self.y_ = None

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        if len(X) != len(y):
            raise ValueError("X and y have different lengths")
        if len(X) < self.k:
            raise ValueError(f"need at least k={self.k} samples, got {len(X)}")
        self.X_, self.y_ = X, y
        return self

    def kneighbors(self, Q, k: int | None = None):
        """Returns (distances, indices) of the k nearest training points."""
        if self.X_ is None:
            raise RuntimeError("call fit before kneighbors")
        k = self.k if k is None else k
        if k > len(self.X_):
            raise ValueError(f"k={k} larger than the {len(self.X_)} training samples")
        D = pairwise_distances(self.X_, np.asarray(Q, dtype=float), self.metric)
        idx = np.argsort(D, axis=1, kind="stable")[:, :k]
        dist = np.take_along_axis(D, idx, axis=1)
        return dist, idx

    def _vote_weights(self, dist):
        if self.weights == "uniform":
            return np.ones_like(dist)
        return 1.0 / np.clip(dist, 1e-12, None)


class KNNClassifier(_BaseKNN):
    def fit(self, X, y):
        super().fit(X, y)
        self.classes_ = np.unique(self.y_)
        return self

    def predict_proba(self, X):
        dist, idx = self.kneighbors(X)
        w = self._vote_weights(dist)
        proba = np.zeros((len(idx), len(self.classes_)))
        labels = self.y_[idx]
        for c, cls in enumerate(self.classes_):
            proba[:, c] = (w * (labels == cls)).sum(axis=1)
        total = proba.sum(axis=1, keepdims=True)
        return proba / np.clip(total, 1e-12, None)

    def predict(self, X):
        dist, idx = self.kneighbors(X)
        w = self._vote_weights(dist)
        labels = self.y_[idx]
        out = []
        for row_w, row_l in zip(w, labels):
            scores = {}
            for wt, lab in zip(row_w, row_l):
                scores[lab] = scores.get(lab, 0.0) + float(wt)
            # ties go to the smallest label, so the result is deterministic
            out.append(min(scores.items(), key=lambda kv: (-kv[1], kv[0]))[0])
        return np.array(out)


class KNNRegressor(_BaseKNN):
    def predict(self, X):
        dist, idx = self.kneighbors(X)
        w = self._vote_weights(dist)
        y = self.y_[idx].astype(float)
        return (w * y).sum(axis=1) / w.sum(axis=1)
