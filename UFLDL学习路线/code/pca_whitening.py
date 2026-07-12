"""PCA 降维、PCA whitening 与 ZCA whitening。"""

from __future__ import annotations

import numpy as np


class PCAWhitening:
    def __init__(self, n_components: int | None = None, epsilon: float = 1e-5):
        self.n_components, self.epsilon = n_components, epsilon

    def fit(self, x: np.ndarray) -> "PCAWhitening":
        x = np.asarray(x, dtype=float)
        self.mean_ = x.mean(axis=0)
        _, singular_values, vt = np.linalg.svd(x-self.mean_, full_matrices=False)
        self.components_ = vt
        self.variances_ = singular_values**2 / max(1, len(x)-1)
        return self

    def _k(self) -> int:
        return len(self.components_) if self.n_components is None else self.n_components

    def transform(self, x: np.ndarray) -> np.ndarray:
        k = self._k()
        return (np.asarray(x)-self.mean_) @ self.components_[:k].T

    def inverse_transform(self, z: np.ndarray) -> np.ndarray:
        return np.asarray(z) @ self.components_[:self._k()] + self.mean_

    def pca_whiten(self, x: np.ndarray) -> np.ndarray:
        k = self._k()
        return self.transform(x) / np.sqrt(self.variances_[:k] + self.epsilon)

    def zca_whiten(self, x: np.ndarray) -> np.ndarray:
        k = self._k()
        whitened = self.pca_whiten(x)
        return whitened @ self.components_[:k]

