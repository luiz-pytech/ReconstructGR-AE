"""PCA como referência linear de compressão (mesma interface de encode/reconstruct)."""

from __future__ import annotations

import numpy as np
from sklearn.decomposition import PCA


class PCABaseline:
    def __init__(self, latent_dim: int, seed: int = 42):
        self.latent_dim = latent_dim
        self.pca = PCA(n_components=latent_dim, random_state=seed)

    def fit(self, train_windows: np.ndarray) -> "PCABaseline":
        self.pca.fit(train_windows)
        return self

    def encode(self, windows: np.ndarray) -> np.ndarray:
        return self.pca.transform(windows)

    def reconstruct(self, windows: np.ndarray) -> np.ndarray:
        return self.pca.inverse_transform(self.pca.transform(windows))

    @property
    def explained_variance(self) -> float:
        return float(self.pca.explained_variance_ratio_.sum())
