"""Agrupamento K-Means no espaço latente (E2) e controle por poço (E4)."""

from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats.contingency import association
from sklearn.cluster import KMeans
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.preprocessing import StandardScaler


def fit_kmeans(z: np.ndarray, k: int, seed: int = 42) -> KMeans:
    """K-Means com 10 inicializações; devolve o modelo treinado (com .predict)."""
    return KMeans(n_clusters=k, n_init=10, random_state=seed).fit(z)


def standardize(z_train: np.ndarray, *others: np.ndarray) -> tuple[np.ndarray, ...]:
    """Padroniza o espaço latente com média/desvio do treino (as dimensões de z têm escalas diferentes)."""
    scaler = StandardScaler().fit(z_train)
    return (scaler.transform(z_train), *(scaler.transform(o) for o in others))


def cluster_sweep(
    z: np.ndarray,
    k_range=range(2, 11),
    seeds=(0, 1, 2),
    silhouette_sample: int = 10_000,
) -> pd.DataFrame:
    """Para cada k: métricas internas (semente 0) e estabilidade entre sementes.

    Estabilidade = ARI médio entre os agrupamentos obtidos com sementes diferentes
    (1 = sempre o mesmo resultado; perto de 0 = o agrupamento depende do acaso).
    """
    rows = []
    for k in k_range:
        labels = [fit_kmeans(z, k, seed).labels_ for seed in seeds]
        ref = labels[0]
        stability = np.mean([adjusted_rand_score(a, b) for a, b in combinations(labels, 2)]) if len(labels) > 1 else np.nan
        rows.append(
            {
                "k": k,
                "silhueta": silhouette_score(z, ref, sample_size=min(silhouette_sample, len(z)), random_state=0),
                "davies_bouldin": davies_bouldin_score(z, ref),
                "calinski_harabasz": calinski_harabasz_score(z, ref),
                "estabilidade_ari": stability,
            }
        )
    return pd.DataFrame(rows)


def cluster_well_table(labels: np.ndarray, well_ids: np.ndarray) -> pd.DataFrame:
    """Fração de cada cluster vinda de cada poço (linhas: clusters, colunas: poços)."""
    return pd.crosstab(labels, well_ids, normalize="index")


def well_dependence(labels: np.ndarray, well_ids: np.ndarray, coverage: float = 0.8) -> dict:
    """Resume o quanto os clusters dependem do poço (E4).

    - cramers_v: associação cluster × poço (0 = independentes; 1 = cluster determina o poço).
    - max_share_por_cluster: maior fração de um único poço em cada cluster.
    - pocos_para_cobertura: quantos poços (dos maiores para os menores) somam
      `coverage` das janelas de cada cluster. Poucos poços = cluster concentrado.
    """
    counts = pd.crosstab(labels, well_ids)
    shares = counts.div(counts.sum(axis=1), axis=0)
    cumulative = np.sort(shares.to_numpy(), axis=1)[:, ::-1].cumsum(axis=1)
    n_cover = (cumulative < coverage).sum(axis=1) + 1
    return {
        "cramers_v": float(association(counts.to_numpy(), method="cramer")),
        "max_share_por_cluster": shares.max(axis=1).round(3).to_dict(),
        "pocos_para_cobertura": dict(zip(shares.index, n_cover.tolist())),
        "total_pocos": counts.shape[1],
    }
