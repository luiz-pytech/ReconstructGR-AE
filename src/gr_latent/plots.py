"""Gráficos usados nos notebooks e nos slides."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch


def _cluster_colors(k: int):
    return plt.get_cmap("tab10" if k <= 10 else "tab20")(np.arange(k) % 20)


def plot_loss(history, ax=None, title: str | None = None):
    ax = ax or plt.subplots(figsize=(6, 4))[1]
    ax.plot(history.train_loss, label="treino")
    ax.plot(history.val_loss, label="validação")
    ax.axvline(history.best_epoch - 1, ls="--", c="gray", lw=1, label="melhor época")
    ax.set(xlabel="época", ylabel="MSE (normalizado)", title=title or "Curva de perda")
    ax.legend()
    return ax


def plot_compression_curve(results: pd.DataFrame, metric: str = "RMSE", ax=None):
    """results: colunas `metodo`, `latent_dim` e a métrica escolhida."""
    ax = ax or plt.subplots(figsize=(6, 4))[1]
    for method, grp in results.groupby("metodo"):
        grp = grp.sort_values("latent_dim")
        ax.plot(grp["latent_dim"], grp[metric], marker="o", label=method)
    ax.set_xscale("log", base=2)
    ax.set_xticks(sorted(results["latent_dim"].unique()))
    ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
    unit = " (API)" if metric in ("MAE", "RMSE") else ""
    ax.set(xlabel="dimensão latente d", ylabel=metric + unit, title=f"Compressão: {metric} × dimensão")
    ax.legend()
    return ax


def plot_reconstructions(original: np.ndarray, recons: dict[str, np.ndarray], idx, ncols: int = 3):
    """Janelas originais versus reconstruções de vários modelos (em API)."""
    idx = list(idx)
    nrows = int(np.ceil(len(idx) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 2.6 * nrows), squeeze=False)
    for ax, i in zip(axes.flat, idx):
        ax.plot(original[i], c="black", lw=2, label="original")
        for name, rec in recons.items():
            ax.plot(rec[i], lw=1.2, label=name)
        ax.set_title(f"janela {i}", fontsize=9)
    for ax in axes.flat[len(idx) :]:
        ax.axis("off")
    axes.flat[0].legend(fontsize=8)
    fig.supxlabel("amostra na janela")
    fig.supylabel("GR (API)")
    fig.tight_layout()
    return fig


def plot_cluster_sweep(sweeps: dict[str, pd.DataFrame]):
    """sweeps: nome do espaço (ex.: 'autoencoder', 'PCA') → resultado de cluster_sweep."""
    metrics = {
        "silhueta": "silhueta (↑ melhor)",
        "davies_bouldin": "Davies-Bouldin (↓ melhor)",
        "calinski_harabasz": "Calinski-Harabasz (↑ melhor)",
        "estabilidade_ari": "estabilidade ARI (↑ melhor)",
    }
    fig, axes = plt.subplots(1, len(metrics), figsize=(4 * len(metrics), 3.5))
    for ax, (m, title) in zip(axes, metrics.items()):
        for name, sweep in sweeps.items():
            ax.plot(sweep["k"], sweep[m], marker="o", label=name)
        ax.set(xlabel="k", title=title)
    axes[0].legend()
    fig.tight_layout()
    return fig


def plot_cluster_shapes(windows: np.ndarray, labels: np.ndarray, ylabel: str = "GR (z-score do poço)"):
    """Forma média (± 1 desvio) de cada cluster: o 'padrão' que cada grupo representa."""
    ks = np.unique(labels)
    colors = _cluster_colors(len(ks))
    ncols = min(len(ks), 5)
    nrows = int(np.ceil(len(ks) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.2 * ncols, 2.8 * nrows), squeeze=False, sharey=True)
    x = np.arange(windows.shape[1])
    for ax, k, color in zip(axes.flat, ks, colors):
        w = windows[labels == k]
        mean, std = w.mean(axis=0), w.std(axis=0)
        ax.fill_between(x, mean - std, mean + std, color=color, alpha=0.25)
        ax.plot(x, mean, color=color, lw=2)
        ax.set_title(f"cluster {k} (n={len(w)})", fontsize=9)
    for ax in axes.flat[len(ks) :]:
        ax.axis("off")
    fig.supxlabel("amostra na janela (topo → base)")
    fig.supylabel(ylabel)
    fig.tight_layout()
    return fig


def plot_depth_track(depth: np.ndarray, gr_api: np.ndarray, start_depths: np.ndarray, labels: np.ndarray,
                     window_length_m: float, n_clusters: int, title: str = ""):
    """Perfil GR ao longo da profundidade, com uma faixa ao lado colorida pelo cluster de cada janela."""
    colors = _cluster_colors(n_clusters)
    fig, (ax_gr, ax_cl) = plt.subplots(1, 2, figsize=(5, 10), sharey=True, gridspec_kw={"width_ratios": [4, 1]})
    ax_gr.plot(gr_api, depth, c="black", lw=0.6)
    ax_gr.set(xlabel="GR (API)", ylabel="profundidade (m)", title=title)
    for top, lab in zip(start_depths, labels):
        ax_cl.axhspan(top, top + window_length_m, color=colors[lab], lw=0)
    ax_cl.set(xticks=[], title="cluster")
    ax_gr.invert_yaxis()
    handles = [Patch(color=colors[k], label=str(k)) for k in range(n_clusters)]
    ax_cl.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.05, 1), fontsize=8)
    fig.tight_layout()
    return fig


def plot_embedding_2d(emb: np.ndarray, labels: np.ndarray, title: str = "", ax=None, legend: bool = True, s: float = 3):
    """Projeção 2D (ex.: t-SNE) colorida por rótulo categórico (cluster ou poço)."""
    ax = ax or plt.subplots(figsize=(6, 5))[1]
    cats = pd.Categorical(labels)
    colors = _cluster_colors(len(cats.categories))
    for code, name in enumerate(cats.categories):
        m = cats.codes == code
        ax.scatter(emb[m, 0], emb[m, 1], s=s, color=colors[code % len(colors)], label=str(name), alpha=0.7)
    ax.set(xticks=[], yticks=[], title=title)
    if legend and len(cats.categories) <= 12:
        ax.legend(markerscale=4, fontsize=8)
    return ax
