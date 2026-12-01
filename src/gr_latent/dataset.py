"""Extração (com cache) das curvas GR por poço e montagem do conjunto de janelas.

Ler os DLIS é lento (dezenas de GB), então cada curva limpa é salva uma única vez
em `CACHE_DIR/<poço>.npz`, em API (antes da normalização). O janelamento e a
normalização por poço são feitos depois, a partir do cache.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .gamma_ray_loader import load_gamma_ray
from .preprocessing import preprocess_curve
from .windowing import make_windows


@dataclass
class WellCurve:
    well_id: str
    depth: np.ndarray  # m
    gr_api: np.ndarray  # GR limpo, em API (sem normalização)
    source_file: str


def list_well_ids(dlis_dir: Path) -> list[str]:
    """Poços com ao menos um .dlis em <dlis_dir>/<poço>/dlis/."""
    return sorted({p.parent.parent.name for p in Path(dlis_dir).rglob("*.dlis")})


def extract_well_curve(dlis_dir: Path, well_id: str) -> WellCurve | None:
    """Tenta cada .dlis do poço até um produzir uma curva GR utilizável.

    Retorna None (poço pulado, não é erro) se nenhum arquivo tiver um canal GR
    convencional ou se a curva não passar no pré-processamento.
    """
    for fp in sorted((Path(dlis_dir) / well_id).rglob("*.dlis")):
        try:
            curve = load_gamma_ray(fp)
            depth, gr_norm, params = preprocess_curve(curve.depth, curve.gamma_ray)
        except ValueError:
            continue
        return WellCurve(well_id=well_id, depth=depth, gr_api=params.invert(gr_norm), source_file=fp.name)
    return None


def save_curve(curve: WellCurve, cache_dir: Path) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.savez(cache_dir / f"{curve.well_id}.npz", depth=curve.depth, gr_api=curve.gr_api, source_file=curve.source_file)


def load_cached_curve(path: Path) -> WellCurve:
    with np.load(path) as f:
        return WellCurve(well_id=path.stem, depth=f["depth"], gr_api=f["gr_api"], source_file=str(f["source_file"]))


def load_cached_curves(cache_dir: Path) -> dict[str, WellCurve]:
    return {fp.stem: load_cached_curve(fp) for fp in sorted(Path(cache_dir).glob("*.npz"))}


def extract_all(
    dlis_dir: Path,
    cache_dir: Path,
    summary_csv: Path | None = None,
    overwrite: bool = False,
    verbose: bool = True,
) -> list[dict]:
    """Extrai a curva de todos os poços para o cache e devolve um resumo por poço."""
    well_ids = list_well_ids(dlis_dir)
    summary = []
    for i, well_id in enumerate(well_ids, 1):
        cached = cache_dir / f"{well_id}.npz"
        if cached.exists() and not overwrite:
            curve = load_cached_curve(cached)
        else:
            curve = extract_well_curve(dlis_dir, well_id)
            if curve is not None:
                save_curve(curve, cache_dir)

        row = {"well_id": well_id, "status": "ok" if curve is not None else "pulado"}
        if curve is not None:
            row.update(
                n_amostras=len(curve.depth),
                topo_m=round(float(curve.depth[0]), 2),
                base_m=round(float(curve.depth[-1]), 2),
                passo_m=round(float(np.median(np.diff(curve.depth))), 4),
                gr_medio_api=round(float(np.mean(curve.gr_api)), 2),
                arquivo=curve.source_file,
            )
        summary.append(row)
        if verbose:
            print(f"[{i:02d}/{len(well_ids)}] {well_id}: {row['status']}", flush=True)

    if summary_csv is not None:
        fields = ["well_id", "status", "n_amostras", "topo_m", "base_m", "passo_m", "gr_medio_api", "arquivo"]
        summary_csv.parent.mkdir(parents=True, exist_ok=True)
        with open(summary_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(summary)
    return summary


def resample_curve(depth: np.ndarray, values: np.ndarray, step_m: float) -> tuple[np.ndarray, np.ndarray]:
    """Reamostra a curva para um passo fixo de profundidade.

    Os poços têm passos diferentes (0,05 a 0,20 m); sem isso, uma janela de 64
    amostras cobriria de ~3 m a ~13 m conforme o poço. Quando o passo original é
    mais fino que o alvo, aplica antes uma média móvel com a largura do novo passo
    (anti-aliasing), para que a curva reamostrada represente a média do intervalo
    em vez de pontos isolados.
    """
    orig_step = float(np.median(np.diff(depth)))
    width = int(round(step_m / orig_step))
    if width > 1:
        pad = width // 2
        padded = np.pad(values, (pad, width - 1 - pad), mode="edge")
        values = np.convolve(padded, np.ones(width) / width, mode="valid")
    new_depth = np.arange(depth[0], depth[-1] + 1e-9, step_m)
    return new_depth, np.interp(new_depth, depth, values)


def split_wells(
    well_ids: list[str], val_fraction: float = 0.15, test_fraction: float = 0.15, seed: int = 42
) -> tuple[list[str], list[str], list[str]]:
    """Divide poços inteiros (não janelas) em treino/validação/teste."""
    rng = np.random.default_rng(seed)
    shuffled = list(rng.permutation(sorted(well_ids)))
    n_test = max(1, round(len(shuffled) * test_fraction))
    n_val = max(1, round(len(shuffled) * val_fraction))
    test = sorted(shuffled[:n_test])
    val = sorted(shuffled[n_test : n_test + n_val])
    train = sorted(shuffled[n_test + n_val :])
    return train, val, test


@dataclass
class WindowSet:
    """Janelas de vários poços, normalizadas por poço, com os metadados de cada janela."""

    x: np.ndarray  # (N, W) z-score por poço
    well_ids: np.ndarray  # (N,)
    start_depths: np.ndarray  # (N,) m
    well_mean: np.ndarray  # (N,) média do poço em API
    well_std: np.ndarray  # (N,) desvio do poço em API

    def __len__(self) -> int:
        return len(self.x)

    def to_api(self, x_norm: np.ndarray) -> np.ndarray:
        """Desfaz a normalização por poço (para janelas na mesma ordem de self.x)."""
        return x_norm * self.well_std[:, None] + self.well_mean[:, None]

    @property
    def api(self) -> np.ndarray:
        return self.to_api(self.x)

    @property
    def window_mean_api(self) -> np.ndarray:
        """Nível médio de cada janela em API (informação removida pela normalização)."""
        return self.api.mean(axis=1)


def build_windows(
    curves: dict[str, WellCurve],
    well_ids: list[str],
    window_size: int = 64,
    stride: int = 32,
    step_m: float | None = None,
) -> WindowSet:
    """Reamostra (se `step_m` for informado), normaliza cada poço com sua própria
    média/desvio e fatia em janelas."""
    xs, wells, depths, means, stds = [], [], [], [], []
    for well_id in well_ids:
        curve = curves[well_id]
        depth, gr = curve.depth, curve.gr_api
        if step_m is not None:
            depth, gr = resample_curve(depth, gr, step_m)
        mean, std = float(np.mean(gr)), float(np.std(gr) + 1e-8)
        try:
            w = make_windows(depth, (gr - mean) / std, window_size=window_size, stride=stride)
        except ValueError:
            continue
        n = len(w.data)
        xs.append(w.data.astype(np.float32))
        wells.append(np.full(n, well_id, dtype=object))
        depths.append(w.start_depths)
        means.append(np.full(n, mean))
        stds.append(np.full(n, std))
    return WindowSet(
        x=np.concatenate(xs),
        well_ids=np.concatenate(wells),
        start_depths=np.concatenate(depths),
        well_mean=np.concatenate(means),
        well_std=np.concatenate(stds),
    )
