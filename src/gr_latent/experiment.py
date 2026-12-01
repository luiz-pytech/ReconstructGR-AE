"""Montagem padronizada dos dados do experimento (compartilhada pelos notebooks)."""

from __future__ import annotations

from pathlib import Path

from . import config
from .dataset import WellCurve, WindowSet, build_windows, load_cached_curves, split_wells

SPLIT_NAMES = ("treino", "validação", "teste")


def load_splits() -> tuple[dict[str, WellCurve], dict[str, list[str]], dict[str, WindowSet]]:
    """Curvas em cache, poços de cada conjunto e janelas de cada conjunto.

    Usa sempre os parâmetros de `config` (passo, janela, stride, semente), para que
    todos os notebooks vejam exatamente as mesmas janelas.
    """
    curves = load_cached_curves(config.CACHE_DIR)
    ids = split_wells(sorted(curves), config.VAL_FRACTION, config.TEST_FRACTION, config.SEED)
    wells = dict(zip(SPLIT_NAMES, ids))
    windows = {
        name: build_windows(curves, w, config.WINDOW_SIZE, config.STRIDE, config.STEP_M) for name, w in wells.items()
    }
    return curves, wells, windows


def model_path(latent_dim: int, variant: str | None = None) -> Path:
    """Sem variant: autoencoder das janelas normalizadas (ae_dXX.pt).
    variant="forma": treinado com janelas centralizadas (ae_forma_dXX.pt)."""
    prefix = f"ae_{variant}" if variant else "ae"
    return config.MODELS_DIR / f"{prefix}_d{latent_dim:02d}.pt"


def center_windows(x):
    """Subtrai de cada janela a própria média: sobra só a forma (o nível relativo some)."""
    return x - x.mean(axis=1, keepdims=True)


def well_alias(well_ids) -> dict[str, str]:
    """Apelidos 'Poço 01', 'Poço 02'... (mesma numeração do notebook 01) para não expor nomes reais."""
    return {w: f"Poço {i:02d}" for i, w in enumerate(sorted(well_ids), 1)}
