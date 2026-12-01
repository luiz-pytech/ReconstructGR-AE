"""Caminhos e parâmetros do experimento (fonte única para scripts e notebooks)."""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Estrutura esperada: <DLIS_DIR>/<poço>/dlis/*.dlis. Pode ser sobrescrita pela
# variável de ambiente GR_DLIS_DIR (ex.: para ler direto do NAS montado).
DLIS_DIR = Path(os.environ.get("GR_DLIS_DIR", PROJECT_ROOT / "data" / "raw" / "gamma_ray"))
CACHE_DIR = PROJECT_ROOT / "data" / "processed" / "curves"
SUMMARY_CSV = PROJECT_ROOT / "data" / "processed" / "resumo_pocos.csv"
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"

SEED = 42
STEP_M = 0.1524  # passo comum (0,5 ft) para o qual todas as curvas são reamostradas
WINDOW_SIZE = 64  # precisa ser divisível por 8
WINDOW_LENGTH_M = WINDOW_SIZE * STEP_M  # ~9,75 m
STRIDE = 32
VAL_FRACTION = 0.15
TEST_FRACTION = 0.15

LATENT_DIMS = (2, 4, 8, 16, 32)
K_RANGE = tuple(range(2, 11))

TRAIN_PARAMS = dict(epochs=100, batch_size=128, lr=1e-3, patience=10)
