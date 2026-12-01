"""Divisão de uma curva em janelas de tamanho fixo."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Windows:
    data: np.ndarray  # shape (n_windows, window_size)
    start_depths: np.ndarray  # profundidade inicial de cada janela
    window_size: int
    stride: int


def make_windows(depth: np.ndarray, values: np.ndarray, window_size: int = 64, stride: int | None = None) -> Windows:
    """Fatia a curva em janelas de tamanho fixo com stride configurável.

    stride=None equivale a janelas não sobrepostas (stride = window_size).
    """
    if stride is None:
        stride = window_size

    n = len(values)
    starts = np.arange(0, n - window_size + 1, stride)
    if len(starts) == 0:
        raise ValueError(f"Curva com {n} pontos é menor que window_size={window_size}.")

    data = np.stack([values[s : s + window_size] for s in starts])
    return Windows(data=data, start_depths=depth[starts], window_size=window_size, stride=stride)
